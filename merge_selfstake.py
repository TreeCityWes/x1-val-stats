#!/usr/bin/env python3
"""
merge_selfstake.py

Drop into the x1-val-stats repo (root level, alongside fetch_validators.py).

Fetches self-stake values from x1.ninja's public Capy-Mon endpoint, then
augments public/data/validators.json with per-validator `selfStake` and
`selfStakeStrict` fields plus a `metadata.selfStake` block.

Run AFTER fetch_validators.py in the GitHub Action workflow:

    - name: Run validator fetch script
      run: python fetch_validators.py --fast || true

    - name: Merge self-stake data from x1.ninja
      run: python merge_selfstake.py || true

The merge is best-effort: if x1.ninja is down or sends too little, the run shows
a warning and the previous self-stake values stay, marked as stale.

Definition of self-stake (per upstream):
  selfStake        = strict + operator-style heuristic
  selfStakeStrict  = strict only (withdraw_authority == validator identity)
"""

import json
import sys
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import feed

ENDPOINT = os.environ.get(
    "CAPY_SELFSTAKE_URL",
    "https://x1.ninja/api/capy-mon/selfstake",
)
VALIDATORS_PATH = Path(
    os.environ.get("VALIDATORS_JSON", "public/data/validators.json"),
)
TIMEOUT_SEC = 30


def fetch_selfstake() -> dict:
    req = urllib.request.Request(
        ENDPOINT,
        headers={"Accept": "application/json", "User-Agent": "x1-val-stats-merge/1"},
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT_SEC) as resp:
        if resp.status != 200:
            raise RuntimeError(f"x1.ninja returned HTTP {resp.status}")
        return json.loads(resp.read().decode("utf-8"))


def warn(message: str) -> None:
    """Log to stderr, and as an annotation on the run in GitHub Actions."""
    print(f"merge_selfstake: {message}", file=sys.stderr)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::warning title=Self-stake not merged::{message}")


def parse_amounts(amounts) -> dict:
    """Lamports by vote account, leaving out anything that isn't a number."""
    parsed = {}
    for vote, amount in (amounts or {}).items():
        try:
            parsed[vote] = int(amount)
        except (TypeError, ValueError):
            pass
    return parsed


def merge() -> int:
    if not VALIDATORS_PATH.exists():
        warn(f"{VALIDATORS_PATH} not found — skipping")
        return 0

    # fetch_validators.py carried the previous self-stake values into this file
    # and marked them stale. They stay unless this reply is good.
    data = feed.load(str(VALIDATORS_PATH))
    validators = data["validators"]
    try:
        upstream = fetch_selfstake()
        self_stake = parse_amounts(upstream.get("selfStake"))
        self_stake_strict = parse_amounts(upstream.get("selfStakeStrict"))
        meta = upstream.get("metadata") or {}
    except Exception as e:  # A dropped connection, an error page, an odd layout
        warn(f"fetch failed: {e!r}. Keeping the previous values")
        return 0

    listed = {v["votePubkey"] for v in validators}
    before = {v["votePubkey"] for v in validators if "selfStake" in v}
    if not feed.is_plausible("Self-stake", before, self_stake.keys() & listed):
        warn(f"the reply covers {len(self_stake.keys() & listed)} of {len(listed)} validators, "
             f"against {len(before)} before. Keeping the previous values")
        return 0

    for v in validators:
        v.pop("selfStake", None)
        if v["votePubkey"] in self_stake:
            v["selfStake"] = self_stake[v["votePubkey"]]
        # Optional: x1.ninja doesn't always send this one.
        if v["votePubkey"] in self_stake_strict:
            v["selfStakeStrict"] = self_stake_strict[v["votePubkey"]]

    # Top-level metadata block — informative, not load-bearing.
    data["metadata"]["selfStake"] = {
        "source": upstream.get("source"),
        "definition": upstream.get("definition"),
        "lastUpdated": meta.get("lastUpdated"),
        "validatorsWithSelfStake": meta.get("validatorsWithSelfStake"),
        "validatorsWithStrictOnly": meta.get("validatorsWithStrictOnly"),
        "averageLamports": meta.get("averageLamports"),
        "totalLamports": meta.get("totalLamports"),
        "totalLamportsStrict": meta.get("totalLamportsStrict"),
    }

    now = datetime.now(timezone.utc).isoformat()
    data["metadata"].setdefault("sources", {})["selfStake"] = feed.source_status(data, "selfStake", True, now)
    feed.write(str(VALIDATORS_PATH), data)

    print(
        f"merge_selfstake: enriched {len(self_stake.keys() & listed)}/{len(validators)} validators "
        f"from {upstream.get('source')} "
        f"(scanner ran {meta.get('lastUpdated')})",
    )
    return 0


if __name__ == "__main__":
    sys.exit(merge())
