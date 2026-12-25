"""Rules for replacing the published validators.json, shared by both scripts.

A failed, empty or implausibly short reply from one source must not replace
good published values. The previous values are kept instead, and
`metadata.sources` marks that source as stale.
"""

import json
import logging
import os
from typing import Any, Dict, Iterable, List, Set

logger = logging.getLogger(__name__)

# A reply has to cover at least this share of the validators that the published
# file already covers. Across 200 published files from October to December 2026,
# the largest real drop between two runs was 7%. Each accepted reply becomes the
# next baseline, so a gradual decline of any size still gets published.
MIN_KEPT = 0.8

# Set to accept a real drop larger than that, for one run.
ACCEPT_DROP_ENV = "ACCEPT_DROP"


def load(path: str) -> Dict:
    """The published document, or an empty one if there isn't a usable file."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data["validators"], list) and isinstance(data["metadata"], dict):
            return data
        logger.warning(f"{path} has an unexpected layout, so there are no previous values to keep")
    except FileNotFoundError:
        logger.info(f"No previous file at {path}")
    except (OSError, ValueError, KeyError, TypeError) as e:
        logger.warning(f"Can't read {path}, so there are no previous values to keep: {e!r}")
    return {"validators": [], "metadata": {}}


def write(path: str, data: Dict) -> None:
    """Write JSON beside the target, then swap it in, so a failure part-way
    through never leaves a truncated file."""
    tmp_path = f"{path}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def is_plausible(source: str, before: Set[str], now: Set[str]) -> bool:
    """Whether a reply covers enough of the validators covered before."""
    kept = len(before & now)
    if not now:
        problem = "nothing"
    elif kept < MIN_KEPT * len(before):
        problem = f"only {kept} of the {len(before)} validators it covered before"
    else:
        return True
    if now and os.environ.get(ACCEPT_DROP_ENV) == "1":
        logger.warning(f"{source} covers {problem}. Accepted because {ACCEPT_DROP_ENV}=1")
        return True
    logger.warning(f"{source} covers {problem}. Not using this reply")
    return False


def covered(validators: Iterable[Dict], field: str) -> Set[str]:
    """Vote accounts with a real value for a field that is falsy or missing otherwise."""
    return {v["votePubkey"] for v in validators if v.get(field)}


def keep_previous(validators: List[Dict], previous: Dict, fields: Iterable[str]) -> None:
    """Copy fields from the previous file onto the validators that were in it."""
    before = {v["votePubkey"]: v for v in previous["validators"]}
    for validator in validators:
        old = before.get(validator["votePubkey"], {})
        validator.update({field: old[field] for field in fields if field in old})


def source_status(previous: Dict, source: str, fresh: bool, now: str) -> Dict[str, Any]:
    """The `metadata.sources` entry: whether the values are stale, and their age.

    `lastUpdated` is blank if the source has never been published.
    """
    if fresh:
        return {"stale": False, "lastUpdated": now}
    meta = previous["metadata"]
    old = meta.get("sources", {}).get(source) or {"lastUpdated": meta.get("lastUpdated", "")}
    return {**old, "stale": True}
