#!/usr/bin/env python3
"""Fetch X1 mainnet validator data over read-only RPC and save it as JSON.

Other sites read the output, so keep existing field names and types. Never
publish null or leave a field out: known consumers do arithmetic on these
fields and break. A number that can't be known is UNKNOWN (-1), or 0 for ports
and IDs that are never 0; text is blank. Each validator's `unknownFields` lists
which ones that applies to.
"""

import argparse
import ipaddress
import json
import logging
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

RPC_URL = os.environ.get("RPC_URL", "https://rpc.mainnet.x1.xyz")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "public/data")
MAX_RETRIES = int(os.environ.get("MAX_RETRIES", "3"))
RETRY_DELAY = int(os.environ.get("RETRY_DELAY", "5"))
TIMEOUT_SEC = 60

CONFIG_PROGRAM = "Config1111111111111111111111111111111111111"
CONFIRMED = {"commitment": "confirmed"}
SECONDS_PER_SLOT = 0.4
UNKNOWN = -1


def rpc_call(method: str, params: Optional[list] = None) -> Any:
    """Call a JSON-RPC method, retrying with a growing delay."""
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}).encode()
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            request = urllib.request.Request(
                RPC_URL, data=body,
                headers={"Content-Type": "application/json", "User-Agent": "validator-stats/2"},
            )
            with urllib.request.urlopen(request, timeout=TIMEOUT_SEC) as response:
                answer = json.loads(response.read().decode("utf-8"))
            if "result" not in answer:
                raise RuntimeError(f"RPC error: {answer.get('error')}")
            return answer["result"]
        except (OSError, ValueError, RuntimeError) as e:  # URLError is an OSError
            if attempt == MAX_RETRIES:
                raise RuntimeError(f"{method} failed after {attempt} attempts: {e}") from e
            delay = RETRY_DELAY * 2 ** (attempt - 1)
            logger.warning(f"{method} attempt {attempt}/{MAX_RETRIES} failed: {e}. Retrying in {delay}s")
            time.sleep(delay)


def split_address(address: Optional[str]) -> Tuple[str, int]:
    """Split "1.2.3.4:8001" or "[2001:db8::1]:8001". Returns ("", 0) if absent."""
    host, _, port = (address or "").rpartition(":")
    return (host.strip("[]"), int(port)) if host and port.isdigit() else ("", 0)


def censor_ip(ip: str) -> str:
    """Hide the part of an address that identifies one machine. Anything that
    isn't an IP address becomes blank rather than being published as is."""
    try:
        parsed = ipaddress.ip_address(ip)
    except ValueError:
        return ""
    if parsed.version == 4:
        return ".".join(ip.split(".")[:3]) + ".XXX"
    groups = [format(int(group, 16), "x") for group in parsed.exploded.split(":")[:2]]
    return ":".join(groups) + ":XXX"


def get_validator_info() -> Dict[str, Dict]:
    """Names, websites and icons that operators published, by identity."""
    info = {}
    for account in rpc_call("getProgramAccounts", [CONFIG_PROGRAM, {"encoding": "jsonParsed", **CONFIRMED}]):
        data = account["account"]["data"]
        # Other config accounts come back as raw bytes instead of a dict.
        parsed = data.get("parsed", {}) if isinstance(data, dict) else {}
        if parsed.get("type") != "validatorInfo":
            continue
        keys = parsed["info"]["keys"]
        # The second key is the validator, and must have signed. Without this
        # check anyone could publish a name for someone else's validator.
        if len(keys) < 2 or not keys[1].get("signer"):
            continue
        published = parsed["info"].get("configData") or {}
        text = {key: value.strip() for key, value in published.items() if isinstance(value, str)}
        info[keys[1]["pubkey"]] = {
            "name": text.get("name") or "(not set)",
            "website": text.get("website", ""),
            "details": text.get("details", ""),
            "iconUrl": text.get("iconUrl", ""),
            "keybaseUsername": text.get("keybaseUsername", ""),
            "infoAddress": account["pubkey"],
        }
    return info


def get_block_production(epoch_info: Dict) -> Optional[Dict]:
    """Leader slots and blocks over the last epoch's worth of slots.

    A rolling window, because an epoch lasts about a day: early in one, a single
    missed turn would look like a very high skip rate. Returns None if the call
    fails, so the rest of the feed can still be published.
    """
    first_slot = max(0, epoch_info["absoluteSlot"] - epoch_info["slotsInEpoch"] + 1)
    try:
        value = rpc_call("getBlockProduction", [{"range": {"firstSlot": first_slot}, **CONFIRMED}])["value"]
    except RuntimeError as e:
        logger.warning(f"Publishing block production as unknown: {e}")
        return None
    return {**value["range"], "byIdentity": value["byIdentity"]}


def block_fields(identity: str, production: Optional[Dict]) -> Dict:
    """Block production fields. Rates are percentages from 0 to 100."""
    if production is None:
        return dict.fromkeys(
            ["totalSlots", "leaderSlots", "blocksProduced", "skippedSlots", "skipRate", "blockProductionRate"],
            UNKNOWN,
        )
    # The RPC leaves out validators that had no leader slots: a real 0, but
    # with nothing to work out a rate from.
    leader_slots, blocks = production["byIdentity"].get(identity, (0, 0))
    return {
        "totalSlots": production["lastSlot"] - production["firstSlot"] + 1,
        "leaderSlots": leader_slots,
        "blocksProduced": blocks,
        "skippedSlots": leader_slots - blocks,
        "skipRate": (leader_slots - blocks) / leader_slots * 100 if leader_slots else UNKNOWN,
        "blockProductionRate": blocks / leader_slots * 100 if leader_slots else UNKNOWN,
    }


def performance_score(skip_rate: float, delinquent: bool) -> float:
    """100, less 20 for not voting and 0.8 for each percent of slots skipped."""
    score = 100 - (20 if delinquent else 0)
    if skip_rate != UNKNOWN:
        score -= skip_rate * 0.8
    return max(0, score)


def build_validator(vote: Dict, delinquent: bool, epoch: int, slot: int, total_stake: int,
                    info: Optional[Dict], node: Optional[Dict], production: Optional[Dict]) -> Dict:
    """Combine everything known about one validator into its published record."""
    identity = vote["nodePubkey"]
    node = node or {}
    ip, gossip_port = split_address(node.get("gossip"))
    # Current X1 nodes take transactions over QUIC only and leave `tpu` empty.
    tpu_port = split_address(node.get("tpu") or node.get("tpuQuic"))[1]
    # [epoch, credits, credits before that epoch]. 0 if none this epoch.
    credits, previous_credits = next((c[1:] for c in vote["epochCredits"] if c[0] == epoch), (0, 0))
    slots_behind = max(0, slot - vote["lastVote"])
    blocks = block_fields(identity, production)

    record = {
        "identityPubkey": identity,
        "votePubkey": vote["votePubkey"],
        "name": f"Validator {identity[:8]}",
        "website": "",
        "details": "",
        "iconUrl": "",
        "keybaseUsername": "",
        "commission": vote["commission"],
        "activatedStake": vote["activatedStake"],
        "stakePercent": vote["activatedStake"] / total_stake * 100 if total_stake else 0,
        "lastVote": vote["lastVote"],
        "rootSlot": vote["rootSlot"],
        "credits": credits,
        "epochCredits": credits - previous_credits,
        "version": node.get("version") or "unknown",
        "delinquent": delinquent,
        "skipRate": blocks["skipRate"],
        "ipAddress": "",  # Withheld on purpose: git history would keep it forever.
        "ipAddressCensored": censor_ip(ip),
        "gossipPort": gossip_port,
        "tpuPort": tpu_port,
        "rpcPort": split_address(node.get("rpc"))[1],
        "slotsBehind": slots_behind,
        "timeBehindSeconds": slots_behind * SECONDS_PER_SLOT,
        "featureSet": node.get("featureSet") or 0,
        "shredVersion": node.get("shredVersion") or 0,
        **blocks,
        "upcomingLeaderSlots": UNKNOWN,  # Not collected.
        "performanceScore": performance_score(blocks["skipRate"], delinquent),
        "uptimePercent": 0 if delinquent else 100,
        **(info or {}),
    }
    record["unknownFields"] = [
        name for name, value in record.items()
        if value == UNKNOWN
        or (name == "version" and value == "unknown")
        or (name in ("ipAddressCensored", "gossipPort", "tpuPort", "rpcPort", "featureSet", "shredVersion")
            and not value)
    ]
    return record


def average_known(values: List[float]) -> float:
    known = [value for value in values if value != UNKNOWN]
    return sum(known) / len(known) if known else UNKNOWN


def collect() -> Dict:
    """Fetch everything and build the document. Raises if the validator list,
    names or node details can't be fetched."""
    # The epoch comes before the votes: if a new one starts in between, the old
    # epoch's credits are still in each vote account's history.
    epoch_info = rpc_call("getEpochInfo", [CONFIRMED])
    votes = rpc_call("getVoteAccounts", [CONFIRMED])
    slot = rpc_call("getSlot", [CONFIRMED])
    accounts = [(vote, False) for vote in votes["current"]] + [(vote, True) for vote in votes["delinquent"]]
    if not accounts:
        raise RuntimeError("getVoteAccounts returned no validators")
    info = get_validator_info()
    nodes = {node["pubkey"]: node for node in rpc_call("getClusterNodes")}
    production = get_block_production(epoch_info)

    count = len(accounts)
    total_stake = sum(vote["activatedStake"] for vote, _ in accounts)
    validators = [
        build_validator(vote, delinquent, epoch_info["epoch"], slot, total_stake,
                        info.get(vote["nodePubkey"]), nodes.get(vote["nodePubkey"]), production)
        for vote, delinquent in accounts
    ]
    validators.sort(key=lambda v: v["activatedStake"], reverse=True)

    now = datetime.now(timezone.utc).isoformat()
    block_source = {"ok": production is not None}
    if production:
        block_source.update(firstSlot=production["firstSlot"], lastSlot=production["lastSlot"])
    return {
        "validators": validators,
        "metadata": {
            "lastUpdated": now,
            "network": "X1 Mainnet",
            "rpcUrl": RPC_URL,
            "totalValidators": count,
            "activeValidators": len(votes["current"]),
            "delinquentValidators": len(votes["delinquent"]),
            "totalStake": total_stake,
            "totalStakeSOL": total_stake / 1e9,
            "averageCommission": sum(v["commission"] for v in validators) / count,
            "averageStake": total_stake / count,
            "averageStakeSOL": total_stake / count / 1e9,
            "dataCollectionTime": now,
            "currentSlot": slot,
            "epoch": epoch_info["epoch"],
            "sources": {"blockProduction": block_source},
            "withheldFields": ["ipAddress"],
        },
        "performance": {
            "averageSkipRate": average_known([v["skipRate"] for v in validators]),
            "averageBlockProductionRate": average_known([v["blockProductionRate"] for v in validators]),
            "averagePerformanceScore": sum(v["performanceScore"] for v in validators) / count,
            # Kept for existing readers. It came from `solana ping`, which sends
            # real transactions, so it must not be collected here.
            "clusterStats": {},
        },
    }


def write_json_atomic(path: str, data: Any) -> None:
    """Write JSON beside the target, then swap it in, so a failure part-way
    through never leaves a truncated file."""
    tmp_path = f"{path}.tmp"
    try:
        with open(tmp_path, 'w') as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch X1 mainnet validator data over read-only RPC")
    parser.add_argument('--rpc-url', default=RPC_URL, help=f"RPC URL to connect to (default: {RPC_URL})")
    parser.add_argument('--output-dir', default=OUTPUT_DIR, help=f"Directory to save validators.json in (default: {OUTPUT_DIR})")
    # The workflow still passes this. There is nothing slow left to skip.
    parser.add_argument('--fast', action='store_true', help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    global RPC_URL
    args = parse_args(argv)
    RPC_URL = args.rpc_url

    try:
        data = collect()
        os.makedirs(args.output_dir, exist_ok=True)
        output_file = os.path.join(args.output_dir, 'validators.json')
        write_json_atomic(output_file, data)
    except Exception as e:
        logger.error(f"Nothing published, the last good file is unchanged: {e!r}")
        return 1

    meta = data["metadata"]
    logger.info(f"Saved {output_file}: {meta['totalValidators']} validators, "
                f"{meta['delinquentValidators']} delinquent, epoch {meta['epoch']}, slot {meta['currentSlot']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
