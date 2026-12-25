# X1 Validator Statistics

A scheduled GitHub Action that publishes data about every X1 mainnet validator as one JSON file:

https://raw.githubusercontent.com/TreeCityWes/x1-val-stats/refs/heads/main/public/data/validators.json

## Automated updates

`.github/workflows/update-validators.yml` runs `fetch_validators.py`, adds self-stake with `merge_selfstake.py`, and commits the file to `main`.

- The schedule asks for a run every 5 minutes, but GitHub delays and skips scheduled runs. In December 2026 it ran about 4 times a day. Check `metadata.lastUpdated` for the age of the data.
- Merging a change to `fetch_validators.py` or that workflow starts a run straight away.
- If a source fails or sends too little, its good values stay published. See [When a source fails](#when-a-source-fails).

## Output

`validators` has one entry per validator, largest stake first. `metadata` has totals and timestamps, and `performance` has averages. Stake amounts are in lamports (1 XNT = 1,000,000,000 lamports).

### Unknown values

When a value can't be known:

- numbers are `-1`, except the ports, `featureSet` and `shredVersion`, which are `0`
- text is blank, except `version`, which is `unknown`
- the field is listed in that validator's `unknownFields`

**Check for `-1` before showing or averaging a number.** `skipRate` is `-1` for a validator that had no leader slots to skip.

Validator fields are never null, and only these can be missing:

- `infoAddress`, for validators that haven't published their details
- `selfStake` and `selfStakeStrict`, for validators x1.ninja has no value for

`metadata.selfStake` is missing if self-stake has never been fetched, and can contain nulls.

### Fields to read with care

| Field | Meaning |
|---|---|
| `skipRate`, `blockProductionRate` | Percent of leader slots, 0 to 100 |
| `totalSlots`, `leaderSlots`, `blocksProduced`, `skippedSlots` | Counts over the last epoch's worth of slots, about a day. The exact range is in `metadata.sources.blockProduction`. |
| `stakePercent` | Percent of all stake on the network |
| `performanceScore` | 100, less 20 if the validator isn't voting and 0.8 for each percent of slots skipped |
| `uptimePercent` | 100 if the validator is voting, 0 if not. It isn't measured uptime. |
| `credits` | 0 if the validator hasn't earned credits in the current epoch |
| `tpuPort` | The QUIC port, which X1 nodes now use for transactions |
| `ipAddressCensored` | IP address with the end hidden. `ipAddress` is always blank, on purpose. |
| `upcomingLeaderSlots` | Not collected, so always `-1` |

## When a source fails

A reply is only used if it covers at least 80% of the validators that the published file already covers. The largest real drop between two runs was 7%, across 200 published files from October to December 2026. Every accepted reply becomes the next baseline, so a gradual decline still gets published.

| Source | If its reply is missing or too short |
|---|---|
| Validator list | Nothing is published and the script exits with an error. This also happens if no validator is voting, or if the epoch reply fails or is out of date. |
| `validatorInfo` (names, websites, icons), `nodes` (version, IP address, ports, `featureSet`, `shredVersion`), `slot` (`currentSlot`, `slotsBehind`, `timeBehindSeconds`), `selfStake` | The previous values are kept, and everything else is updated. |
| `blockProduction` (slot counts and rates) | The same. This reply also has to account for every slot in the range, because each slot has exactly one leader. |

`metadata.sources` has an entry for each source except the validator list. `stale` is `true` when the previous values were kept, and `lastUpdated` says how old they are, or is blank if there were none. The run itself still shows as green even when nothing is published, because the workflow ignores the script's exit code, so check `metadata.lastUpdated` too.

**After a real drop of more than 20%,** those values stay frozen until someone accepts it. Check that the drop is real, then run both scripts once with `ACCEPT_DROP=1` and commit the result. An empty reply is never accepted.

## Run it yourself

You need Python 3.8 or newer. There is nothing else to install.

```bash
python fetch_validators.py --rpc-url https://rpc.mainnet.x1.xyz
```

It only reads from the network, and needs no wallet.

| Option | Environment variable | Default |
|---|---|---|
| `--rpc-url` | `RPC_URL` | `https://rpc.mainnet.x1.xyz` |
| `--output-dir` | `OUTPUT_DIR` | `public/data` |
| | `MAX_RETRIES` | `3` attempts per RPC call |
| | `RETRY_DELAY` | `5` seconds before the first retry, doubling each time |
| | `ACCEPT_DROP` | Off. Set to `1` to publish a drop of more than 20%. |

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests use made-up data and don't need the network.

## Cloning

Every run adds a commit, so the full history is over 430 MB. Clone only the latest version:

```bash
git clone --depth 1 https://github.com/TreeCityWes/x1-val-stats.git
```
