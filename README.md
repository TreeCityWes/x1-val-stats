# X1 Validator Statistics

A scheduled GitHub Action that publishes data about every X1 mainnet validator as one JSON file:

https://raw.githubusercontent.com/TreeCityWes/x1-val-stats/refs/heads/main/public/data/validators.json

## Automated updates

`.github/workflows/update-validators.yml` runs `fetch_validators.py`, adds self-stake with `merge_selfstake.py`, and commits the file to `main`.

- The schedule asks for a run every 5 minutes, but GitHub delays and skips scheduled runs. In December 2026 it ran about 4 times a day. Check `metadata.lastUpdated` for the age of the data.
- Merging a change to `fetch_validators.py` or that workflow starts a run straight away.
- If the validator data can't be fetched, the last good file stays published. The run still shows as green, because the workflow ignores the script's exit code, so check `metadata.lastUpdated`.
- If self-stake can't be fetched, the run shows a warning and publishes without the `selfStake` fields.

## Output

`validators` has one entry per validator, largest stake first. `metadata` has totals and timestamps, and `performance` has averages. Stake amounts are in lamports (1 XNT = 1,000,000,000 lamports).

### Unknown values

Fields are never null or missing. When a value can't be known:

- numbers are `-1`, except the ports, `featureSet` and `shredVersion`, which are `0`
- text is blank, except `version`, which is `unknown`
- the field is listed in that validator's `unknownFields`

**Check for `-1` before showing or averaging a number.** `skipRate` is `-1` for a validator that had no leader slots to skip.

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
