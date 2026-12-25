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

**These fields aren't collected yet and are always 0 or blank:** `skipRate`, `stakePercent`, `leaderSlots`, `blocksProduced`, `skippedSlots`, `totalSlots`, `blockProductionRate`, `upcomingLeaderSlots`, `ipAddress`, `ipAddressCensored`, `gossipPort`, `tpuPort`, `rpcPort` and `shredVersion`. Don't read them as real zeros.

Two more to read with care:

- `uptimePercent` is 100 for a validator that is voting and 0 for one that isn't. It isn't measured uptime.
- `credits` is 0 for a validator that hasn't earned credits in the current epoch.

## Run it yourself

You need Python 3.8+ and the Solana CLI (the Action uses v1.18.25). There are no Python packages to install.

```bash
python fetch_validators.py --rpc-url https://rpc.mainnet.x1.xyz
```

It only reads from the network, and needs no wallet.

| Option | Environment variable | Default |
|---|---|---|
| `--rpc-url` | `RPC_URL` | `https://rpc.mainnet.x1.xyz` |
| `--output-dir` | `OUTPUT_DIR` | `public/data` |
| `--fast` | | Off. Skips `slotsBehind` and `timeBehindSeconds`, leaving them 0. |

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests use made-up data and need neither the network nor the Solana CLI.

## Cloning

Every run adds a commit, so the full history is over 430 MB. Clone only the latest version:

```bash
git clone --depth 1 https://github.com/TreeCityWes/x1-val-stats.git
```
