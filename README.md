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

**These fields aren't collected yet and are always 0 or blank:** `skipRate`, `stakePercent`, `leaderSlots`, `blocksProduced`, `skippedSlots`, `totalSlots`, `blockProductionRate`, `upcomingLeaderSlots`, `ipAddress`, `ipAddressCensored`, `gossipPort`, `tpuPort`, `rpcPort` and `shredVersion`. Don't read them as real zeros.

More to read with care:

- `selfStake` is missing for validators x1.ninja has no value for, and `infoAddress` for those that haven't published their details. `metadata.selfStake` is missing if self-stake has never been fetched, and can contain nulls.
- `uptimePercent` is 100 for a validator that is voting and 0 for one that isn't. It isn't measured uptime.
- `credits` is 0 for a validator that hasn't earned credits in the current epoch.

## When a source fails

A reply is only used if it covers at least 80% of the validators that the published file already covers. The largest real drop between two runs was 7%, across 200 published files from October to December 2026. Every accepted reply becomes the next baseline, so a gradual decline still gets published.

| Source | If its reply is missing or too short |
|---|---|
| Validator list | Nothing is published and the script exits with an error. This also happens if no validator is voting. |
| `validatorInfo` (names, websites, icons), `nodes` (version, `featureSet`), `slot` (`currentSlot`, `slotsBehind`, `timeBehindSeconds`), `selfStake` | The previous values are kept, and everything else is updated. |

`metadata.sources` has an entry for each source in the second row. `stale` is `true` when the previous values were kept, and `lastUpdated` says how old they are. The run itself still shows as green even when nothing is published, because the workflow ignores the script's exit code, so check `metadata.lastUpdated` too.

**After a real drop of more than 20%,** those values stay frozen until someone accepts it. Check that the drop is real, then run both scripts once with `ACCEPT_DROP=1` and commit the result. An empty reply is never accepted.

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
| | `ACCEPT_DROP` | Off. Set to `1` to publish a drop of more than 20%. |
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
