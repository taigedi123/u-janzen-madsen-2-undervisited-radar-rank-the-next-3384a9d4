# Undervisited Radar: Rank the Next Roblox Breakout

[![Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/taigedi123/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/taigedi123/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A pure-stdlib Python forecaster that reads one snapshot of Roblox game
records and ranks the games under 25,000 visits most likely to pass
100,000 visits within the next 30 days.

How it works: every eligible game gets a staying-power score from a small
logistic model over spike-robust growth features (a Theil–Sen log slope of
daily visits, the fitted and recent daily levels, the favourites share and
the session length, the game's age, and a projector that grows the fitted
daily level at the fitted rate for ten more days and then holds it flat,
compared with the visits still needed to reach 100,000). That score is
fused by rank with a growth-margin rank, and the week's kind — quiet,
normal, viral, or a week where nothing broke out — is read off the median
per-game slope and the share of fast growers, setting how many games to
pick (three, six, ten, or none). The model weights were fitted on the
kit's twelve public practice snapshots.

## Run

```sh
python3 main.py /path/to/<id>.in /path/to/<id>.out
```

With no arguments it reads every `*.in` file in `/input` (or
`MAKEFUN_INPUT_DIR`) and writes each answer to `/output/<id>.out` (or
`MAKEFUN_OUTPUT_DIR`). Deterministic, no network, no clock; one case runs
in about a tenth of a second.
