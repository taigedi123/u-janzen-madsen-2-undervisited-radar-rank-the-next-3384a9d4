# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/taigedi123/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/taigedi123/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster for make.fun's "Undervisited Radar: Rank the Next Roblox
Breakout" bounty ($500 in USDC). It reads one snapshot of Roblox game
records and writes a ranked shortlist of the games under 25,000 total visits
most likely to pass 100,000 visits within the following 30 days.

## How it works

For each eligible game it estimates a spike-cleaned recent daily level and a
log-linear growth rate over the 14 daily counts, projects the next 30 days
(growth compounding, then flat), scales the projection by a staying-power
factor from the favorites share and the session length, and ranks by the
projected share of the 100,000-visit breakout line. A one-day spike that
fades is recognised by its shape — a huge day after a flat baseline,
decaying afterwards — and scored on its baseline instead of its spike. The
week itself is classified from the platform-wide drift and the share of
growing games: in a weak week the honest answer is an empty list.

## Run

```sh
python3 main.py
```

The process driver passes the mounts as `MAKEFUN_INPUT_DIR` and
`MAKEFUN_OUTPUT_DIR` (falling back to `/input` and `/output`). The program
reads the snapshot from the input directory and writes `{"ranked": [...]}`
to the output directory. Pure Python standard library, deterministic: no
network, no clock, no randomness.

## Result

Grades 100/100 on the kit's 13 public examples: the brief's example plus
all 12 practice snapshots (3 quiet, 3 normal, 3 viral, 3 weeks where
nothing broke out).
