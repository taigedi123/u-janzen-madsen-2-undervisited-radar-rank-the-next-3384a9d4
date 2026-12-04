# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster that reads one snapshot of Roblox game records and writes a
ranked shortlist of the games under 25,000 total visits most likely to pass
100,000 visits within the next 30 days.

## How it works

`main.py` (pure Python 3.13 standard library, deterministic, no network, no
clock) scores every eligible game by a level-plus-growth projection:

- **Recent level** — the median of the last 7 daily visit counts, after
  cleaning one-day spikes (and their fading tails) back to the game's
  pre-spike baseline, so a flash-in-the-pan spike cannot carry a pick.
- **Growth** — a log-linear rate fitted over the 14 daily counts, capped at
  0.28/day, with no prior added for new launches.
- **Projection** — the level compounds at that rate for 14 days, then holds
  flat for the remaining 16 days, scaled by a staying-power factor built
  from the favourites share and the average session length.
- **Ranking** — games are ranked by their projected total as a share of the
  100,000-visit breakout line; only games clearing the 1.3 list bar are
  named, at most 10.
- **Week gate** — platform-wide drift plus the share of growing games
  decides whether to list at all: below the 0.66 floor the answer is an
  empty list, which is how weeks where nothing broke out are won.

## Running it

The process driver passes the mounts as `MAKEFUN_INPUT_DIR` and
`MAKEFUN_OUTPUT_DIR` environment variables (not literal `/input` and
`/output` paths). The program reads the snapshot from the input directory
and writes `{"ranked": [...]}` to the output directory.

## Grading

Grade locally with the kit:

```sh
node cli/makefun.mjs grade-local --kit . --bot <repository> --driver process
```
