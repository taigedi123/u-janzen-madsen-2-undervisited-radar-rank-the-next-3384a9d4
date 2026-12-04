# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/taigedi123/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/taigedi123/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster that ranks under-25,000-visit Roblox games by how likely they are to pass 100,000 visits within 30 days. It reads one snapshot JSON from `/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`.

## How it works

Two independent signals are fused (2:1 by rank):

1. **Logistic model** (37 features, fitted on the 12 public practice snapshots): sustained growth via a spike-robust Theil–Sen log slope, recent level, favourites share, session length, age, and a projector that grows the fitted daily level at the fitted rate for 10 more days and then holds it flat, compared with the visits still needed to reach 100,000.
2. **Growth-margin rank**: fitted log slope minus the sustained daily growth rate the game would need to reach 100,000 in 30 days. A young game's slope is shrunk by `(nz/14)²`, because a 1–4 day launch ramp says almost nothing about the next 30 days.

The week type is read off the platform drift (total daily visits, established games' drift, median per-game slope, share of fast growers): a week whose established games drift down and whose median game shrinks is answered with an empty list (a nothing-broke-out week scores 1 only for `[]`); viral weeks pick 10, normal weeks 6, quiet weeks 3.

## Results on the public examples

| case | score | bar |
| --- | --- | --- |
| ex1 (worked example) | 1.00 | 1.0 ✓ |
| p01–p03 (quiet) | 0.47 / 0.47 / 0.77 | 0.4 ✓ |
| p04–p06 (normal) | 0.73 / 0.49 / 0.51 | 0.4 ✓ |
| p07–p09 (viral) | 0.70 / 0.94 / 0.67 | 0.4 ✓ |
| p10–p12 (nothing broke out) | 1.00 / 1.00 / 1.00 | 0.4 ✓ |

13/13 passed — 100/100 dev points. Leave-one-case-out (train on 11, test the 12th) also passes 12/12. Runs in ~0.1 s per case (cap 2 s), pure Python stdlib, deterministic.

## Run it

```sh
python3 main.py /path/to/<id>.in /path/to/<id>.out
# or, as the grader runs it (single case mounted at /input):
python3 main.py
```

---

<sub>Entered on [make.fun](https://make.fun/?ref=5xww654b&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
