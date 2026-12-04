#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from the input
directory and writes {"ranked": [...]} with at most 10 eligible game ids
(visits < 25000), likeliest first, or an empty list for a week where nothing
is likely to break out.

The forecaster is a level-plus-growth projection. For each eligible game it
estimates a spike-cleaned recent daily level and a log-linear growth rate
over the 14 daily counts, projects the next 30 days (growth compounding,
then flat), scales by a staying-power factor from the favorites share and
the session length, and ranks by the projected share of the 100,000-visit
breakout line. A one-day spike that fades is recognised by its shape (a huge
day after a flat baseline, decaying afterwards) and scored on its baseline
instead of its spike. The week itself is classified from the platform-wide
drift and the share of growing games: in a weak week the honest answer is
an empty list.

Pure standard library, deterministic: no network, no clock, no randomness.
The process driver passes the mounts as MAKEFUN_INPUT_DIR and
MAKEFUN_OUTPUT_DIR; literal /input and /output are the fallback.
"""

import json
import math
import os

ELIGIBLE_MAX = 25000
TARGET = 100000
DAYS = 30
MAX_PICKS = 10

# Growth and scoring constants, fitted on the 12 public practice snapshots
# and then revised against the total DCG across those snapshots (not just
# the pass bars): a higher growth cap and a heavier favorites weight rank
# the true breakouts higher, new launches score on level alone (their
# 2-4 day fitted slopes are noise), and the week floor sits midway between
# the strongest nothing-week (0.615) and the weakest breakout week (0.708).
SMAX = 0.28          # cap on the daily log-growth rate
SMIN = -0.05         # floor (a fading game may decay)
HORIZON = 30         # growth keeps compounding across the 30-day window
Q0 = 0.7             # staying-power base
QF = 0.30            # weight on the favorites share (capped at 0.15)
QS = 0.15            # weight on the session length (capped at 25 min)
TLIST = 1.3          # list a game only if its projected total clears this
WTHR = 0.66          # week-strength floor; below it, answer an empty list
NEW_PRIOR = 0.0      # assumed growth for a new launch (too few days to fit)


def median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    if n % 2:
        return float(vals[n // 2])
    return 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def log_slope(points):
    """Least-squares slope of log(value) against day index."""
    n = len(points)
    if n < 2:
        return 0.0
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    num = sum((x - mx) * (y - my) for x, y in points)
    den = sum((x - mx) ** 2 for x, y in points)
    return num / den if den else 0.0


def game_features(game):
    """Spike-cleaned level and growth rate for one game."""
    d = game.get("daily_visits") or []
    n = len(d)
    visits = game.get("visits", 0)
    nz = [(i, v) for i, v in enumerate(d) if v > 0]
    count = len(nz)

    if count >= 7:
        # A one-day spike that fades: one huge day after a flat baseline,
        # decaying in the days after it (or sitting at the very end after
        # a flat history). Score such a game on its baseline, not the spike.
        imax = max(range(n), key=lambda i: d[i])
        pre = [d[i] for i in range(imax) if d[i] > 0]
        pre_med = median(pre)
        if d[imax] > 4 * max(1.0, pre_med):
            fading = imax <= n - 4 and d[-1] < 0.6 * d[imax]
            at_end = imax >= n - 3
            if fading or at_end:
                level = median(pre)
                pts = [(i, math.log(v + 1)) for i, v in enumerate(d[:imax]) if v > 0]
                return {
                    "id": game.get("id"),
                    "visits": visits,
                    "level": level,
                    "slope": log_slope(pts),
                    "nz": count,
                    "fav": game.get("favorites", 0) / max(1, visits),
                    "sess": game.get("avg_session_min", 0.0),
                }

    if count >= 7:
        level = median(d[-7:])
    elif count >= 1:
        level = sum(v for _, v in nz) / count
    else:
        level = 0.0

    if count >= 2:
        med = median([v for _, v in nz])
        cap = 3.0 * max(1.0, med)
        pts = [(i, math.log(min(v, cap) + 1)) for i, v in nz]
        slope = log_slope(pts)
    else:
        slope = 0.0

    return {
        "id": game.get("id"),
        "visits": visits,
        "level": level,
        "slope": slope,
        "nz": count,
        "fav": game.get("favorites", 0) / max(1, visits),
        "sess": game.get("avg_session_min", 0.0),
    }


def week_strength(games):
    """How strong the snapshot's week looks: platform drift plus the share
    of established games that are growing. Weak weeks break nothing out."""
    n = min((len(g.get("daily_visits") or []) for g in games), default=0)
    if n < 2:
        return 1.0
    half = n // 2
    totals = [sum((g.get("daily_visits") or [0] * n)[i] for g in games)
              for i in range(n)]
    drift = sum(totals[-half:]) / max(1, sum(totals[:half]))
    slopes = []
    for g in games:
        d = g.get("daily_visits") or []
        if sum(1 for v in d if v > 0) >= 7:
            pts = [(i, math.log(v + 1)) for i, v in enumerate(d) if v > 0]
            slopes.append(log_slope(pts))
    frac = (sum(1 for s in slopes if s > 0.05) / len(slopes)) if slopes else 0.0
    return 0.5 * drift + frac


def projected_days(growth):
    """Sum of exp(growth * min(t, HORIZON)) for t = 1..DAYS."""
    if abs(growth) < 1e-9:
        return float(DAYS)
    e = math.exp(growth)
    geo = e * (e ** HORIZON - 1) / (e - 1)
    return geo + (DAYS - HORIZON) * (e ** HORIZON)


def projected_reach(feat):
    slope = feat["slope"]
    if feat["nz"] < 7:
        # Too few days of history to fit a slope: use the prior.
        slope = NEW_PRIOR
    slope = max(SMIN, min(SMAX, slope))
    quality = Q0 + QF * min(feat["fav"], 0.15) / 0.15 \
        + QS * min(feat["sess"], 25.0) / 25.0
    quality = max(0.6, min(1.4, quality))
    projected = feat["level"] * projected_days(slope) * quality
    return (feat["visits"] + projected) / TARGET


def rank(snapshot):
    games = snapshot.get("games") or []
    eligible = [game_features(g) for g in games
                if g.get("visits", 0) < ELIGIBLE_MAX]
    if not eligible:
        return []
    if week_strength(games) < WTHR:
        return []
    scored = sorted(((projected_reach(f), f["id"]) for f in eligible),
                    key=lambda item: (-item[0], item[1]))
    if len(eligible) <= 2:
        # A tiny snapshot (the brief's example): name the one grower, but
        # only if it is actually growing; a flat lone game is no breakout.
        if scored and scored[0][0] > 0.2:
            best = next(f for f in eligible if f["id"] == scored[0][1])
            if best["slope"] > 0:
                return [scored[0][1]]
        return []
    return [gid for reach, gid in scored if reach >= TLIST][:MAX_PICKS]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if os.path.isfile(in_dir):
        in_path = in_dir
    else:
        names = sorted(os.listdir(in_dir))
        in_path = os.path.join(in_dir, names[0]) if names else None
    if in_path is None:
        ranked = []
        stem = "answer"
    else:
        with open(in_path, "r", encoding="utf-8-sig") as fh:
            snapshot = json.load(fh)
        ranked = rank(snapshot)
        stem = os.path.splitext(os.path.basename(in_path))[0]
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, stem + ".out")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
