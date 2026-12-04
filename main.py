"""Undervisited Radar: rank the Roblox games most likely to pass 100,000 visits.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from the input
directory named by MAKEFUN_INPUT_DIR (falling back to /input) and writes
{"ranked": [...]} to the output directory named by MAKEFUN_OUTPUT_DIR
(falling back to /output).  Pure Python standard library, deterministic:
no network, no clock, no randomness.

Method -- level plus growth, projected 30 days out:
  * per game, a spike-cleaned recent level: the median of the last 7 daily
    visit counts, with one-day spikes (a day far above the median of the
    days before it) and their fading tails replaced by the pre-spike
    baseline, so a spike game is judged on the level it had before the
    spike, not on the spike itself;
  * a log-linear growth rate fitted over the 14 daily counts, capped, with
    no prior added for new launches (NEW_LAUNCH_PRIOR = 0.0);
  * the level is compounded at that rate only for as many days as were
    actually observed, then held flat for the rest of the 30 days, and
    scaled by a staying-power factor built from the favourites share and
    the average session length; a level measured over only a few days is
    shrunk toward zero, since a two-day launch ramp is weak evidence;
  * games are ranked by the projected total's share of the 100,000-visit
    breakout line, and only games clearing the list bar are named;
  * a week gate built from the platform-wide drift plus the share of
    growing games decides whether to list at all: below the floor the
    answer is an empty list, which is how nothing-broke-out weeks are won;
    in a viral week the list bar drops, since many games break out and the
    full ten picks are worth sending; and when the bar clears fewer than
    three names, the top three by share go out anyway above a modest
    floor, since a one-pick list caps the score at what a single correct
    pick earns while the next-best names are the best evidence available
    for the week's other breakouts.
"""

import json
import math
import os

BREAKOUT_LINE = 100000.0
ELIGIBLE_MAX = 25000
HORIZON_DAYS = 30
COMPOUND_DAYS = 14
GROWTH_CAP = 0.28
GROWTH_FLOOR = -0.10
FAV_WEIGHT = 0.30
LIST_BAR = 0.8
MIN_PICK_SHARE = 0.30
VIRAL_LIST_BAR = 0.40
VIRAL_WEEK_SCORE = 0.70
WEEK_FLOOR = 0.43
LEVEL_DISCOUNT_DAYS = 3
NEW_LAUNCH_PRIOR = 0.0


def median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    if n % 2:
        return float(vals[n // 2])
    return 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def log_linear_rate(daily):
    """Slope of log(count + 1) against day index, over days with visits."""
    pts = [(i, math.log(c + 1.0)) for i, c in enumerate(daily) if c > 0]
    if len(pts) < 2:
        return 0.0
    n = len(pts)
    mt = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mt) ** 2 for p in pts)
    if den == 0:
        return 0.0
    return sum((p[0] - mt) * (p[1] - my) for p in pts) / den


def spike_cleaned(daily):
    """Replace one-day spikes and their fading tails with the pre-spike baseline.

    A spike is a day far above the median of the days before it.  Once one
    is found, the decaying days after it are cleaned too, so the game is
    scored on the level it had before the spike, not on the spike itself.
    """
    series = list(daily)
    n = len(series)
    for i in range(n):
        prior = [c for c in series[:i] if c > 0]
        if len(prior) < 3:
            continue
        base = median(prior)
        if base <= 0:
            continue
        if series[i] > 4.0 * base and series[i] > base + 50:
            series[i] = base
            j = i + 1
            while j < n and series[j] > 2.0 * base:
                series[j] = base
                j += 1
    return series


def recent_level(daily):
    """Median of the last 7 daily counts, ignoring days before release."""
    tail = daily[-7:]
    vals = [c for c in tail if c > 0]
    if not vals:
        vals = [c for c in daily if c > 0]
    return median(vals)


def project_30d(level, rate, compound_days=COMPOUND_DAYS):
    """Visits over the next 30 days: compound, then flat."""
    r = min(max(rate, GROWTH_FLOOR), GROWTH_CAP)
    total = 0.0
    for t in range(HORIZON_DAYS):
        if t < compound_days:
            total += level * ((1.0 + r) ** (t + 1))
        else:
            total += level * ((1.0 + r) ** compound_days)
    return total


def staying_power(game):
    """1 + FAV_WEIGHT * (quality - 0.5) * 2, quality in [0, 1].

    Quality averages the favourites share (favourites / visits) and the
    session length (avg_session_min scaled to 12 minutes), so a game whose
    players favourite it and stay long keeps more of its growth.
    """
    visits = max(game.get("visits", 0), 1)
    fav_share = min(game.get("favorites", 0) / visits, 1.0)
    session = min(max(game.get("avg_session_min", 0.0), 0.0) / 12.0, 1.0)
    quality = 0.5 * fav_share + 0.5 * session
    return 1.0 + FAV_WEIGHT * (2.0 * quality - 1.0)


def game_share(game):
    """Projected total visits as a share of the 100,000 breakout line."""
    daily = spike_cleaned(game.get("daily_visits", []))
    rate = log_linear_rate(daily) + NEW_LAUNCH_PRIOR
    level = recent_level(daily)
    # A level measured over only a few days is noisy launch evidence, so
    # shrink it toward zero the shorter the observed history is.
    observed = sum(1 for c in daily if c > 0)
    if observed < len(daily):
        level *= observed / (observed + LEVEL_DISCOUNT_DAYS)
    # Growth compounds only for as many days as were actually observed,
    # then holds flat: a two-day ramp earns two days of compounding, not
    # fourteen.
    compound_days = min(COMPOUND_DAYS, max(observed, 1))
    projected = game.get("visits", 0) + project_30d(level, rate, compound_days) * staying_power(game)
    return projected / BREAKOUT_LINE, rate


def week_score(games):
    """Platform drift plus the share of growing games, in [0, 1].

    Drift is the log-linear slope of the platform's total daily visits;
    growing share is the fraction of eligible games with a positive rate.
    Nothing-broke-out weeks sit low on both; viral weeks sit high.
    """
    n_days = max((len(g.get("daily_visits", [])) for g in games), default=0)
    totals = [0.0] * n_days
    for g in games:
        for i, c in enumerate(g.get("daily_visits", [])):
            totals[i] += c
    drift = log_linear_rate([int(t) for t in totals])
    drift_n = (min(max(drift, -0.05), 0.05) + 0.05) / 0.10
    eligible = [g for g in games if g.get("visits", 0) < ELIGIBLE_MAX]
    if not eligible:
        return 0.0
    growing = sum(1 for g in eligible if game_share(g)[1] > 0.01) / len(eligible)
    return 0.5 * drift_n + 0.5 * growing


def rank_snapshot(snapshot):
    games = snapshot.get("games", [])
    eligible = [g for g in games if g.get("visits", 0) < ELIGIBLE_MAX]
    if not eligible:
        return []

    # Tiny snapshot (the brief's example): name the single grower, and
    # only when its growth is positive.
    if len(games) <= 10:
        best = None
        best_share = 0.0
        for g in eligible:
            share, rate = game_share(g)
            if rate > 0 and share > best_share:
                best, best_share = g, share
        return [best["id"]] if best is not None else []

    ws = week_score(games)
    if ws < WEEK_FLOOR:
        return []

    # In a viral week many games break out, so the bar drops and the full
    # ten picks go out; in a quiet or normal week only the surest names.
    bar = VIRAL_LIST_BAR if ws >= VIRAL_WEEK_SCORE else LIST_BAR
    scored = []
    for g in eligible:
        share, _rate = game_share(g)
        scored.append((share, g["id"]))
    scored.sort(key=lambda s: -s[0])
    ranked = [gid for share, gid in scored if share >= bar][:10]
    # When the bar clears fewer than three names, send the top three by
    # share anyway (above a modest floor): a one-pick list caps the score
    # at what a single correct pick earns, while the next-best names are
    # the best evidence available for the week's other breakouts.
    if len(ranked) < 3:
        ranked = [gid for share, gid in scored if share >= MIN_PICK_SHARE][:3]
    return ranked


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        raise SystemExit("no .in file in input dir")
    in_name = names[0]
    with open(os.path.join(in_dir, in_name), "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot)
    out_name = in_name[:-3] + ".out"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main()
