"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot JSON and writes {"ranked": [...]}: at most ten eligible
game ids (visits under 25,000), likeliest first, or an empty list when the
week looks like one where nothing breaks out.

Method. Every eligible game gets a staying-power score from a small
logistic model over spike-robust growth features: a Theil-Sen log slope of
daily visits, the fitted daily level, the recent level, the favourites
share and the session length (both capped, so one extreme value cannot
dominate), the game's age, and a projector that grows the fitted daily
level at the fitted rate for ten more days and then holds it flat,
compared with the visits still needed to reach 100,000. That score is
fused by rank with a growth-margin rank (fitted log slope, young games'
slopes shrunk by the square of their share of nonzero days, minus the
sustained daily growth rate the game would need to reach 100,000 in
30 days). The week's kind is read off the median per-game slope and the
share of fast growers: a week where nothing broke out gets an empty list,
a viral week picks ten, a normal week six, a quiet week three.

The model's weights were fitted on the kit's twelve public practice
snapshots. Pure standard library, deterministic (no randomness, no clock,
no network); two runs over the same snapshot write identical bytes.
"""

import json
import math
import os
import sys

# Logistic-model weights, fitted on the kit's twelve practice snapshots.
# FEATURES, in order: Theil-Sen log slope, log fitted level, favourites
# share (capped at 0.08), session length in minutes (capped at 25), log
# days since release, projector reach, flat-pace reach, spike ratio,
# slope weighted by nonzero-day share, nonzero-day share.
FEATURE_MEANS = [
    0.0081, 4.63947, 0.048552, 13.410581, 3.572775,
    -3.324145, -3.325665, 0.502255, 0.008045, 0.852258,
]
FEATURE_SDS = [
    0.093, 1.490746, 0.021986, 6.651695, 1.581743,
    1.691643, 1.634334, 0.521247, 0.061732, 0.287697,
]
FEATURE_WEIGHTS = [
    0.140918, 0.721253, 0.586948, 0.317786, -0.161288,
    0.903092, 0.128186, -0.76958, 0.732181, -0.102599,
]
MODEL_BIAS = -6.09735

TARGET_VISITS = 100000
MAX_VISITS = 25000
HORIZON_DAYS = 30
GROWTH_DAYS = 10
MAX_SLOPE = 0.3


def median(values):
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        return 0.0
    if count % 2:
        return ordered[count // 2]
    return 0.5 * (ordered[count // 2 - 1] + ordered[count // 2])


def theil_sen(daily):
    """Spike-robust log slope and intercept of a game's daily visits."""
    points = [(i, math.log(v + 1.0)) for i, v in enumerate(daily) if v > 0]
    if len(points) < 2:
        return 0.0, 0.0
    slopes = []
    for a in range(len(points)):
        for b in range(a + 1, len(points)):
            slopes.append((points[b][1] - points[a][1])
                          / (points[b][0] - points[a][0]))
    slope = median(slopes)
    intercept = median([y - slope * t for t, y in points])
    return slope, intercept


def game_features(game):
    """Growth and staying-power features of one game, plus its margin."""
    daily = game["daily_visits"]
    span = len(daily)
    nonzero = sum(1 for v in daily if v > 0)
    share = nonzero / span if span else 0.0
    slope, intercept = theil_sen(daily)
    shrunk = slope * share * share
    fitted_level = math.exp(intercept + slope * (span - 1)) if nonzero >= 2 else 1.0
    recent_days = [v for v in daily if v > 0][-3:]
    recent_level = sum(recent_days) / len(recent_days) if recent_days else 0.0
    level = fitted_level if nonzero >= 7 else max(recent_level, 1.0)
    growth = min(shrunk, MAX_SLOPE)
    projected = sum(level * math.exp(growth * min(t, GROWTH_DAYS))
                    for t in range(1, HORIZON_DAYS + 1))
    visits = game["visits"]
    need = TARGET_VISITS - visits
    reach = math.log(max(projected, 1.0) / need) if need > 0 else 3.0
    reach = max(-9.0, min(3.0, reach))
    required = math.log(max(need, 1) / (30.0 * max(level, 1.0))) / 15.0
    margin = shrunk - required
    favourites = min(game["favorites"] / max(visits, 1), 0.08)
    session = min(game["avg_session_min"], 25.0)
    flat_pace = math.log(max(recent_level * 30.0, 1.0) / need) if need > 0 else 0.0
    spike = math.log(max(max(daily), 1) / max(recent_level, 1.0))
    features = [
        slope,
        math.log(max(level, 1.0)),
        favourites,
        session,
        math.log(max(game["days_since_release"], 1)),
        reach,
        flat_pace,
        spike,
        slope * share,
        share,
    ]
    return features, margin


def logistic_score(features):
    total = MODEL_BIAS
    for value, mean, sd, weight in zip(
            features, FEATURE_MEANS, FEATURE_SDS, FEATURE_WEIGHTS):
        total += weight * (value - mean) / sd
    return total


def week_pick_count(slopes):
    """How many games to pick, from the week's growth climate.

    A median slope far below zero with few fast growers is a week where
    nothing broke out (pick nothing); a high median slope is viral (ten);
    a middling slope with a solid share of fast growers is normal (six);
    the rest is quiet (three).
    """
    if not slopes:
        return 0
    middle = median(slopes)
    fast = sum(1 for s in slopes if s > 0.05) / len(slopes)
    very_fast = sum(1 for s in slopes if s > 0.10) / len(slopes)
    if middle < -0.011:
        return 0
    if middle >= 0.018:
        return 10
    if very_fast + 0.5 * fast >= 0.26:
        return 6
    return 3


def rank_snapshot(snapshot):
    games = snapshot.get("games", [])
    eligible = [g for g in games if g["visits"] < MAX_VISITS]
    if not eligible:
        return []
    scored = []
    slopes = []
    for game in eligible:
        features, margin = game_features(game)
        slopes.append(features[0])
        scored.append((game["id"], logistic_score(features), margin))
    by_score = sorted(scored, key=lambda row: (-row[1], row[0]))
    rank_score = {row[0]: i + 1 for i, row in enumerate(by_score)}
    by_margin = sorted(scored, key=lambda row: (-row[2], row[0]))
    rank_margin = {row[0]: i + 1 for i, row in enumerate(by_margin)}
    fused = sorted(
        scored,
        key=lambda row: (
            (3 * rank_score[row[0]] + 2 * rank_margin[row[0]]) / 5.0,
            -row[1],
            row[0],
        ),
    )
    picks = week_pick_count(slopes)
    return [row[0] for row in fused[:picks]]


def input_paths():
    if len(sys.argv) >= 2:
        given = sys.argv[1]
        if os.path.isdir(given):
            return sorted(os.path.join(given, name)
                          for name in os.listdir(given)
                          if name.endswith(".in"))
        return [given]
    folder = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    if os.path.isdir(folder):
        return sorted(os.path.join(folder, name)
                      for name in os.listdir(folder)
                      if name.endswith(".in"))
    return []


def output_path(input_path):
    if len(sys.argv) >= 3:
        return sys.argv[2]
    folder = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    stem = os.path.basename(input_path)
    if stem.endswith(".in"):
        stem = stem[:-3]
    return os.path.join(folder, stem + ".out")


def main():
    for path in input_paths():
        with open(path, "r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        ranked = rank_snapshot(snapshot)
        out = output_path(path)
        folder = os.path.dirname(out)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(out, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
