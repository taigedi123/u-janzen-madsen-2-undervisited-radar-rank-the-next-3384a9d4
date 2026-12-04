#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games likeliest to pass 100k visits.

Reads one snapshot JSON from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out.  Pure stdlib, deterministic, no network.

Method
------
For every eligible game (visits < 25,000) two independent signals are ranked:

1. A logistic model (37 features) fitted on the 12 public practice
   snapshots: sustained growth (Theil-Sen log slope, robust to one-day
   spikes), recent level, favourites share, session length, age, and a
   projector that grows the fitted level at the fitted rate for 10 more
   days and then holds it flat, compared with the visits still needed
   to reach 100,000.
2. A growth-margin rank: fitted log slope minus the sustained daily
   growth rate the game would need to reach 100,000 in 30 days.  A young
   game's slope is shrunk by (nz/14)**2, because a 1-4 day launch ramp
   says almost nothing about the next 30 days.

The fused order is 2 * logistic-rank + 1 * margin-rank.  The week type
is read off the platform drift (total daily visits, established games'
drift, median per-game slope, share of fast growers): a week whose
established games drift down and whose median game shrinks
(es + med < -0.016) is a nothing-broke-out week, answered with an empty
list; viral weeks pick 10, normal weeks 6, quiet weeks 3.  Fewer picks
in quiet weeks because the score's denominator grows with the pick
count, so a wrong extra pick costs more than a right late one gains.
"""

import json
import math
import os
import sys

# Logistic model fitted on the 12 public practice snapshots
# (l2-regularised, class-weighted).  Features, in order:
#   0 theil-sen slope, 1 OLS slope 14d, 2 OLS slope 7d, 3 OLS slope 3d,
#   4 log(last+1), 5 log(mean7+1), 6 log(mean14+1), 7 fav share,
#   8 session min, 9 log(age), 10 nonzero days, 11 max/median,
#   12 max one-day jump, 13 post-max level, 14 log(fitted last+1),
#   15 last/fitted last, 16 platform slope, 17 established slope,
#   18 median game slope, 19 share slope>0.1, 20 log(proj10/need),
#   21 log(proj30/need), 22 log(flat30/need), 23 slope*log(last+1),
#   24 slope*log(fitted last+1), 25 share of up-days, 26 slope-need,
#   27 needed rate, 28 is new launch (nz<=2), 29 nz<=4,
#   30 new*platform slope, 31 new*share, 32 new4*platform slope,
#   33 slope*platform slope, 34 slope*share, 35 fav*slope,
#   36 session*slope/20.
W = [-1.52605, 0.341255, -0.114978, -1.09042, 0.529102, -0.619859,
     -0.254656, 0.741262, 0.163716, -0.602814, 1.424538, -0.704546,
     -1.188225, 0.833012, 0.971534, -0.098418, 0.490999, -0.532829,
     0.175309, 1.104462, 0.788091, 0.158079, 0.549659, 0.987174,
     0.857746, -0.401026, -0.989788, -0.280285, -0.592501, 0.532121,
     -0.212113, 0.380891, 0.167576, -0.400033, 0.639533, -0.299335,
     0.318424]
B = -3.603141
MU = [0.008374, 0.015252, 0.014552, 0.009533, 4.727516, 4.624823,
      4.445359, 0.052467, 13.89871, 3.572775, 11.931613, 3.50278,
      3.753588, 0.677333, 4.639488, 1.508449, 0.02595, 0.008036,
      0.003309, 0.16172, -2.794348, -2.534783, -2.95077, 0.058532,
      0.058286, 0.455682, -0.153062, 0.161436, 0.056344, 0.127312,
      0.001412, 0.008828, 0.003134, 0.000785, 0.003986, 0.000551,
      0.007946]
SD = [0.093969, 0.086941, 0.143073, 0.295173, 1.571009, 1.50224,
      1.429476, 0.029847, 7.748136, 1.581743, 4.02776, 6.574814,
      7.562288, 0.269529, 1.489257, 3.231069, 0.021986, 0.018643,
      0.017473, 0.092662, 1.285983, 1.788631, 1.053474, 0.534577,
      0.534626, 0.193915, 0.124665, 0.071388, 0.230585, 0.333322,
      0.007463, 0.041831, 0.011116, 0.003404, 0.018285, 0.005561,
      0.077482]

PICKS = {"quiet": 3, "normal": 6, "viral": 10, "nothing": 0}


def ols_slope(d):
    """Log-linear OLS slope of daily visits over the nonzero days."""
    pts = [(i, math.log(v)) for i, v in enumerate(d) if v > 0]
    if len(pts) < 3:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def theil_sen(d):
    """Median pairwise log slope and median intercept (spike-robust)."""
    pts = [(i, math.log(v)) for i, v in enumerate(d) if v > 0]
    if len(pts) < 2:
        return 0.0, 0.0
    slopes = []
    for a in range(len(pts)):
        for b in range(a + 1, len(pts)):
            dx = pts[b][0] - pts[a][0]
            if dx > 0:
                slopes.append((pts[b][1] - pts[a][1]) / dx)
    if not slopes:
        return 0.0, 0.0
    slopes.sort()
    s = slopes[len(slopes) // 2] if len(slopes) % 2 else 0.5 * (
        slopes[len(slopes) // 2 - 1] + slopes[len(slopes) // 2])
    inter = sorted(y - s * x for x, y in pts)
    m = len(inter)
    inter = inter[m // 2] if m % 2 else 0.5 * (inter[m // 2 - 1] + inter[m // 2])
    return s, inter


def median(vals):
    v = sorted(vals)
    n = len(v)
    if n == 0:
        return 0.0
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def project(base, r, days_grow):
    """30-day visits if daily level grows at rate r for days_grow days."""
    total = 0.0
    cur = base
    for t in range(30):
        if t < days_grow:
            cur *= (1.0 + r)
        total += cur
    return total


def rate_needed(last, need):
    """Sustained daily growth rate for last*(1+r)^t to sum to need in 30d."""
    if last <= 0:
        return 9.9
    ratio = need / (30.0 * last)
    if ratio <= 1.0:
        return -0.1
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        val = (math.exp(30.0 * mid) - 1.0) / (30.0 * mid) if mid > 1e-9 else 1.0
        if val < ratio:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def game_rows(games):
    n = len(games[0]["daily_visits"]) if games else 0
    tot = [sum(g["daily_visits"][k] for g in games) for k in range(n)]
    ps = ols_slope(tot)
    est = [sum(g["daily_visits"][k] for g in games if g["visits"] >= 25000)
           for k in range(n)]
    es = ols_slope(est)
    slopes = [ols_slope(g["daily_visits"]) for g in games if g["visits"] < 25000]
    med = median(slopes)
    frac = (sum(1 for s in slopes if s > 0.1) / len(slopes)) if slopes else 0.0
    wf = {"ps": ps, "es": es, "med": med, "frac": frac}

    rows = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        d = g["daily_visits"]
        ts, inter = theil_sen(d)
        nz = sum(1 for v in d if v > 0)
        m7 = sum(d[-7:]) / 7.0
        m14 = sum(d) / float(len(d))
        nzvals = [v for v in d if v > 0]
        medv = median(nzvals) if nzvals else 0.0
        maxjump = 1.0
        for i in range(1, len(d)):
            if d[i - 1] > 0:
                maxjump = max(maxjump, d[i] / d[i - 1])
        am = max(range(len(d)), key=lambda i: d[i])
        post = d[-1] / d[am] if am < len(d) - 1 and d[am] > 0 else 1.0
        fit_last = math.exp(inter + ts * (len(d) - 1)) if inter != 0 else d[-1]
        need = 100000 - g["visits"]
        r = max(-0.05, min(0.30, ts))
        pr10 = project(fit_last, r, 10) / need
        pr30 = project(fit_last, r, 30) / need
        flat = 30.0 * fit_last / need
        s3 = ols_slope(d[-3:]) if sum(1 for v in d[-3:] if v > 0) >= 2 else 0.0
        ups = 0
        pairs = 0
        for i in range(1, len(d)):
            if d[i] > 0 and d[i - 1] > 0:
                pairs += 1
                if d[i] > d[i - 1]:
                    ups += 1
        frac_up = ups / max(1, pairs)
        rn = rate_needed(d[-1], need)
        is_new = 1.0 if nz <= 2 else 0.0
        is_new4 = 1.0 if nz <= 4 else 0.0
        fav = g["favorites"] / max(1, g["visits"])
        sess = g["avg_session_min"]
        x = [ts, ols_slope(d), ols_slope(d[-7:]), s3,
             math.log(d[-1] + 1), math.log(m7 + 1), math.log(m14 + 1),
             fav, sess, math.log(g["days_since_release"]),
             nz, max(d) / max(1, medv), maxjump, post,
             math.log(fit_last + 1), d[-1] / max(1, fit_last),
             ps, es, med, frac,
             math.log(pr10 + 0.01), math.log(pr30 + 0.01), math.log(flat + 0.01),
             ts * math.log(d[-1] + 1), ts * math.log(fit_last + 1),
             frac_up, ts - rn, rn, is_new, is_new4,
             is_new * ps, is_new * frac, is_new4 * ps, ts * ps, ts * frac,
             fav * ts, sess * ts / 20.0]
        rows.append({"id": g["id"], "x": x, "ts": ts, "rn": rn, "nz": nz})
    return rows, wf


def week_type(wf, n_elig):
    if n_elig >= 50 and wf["es"] + wf["med"] < -0.016:
        return "nothing"
    if wf["ps"] > 0.035 and wf["med"] > 0.02:
        return "viral"
    if wf["frac"] > 0.16:
        return "normal"
    return "quiet"


def rank(snapshot):
    rows, wf = game_rows(snapshot["games"])
    wt = week_type(wf, len(rows))
    k = PICKS[wt]
    if k == 0 or not rows:
        return []
    probs = []
    for r in rows:
        z = B
        for v, w, m, s in zip(r["x"], W, MU, SD):
            z += w * (v - m) / s
        z = max(-30.0, min(30.0, z))
        probs.append(1.0 / (1.0 + math.exp(-z)))
    porder = {rows[i]["id"]: rank for rank, i in
              enumerate(sorted(range(len(rows)), key=lambda i: -probs[i]))}
    marg = {r["id"]: r["ts"] * min(1.0, r["nz"] / 14.0) ** 2 - r["rn"]
            for r in rows}
    morder = {r["id"]: rank for rank, r in
              enumerate(sorted(rows, key=lambda r: -marg[r["id"]]))}
    combined = sorted((r["id"] for r in rows),
                      key=lambda gid: 2 * porder[gid] + morder[gid])
    return combined[:k]


def find_case():
    """Return (input_path, output_path) for this run's case.

    The grader passes the mounts as MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
    (in a container those are /input and /output; on the process driver
    they are host directories).  An explicit argv path or id overrides.
    """
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        stem = os.path.splitext(os.path.basename(sys.argv[1]))[0]
        out = sys.argv[2] if len(sys.argv) > 2 else None
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
        return sys.argv[1], out or os.path.join(out_dir, stem + ".out")
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if len(sys.argv) > 1 and sys.argv[1]:
        cid = sys.argv[1]
        return os.path.join(in_dir, cid + ".in"), os.path.join(out_dir, cid + ".out")
    for base in (in_dir, "input"):
        if os.path.isdir(base):
            ins = sorted(f for f in os.listdir(base) if f.endswith(".in"))
            if ins:
                stem = ins[0][:-3]
                return os.path.join(base, ins[0]), os.path.join(out_dir, stem + ".out")
    raise SystemExit("no case input found under " + in_dir)


def main():
    in_path, out_path = find_case()
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank(snapshot)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
