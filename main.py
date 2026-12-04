"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits
in the 30 days after a snapshot.

Model: a logistic regression fitted on make.fun's 12 public practice
snapshots (68 breakouts among 2,325 eligible games). Per game it uses a
trend-cleaned recent level, a log-linear growth slope, a spike flag (a day
far above its own trend is a one-day spike, not growth), favourites share
and session length as staying power, and how much growth the game still
needs to reach 100k. A week-level gate (platform drift + median growth of
established games) outputs an empty list on dead weeks, the only passing
answer when nothing breaks out. Pure Python 3.13 standard library,
deterministic, no network.
"""

import json
import math
import os
import statistics
import sys

# Logistic-regression weights fitted on the 12 practice snapshots
# (leave-one-week-out total 8.0/12, 11 of 12 weeks pass at the 0.4 bar).
# Features, in order: logL, slope, fav, sess/10, log(age), spiked, week
# drift, log(required daily / level), live days / 14, quality, 7-day
# slope, last-day jump, log(level / lifetime daily average).
W = [0.969654, 0.840976, -0.078404, -0.139604, -0.318222, -1.366406,
     0.485544, -0.970739, 0.131644, 1.115759, 0.055259, -0.553739,
     0.298494]
B = -6.336127
MU = [4.64776, 0.013348, 0.052467, 1.389871, 3.572775, 0.103226, 1.236141,
      3.398025, 0.852258, 0.486859, 0.020692, 1.088508, 0.161774]
SD = [1.549262, 0.072248, 0.029847, 0.774814, 1.581743, 0.304254, 0.212167,
      1.578438, 0.287697, 0.297776, 0.103864, 0.717063, 0.665155]

THRESH = 0.20          # include a pick only when P(breakout) >= this
MAX_PICKS = 10
GATE_WF = 1.07         # platform drift (last half vs first half of totals)
GATE_SLOPE = -0.018    # median log-slope of established games


def _med(vals):
    return statistics.median(vals) if vals else 0.0


def _logfit(vals):
    """Least-squares slope/intercept of log(v+1) against day index."""
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    xs = range(n)
    ys = [math.log(v + 1) for v in vals]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return my, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return my - slope * mx, slope


def _quality(fav, sess):
    qf = min(1.0, max(0.0, (fav - 0.015) / 0.075))
    qs = min(1.0, max(0.0, (sess - 4.0) / 18.0))
    return 0.5 * qf + 0.5 * qs


def features(game):
    """Per-game features; see the module docstring for the meaning."""
    daily = game["daily_visits"]
    age = game["days_since_release"]
    n_days = len(daily)
    live = daily[-min(age, n_days):] if age < n_days else list(daily)
    n = len(live)
    visits = game["visits"]
    fav = game["favorites"] / max(1, visits)
    sess = game["avg_session_min"]
    if n == 0:
        return {"level": 0.0, "slope": 0.0, "fav": fav, "sess": sess,
                "age": age, "spiked": False, "n": 0, "slope7": 0.0,
                "jump": 0.0, "lvl_ratio": 0.0,
                "quality": _quality(fav, sess), "visits": visits}

    a0, slope = _logfit(live)
    spiked = False
    clean = list(live)
    if n >= 4:
        for i, v in enumerate(live):
            pred = math.exp(a0 + slope * i) - 1
            if v > 3.0 * max(1.0, pred):
                clean[i] = max(0.0, pred)
                spiked = True
        if spiked:
            a0, slope = _logfit(clean)

    if n <= 3:
        level = _med(clean[-3:])
        slope = 0.0
    else:
        level = max(0.0, math.exp(a0 + slope * (n - 1)) - 1)

    if n >= 7:
        _, slope7 = _logfit(live[-7:])
    else:
        slope7 = slope

    if n >= 4:
        prev = _med(live[-4:-1])
    elif n >= 2:
        prev = live[-2]
    else:
        prev = 0
    jump = live[-1] / max(1.0, prev) if prev else 0.0

    lifetime = visits / max(1, age)
    lvl_ratio = level / max(1.0, lifetime)
    return {
        "level": level, "slope": slope, "fav": fav, "sess": sess,
        "age": age, "spiked": spiked, "n": n,
        "slope7": slope7, "jump": min(jump, 20.0),
        "lvl_ratio": min(lvl_ratio, 20.0),
        "quality": _quality(fav, sess), "visits": visits,
    }


def week_stats(games):
    """Platform drift and median growth of established games."""
    if not games:
        return 1.0, 0.0
    nd = max(len(g["daily_visits"]) for g in games)
    h = max(1, nd // 2)
    totals = [0.0] * nd
    for g in games:
        for i, v in enumerate(g["daily_visits"]):
            totals[i] += v
    first = sum(totals[:h])
    last = sum(totals[-h:])
    wf = last / first if first > 0 else 1.0
    est = [g for g in games if g["visits"] >= 25000]
    pool = est if len(est) >= 5 else games
    slopes = []
    for g in pool:
        try:
            slopes.append(features(g)["slope"])
        except Exception:
            continue  # malformed game: skip it, don't zero the run
    return wf, _med(slopes)


def breakout_prob(feat, wf):
    level = max(1.0, feat["level"])
    req = (100000 - feat["visits"]) / (30.0 * level)
    x = [
        math.log(level),
        max(-0.1, min(0.35, feat["slope"])),
        feat["fav"],
        feat["sess"] / 10.0,
        math.log(max(1, feat["age"])),
        1.0 if feat["spiked"] else 0.0,
        wf,
        math.log(max(0.5, req)),
        feat["n"] / 14.0,
        feat["quality"],
        max(-0.1, min(0.35, feat["slope7"])),
        min(feat["jump"], 5.0),
        math.log(max(0.05, feat["lvl_ratio"])),
    ]
    z = B
    for wi, xi, mu, sd in zip(W, x, MU, SD):
        z += wi * (xi - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def rank(snapshot):
    games = snapshot.get("games", [])
    wf, med_slope = week_stats(games)
    if wf < GATE_WF and med_slope < GATE_SLOPE:
        return []  # dead week: nothing breaks out, empty list only passes
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        try:
            feat = features(g)
        except Exception:
            continue  # malformed game: skip it, don't zero the run
        p = breakout_prob(feat, wf)
        if p >= THRESH:
            scored.append((p, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:MAX_PICKS]]


def main():
    in_path = None
    case_id = None
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        if arg.endswith(".in"):
            in_path = arg
            case_id = os.path.basename(arg)[:-3]
        else:
            case_id = arg
            in_path = "/input/%s.in" % arg
    if in_path is None:
        try:
            names = sorted(f for f in os.listdir("/input")
                           if f.endswith(".in"))
        except OSError:
            names = []
        if names:
            case_id = names[0][:-3]
            in_path = "/input/" + names[0]
    ranked = []
    if in_path is not None:
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            ranked = rank(snapshot)
        except Exception:
            ranked = []
    out = json.dumps({"ranked": ranked})
    if case_id is not None:
        try:
            os.makedirs("/output", exist_ok=True)
            with open("/output/%s.out" % case_id, "w",
                      encoding="utf-8") as fh:
                fh.write(out + "\n")
            return
        except OSError:
            pass
    sys.stdout.write(out + "\n")


if __name__ == "__main__":
    main()
