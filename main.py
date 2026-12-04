#!/usr/bin/env python3
"""Undervisited Radar — entrypoint.

Reads one snapshot of Roblox-style game records and writes a ranked list of
the eligible games (under 25,000 visits) most likely to pass 100,000 visits
within the next 30 days.

Method (stdlib only, no network, deterministic):
  * a week with no breakout is detected from platform-wide aggregates
    (log-slope of daily totals of established games and of all games);
    such a week gets an empty list;
  * otherwise every eligible game younger than 91 days is scored by a
    gradient-boosted tree model (weights.json, trained offline);
  * the list length is adaptive: picks are added while the expected DCG
    score keeps rising, given an estimate of how many breakouts the week
    holds (model probabilities summed, with a viral-week floor).
"""

import json
import math
import os
import sys

AGE_LIMIT = 90
VISIT_LIMIT = 25000
TARGET_VISITS = 100000
MAX_PICKS = 10

# Week with no breakout: established games fall and the platform is flat.
GATE_MATURE_SLOPE = -0.010
GATE_ALL_SLOPE = 0.005
# Viral week: established games climb and the whole platform climbs.
VIRAL_MATURE_SLOPE = 0.018
VIRAL_ALL_SLOPE = 0.035


def _slope(values):
    """Least-squares slope of a sequence against its day index."""
    n = len(values)
    if n < 2:
        return 0.0
    mean_x = (n - 1) / 2.0
    mean_y = sum(values) / n
    num = 0.0
    den = 0.0
    for i, y in enumerate(values):
        dx = i - mean_x
        num += dx * (y - mean_y)
        den += dx * dx
    return num / den if den else 0.0


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def game_features(g):
    """21 numeric features for one game record.

    daily_visits is oldest first. Shorter series (the brief's example has
    7 days and no creator) are handled by using whatever days exist.
    """
    visits = float(g.get("visits", 0) or 0)
    favs = float(g.get("favorites", 0) or 0)
    session = float(g.get("avg_session_min", 0.0) or 0.0)
    age = max(1, int(g.get("days_since_release", 1) or 1))
    daily = [float(x) for x in g.get("daily_visits", []) or []]
    n = len(daily)
    logs = [math.log1p(x) for x in daily]

    last7 = daily[-7:]
    first7 = daily[:7]
    m7 = _mean(last7)
    m14 = _mean(daily)
    last = daily[-1] if n else 0.0
    prev7 = _mean(first7)
    ratio7 = m7 / prev7 if prev7 > 0 else (10.0 if m7 > 0 else 1.0)
    slope = _slope(logs)

    # Only the days since release count as post-launch history.
    start = max(0, 14 - age) if n >= 14 else 0
    post = logs[start:]
    slope_post = _slope(post) if len(post) >= 2 else 0.0
    post7 = post[-7:]
    slope_post7 = _slope(post7) if len(post7) >= 2 else 0.0

    last3 = daily[-3:]
    prev3 = daily[-6:-3] if n >= 6 else daily[: max(0, n - 3)]
    a3 = _mean(last3)
    b3 = _mean(prev3)
    mom3 = a3 / b3 if b3 > 0 else (5.0 if a3 > 0 else 1.0)

    nz = sum(1 for x in daily if x > 0)
    peak = max(daily) if n else 0.0
    last_over_max = last / peak if peak > 0 else 0.0
    first = next((x for x in daily if x > 0), 0.0)
    log_first = math.log(first) if first > 0 else 0.0
    half = n // 2
    decel = _slope(logs[half:]) - _slope(logs[:half]) if n >= 4 else 0.0
    spike = peak / m14 if m14 > 0 else 0.0
    need = (TARGET_VISITS - visits) / 30.0
    pace = m7 / need if need > 0 else 0.0

    return [
        math.log(max(1.0, visits)),       # log visits
        favs / max(1.0, visits),          # favourite share
        session,                           # avg session minutes
        float(age),                        # age in days
        math.log(age),                     # log age
        m7,                                # mean daily, last 7 days
        m14,                               # mean daily, 14 days
        last,                              # most recent day
        prev7,                             # mean daily, first 7 days
        ratio7,                            # growth, last 7 vs first 7
        slope,                             # log-linear slope, 14 days
        slope_post,                        # slope since release only
        slope_post7,                       # slope, last 7 post-release days
        mom3,                              # momentum, last 3 vs prior 3
        float(nz),                         # nonzero days
        last_over_max,                     # last day over peak day
        log_first,                         # log first nonzero day
        decel,                             # late slope minus early slope
        spike,                             # peak over mean
        pace,                              # m7 over visits still needed/day
        math.log1p(m7),                    # log mean daily, last 7 days
    ]


def week_slopes(games):
    """Log-slopes of daily totals: established games, and all games."""
    ndays = 0
    for g in games:
        ndays = max(ndays, len(g.get("daily_visits", []) or []))
    if ndays == 0:
        return 0.0, 0.0
    tot_all = [0.0] * ndays
    tot_mat = [0.0] * ndays
    for g in games:
        dv = g.get("daily_visits", []) or []
        mature = (g.get("visits", 0) or 0) >= VISIT_LIMIT
        for i, v in enumerate(dv):
            tot_all[i] += v
            if mature:
                tot_mat[i] += v
    slope_mat = _slope([math.log(max(1.0, x)) for x in tot_mat])
    slope_all = _slope([math.log(max(1.0, x)) for x in tot_all])
    return slope_mat, slope_all


def load_weights(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def predict(weights, feats):
    """Gradient-boosted log-odds -> probability. Trees are nested lists
    [feature, threshold, left, right]; a leaf is a plain number."""
    total = weights["init"]
    lr = weights["lr"]
    for tree in weights["trees"]:
        node = tree
        while isinstance(node, list):
            feat, thr, left, right = node
            node = left if feats[feat] < thr else right
        total += lr * node
    if total >= 0:
        return 1.0 / (1.0 + math.exp(-total))
    e = math.exp(total)
    return e / (1.0 + e)


def rank_snapshot(data, weights):
    games = data.get("games", []) or []
    slope_mat, slope_all = week_slopes(games)
    if slope_mat <= GATE_MATURE_SLOPE and slope_all <= GATE_ALL_SLOPE:
        return []  # week with no breakout: empty list scores 1

    scored = []
    prob_sum = 0.0
    for g in games:
        if (g.get("visits", 0) or 0) >= VISIT_LIMIT:
            continue
        if (g.get("days_since_release", 1) or 1) > AGE_LIMIT:
            continue
        p = predict(weights, game_features(g))
        scored.append((p, str(g["id"])))
        prob_sum += p
    scored.sort(key=lambda t: (-t[0], t[1]))
    if not scored:
        return []

    viral = slope_mat >= VIRAL_MATURE_SLOPE and slope_all >= VIRAL_ALL_SLOPE
    # The summed probabilities track the true breakout count closely
    # (in-sample: 12.1 vs 15, 12.0 vs 14, 14.8 vs 16 on viral weeks), so a
    # large sum is itself evidence of a viral week even when the platform
    # slopes sit below the viral cut.
    if viral or prob_sum >= 8.0:
        est_breakouts = 10
    else:
        est_breakouts = min(max(int(round(prob_sum)), 2), 10)

    # DCG weights: rank i (1-based) earns 1/log2(i+1).
    disc = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]
    best_k = 0
    best_score = 0.0
    for k in range(0, min(MAX_PICKS, len(scored)) + 1):
        gain = sum(scored[i][0] * disc[i] for i in range(k))
        denom = sum(disc[i] for i in range(max(k, est_breakouts)))
        score = gain / denom if denom else 0.0
        if score > best_score + 1e-12:
            best_score = score
            best_k = k
    return [gid for _, gid in scored[:best_k]]


def run_one(in_path, out_path, weights):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    ranked = rank_snapshot(data, weights)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


def main(argv):
    here = os.path.dirname(os.path.abspath(__file__))
    weights = load_weights(os.path.join(here, "weights.json"))
    if len(argv) >= 3:
        run_one(argv[1], argv[2], weights)
    elif len(argv) == 1:
        in_dir = "/input"
        out_dir = "/output"
        os.makedirs(out_dir, exist_ok=True)
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                run_one(
                    os.path.join(in_dir, name),
                    os.path.join(out_dir, name[:-3] + ".out"),
                    weights,
                )
    else:
        sys.stderr.write("usage: main.py [input.json output.json]\n")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
