#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads a snapshot from /input/<id>.in (one case mounted at a time) and writes
{"ranked": [...]} to /output/<id>.out. Optional argv: main.py [input_dir
output_dir] for local testing; defaults are /input and /output.

v1: heuristic fusion of a physics projection (recent daily level compounded
at a shrunken growth slope over the next 30 days, compared with the visits
still needed to reach 100,000) and a within-snapshot composite z-score
ranker, behind a platform-drift guard that answers the empty list on
no-breakout weeks. Python 3 standard library only, deterministic.

v2: adds a ridge regression fitted on the 12 practice snapshots
(train/fit.py writes weights.json; the ridge predicts sqrt(30-day gain)
from the features below, and its margin over the visits still needed is
the fused score's first term), recalibrates the drift guard and the
pick cap against the practice weeks, and drops games released more than
60 days ago from the picks: in all 12 practice snapshots no such game
broke out (0 of 868, against 68 of 1,457 younger eligible games).
"""

import json
import math
import os
import sys

ELIGIBLE_MAX_VISITS = 25000
TARGET_VISITS = 100000
HORIZON_DAYS = 30
MAX_PICKS = 10


def observed_daily(game):
    """Daily counts since release: the last min(len, days_since_release)
    entries (earlier entries of a young game are pre-release zeros)."""
    daily = game["daily_visits"]
    n = min(len(daily), max(1, int(game["days_since_release"])))
    return daily[len(daily) - n:]


def log_slope(obs):
    """Least-squares slope of log1p(daily visits) per day, shrunk toward 0
    by n/(n+5): a slope from a few days of history is mostly noise."""
    n = len(obs)
    if n < 2:
        return 0.0
    xs = list(range(n))
    ys = [math.log1p(v) for v in obs]
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return (num / den) * (n / (n + 5.0))


def recent_slope(obs, days=7):
    """Shrunken log slope over just the last `days` observed days: the
    sustained growth rate the physics projection compounds at."""
    if len(obs) <= days:
        return log_slope(obs)
    return log_slope(obs[-days:])


def mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def game_features(game):
    obs = observed_daily(game)
    n = len(obs)
    last3 = mean(obs[-3:])
    first3 = mean(obs[:3])
    slope = log_slope(obs)
    visits = game["visits"]
    needed = max(1, TARGET_VISITS - visits)

    # Physics projection: compound the last-3-days level at the sustained
    # growth rate s for 20 days, gain = last3 * (exp(20 s) - 1) / s, and
    # compare with the visits still needed to reach 100,000.
    s = max(-0.05, min(0.35, slope))
    if abs(s) < 1e-9:
        gain = last3 * 20.0
    else:
        gain = last3 * (math.exp(20.0 * s) - 1.0) / s
    physics_margin = math.log1p(gain) - math.log1p(needed)

    prev3 = mean(obs[-6:-3]) if n >= 6 else mean(obs[: max(1, n - 3)])
    momentum = math.log((last3 + 1.0) / (prev3 + 1.0))
    m = mean(obs)
    if m > 0:
        var = mean([(v - m) ** 2 for v in obs])
        consistency = 1.0 / (1.0 + math.sqrt(var) / m)
    else:
        consistency = 0.0
    spike = (max(obs) if obs else 0) / (m + 1.0)

    # Regression projection: extend the fitted log-linear trend itself
    # (not just the last-3 level) over the next 30 days.
    if n >= 2:
        xs = list(range(n))
        ys = [math.log1p(v) for v in obs]
        mx = sum(xs) / n
        my = sum(ys) / n
        den = sum((x - mx) ** 2 for x in xs)
        b_raw = (sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
                 if den else 0.0)
        b = max(-0.05, min(0.35, b_raw * (n / (n + 5.0))))
        last_level = math.expm1(my + b_raw * ((n - 1) - mx))
        r = math.exp(b)
        if abs(r - 1.0) < 1e-9:
            proj_gain = last_level * HORIZON_DAYS
        else:
            proj_gain = last_level * r * (r ** HORIZON_DAYS - 1.0) / (r - 1.0)
    else:
        proj_gain = last3 * HORIZON_DAYS
    proj_margin = math.log1p(max(0.0, proj_gain)) - math.log1p(needed)
    early_slope = log_slope(obs[:-7]) if n > 7 else slope
    return {
        "id": game["id"],
        "slope": slope,
        "slope_recent": recent_slope(obs),
        "level": math.log1p(last3),
        "req_gap": math.log1p(needed / HORIZON_DAYS) - math.log1p(last3),
        "growth_span": math.log((last3 + 1.0) / (first3 + 1.0)),
        "fav_share": game["favorites"] / max(1, visits),
        "session": float(game["avg_session_min"]),
        "age": math.log1p(int(game["days_since_release"])),
        "log_visits": math.log1p(visits),
        "momentum": momentum,
        "consistency": consistency,
        "spike": spike,
        "physics_margin": physics_margin,
        "proj_margin": proj_margin,
        "flat_margin": math.log1p(last3 * HORIZON_DAYS) - math.log1p(needed),
        "pace": math.log1p(visits / max(1, int(game["days_since_release"]))),
        "recent_share": sum(obs[-3:]) / max(1, visits),
        "accel": recent_slope(obs) - early_slope,
        "slope_x_fav": slope * (game["favorites"] / max(1, visits)),
        "needed": needed,
        "days": int(game["days_since_release"]),
    }


# The ridge regression's inputs, in weights.json order.
RIDGE_FEATURES = [
    "level", "req_gap", "slope", "slope_recent", "growth_span",
    "fav_share", "session", "age", "spike", "momentum", "consistency",
    "physics_margin", "log_visits", "proj_margin", "flat_margin",
    "pace", "recent_share", "accel", "slope_x_fav",
]

_WEIGHTS = None
_WEIGHTS_TRIED = False


def load_weights():
    """The fitted ridge weights shipped beside this file (train/fit.py
    writes them); None when absent, so the heuristic signals still run."""
    global _WEIGHTS, _WEIGHTS_TRIED
    if _WEIGHTS_TRIED:
        return _WEIGHTS
    _WEIGHTS_TRIED = True
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "weights.json")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            _WEIGHTS = json.load(fh)
    except (OSError, ValueError):
        _WEIGHTS = None
    return _WEIGHTS


def ridge_predict(weights, feats):
    """The ridge's raw prediction for one game's feature dict, in the
    target units weights.json was fitted on (sqrt of the 30-day gain
    for the shipped weights)."""
    total = weights["intercept"]
    for name, mu, sd, coef in zip(weights["features"], weights["mean"],
                                  weights["sd"], weights["coef"]):
        total += coef * (feats[name] - mu) / sd
    return total


def zscores(values):
    n = len(values)
    if n == 0:
        return []
    m = mean(values)
    var = mean([(v - m) ** 2 for v in values])
    sd = math.sqrt(var)
    if sd < 1e-12:
        return [0.0] * n
    return [(v - m) / sd for v in values]


def platform_drift(games):
    """Last-3-days vs first-3-days total daily visits over games with a
    full 14-day real window (released at least 14 days ago); falls back to
    every game when no such game exists (the brief's short example)."""
    pool = [g for g in games
            if int(g["days_since_release"]) >= 14 and len(g["daily_visits"]) >= 14]
    if not pool:
        pool = list(games)
    first = sum(sum(g["daily_visits"][:3]) for g in pool)
    last = sum(sum(g["daily_visits"][-3:]) for g in pool)
    if first <= 0:
        return 1.0
    return last / first


def established_drift(games):
    """Last-3-days vs first-3-days total daily visits over established
    games only (25,000+ visits): the rules name the established games'
    drift as the mark of the week's kind, and it is unpolluted by the
    few small games exploding or dying. Falls back to the wider drift
    pool when a snapshot has no established games."""
    pool = [g for g in games if g["visits"] >= ELIGIBLE_MAX_VISITS]
    if not pool:
        return platform_drift(games)
    first = sum(sum(g["daily_visits"][:3]) for g in pool)
    last = sum(sum(g["daily_visits"][-3:]) for g in pool)
    if first <= 0:
        return 1.0
    return last / first


def rank(snapshot, weights=None):
    games = snapshot["games"]
    drift = platform_drift(games)
    if drift < 0.98:
        return []  # platform shrinking: a no-breakout kind of week
    edrift = established_drift(games)
    cap = 4 if edrift < 1.00 else 7 if edrift < 1.20 else MAX_PICKS

    feats = [game_features(g) for g in games if g["visits"] < ELIGIBLE_MAX_VISITS]
    if not feats:
        return []
    if len(feats) < 5:
        # Degenerate snapshot (the brief's example has a single eligible
        # game): within-snapshot z-scores carry no information, so judge
        # on the absolute physics margin alone.
        strong = [f for f in feats if f["physics_margin"] > 0.0]
        strong.sort(key=lambda f: (-f["physics_margin"], f["id"]))
        return [f["id"] for f in strong][:cap]
    if weights is None:
        weights = load_weights()
    keys_pos = ["slope", "level", "growth_span", "fav_share", "session",
                "momentum", "consistency"]
    z = {k: zscores([f[k] for f in feats]) for k in keys_pos + ["spike"]}
    # Ridge margin: predicted 30-day gain vs the visits still needed; a
    # positive margin means the model expects a breakout. The ridge is
    # fitted on sqrt(gain) (see train/fit.py), so square its prediction
    # back into visits; a log-gain weights file is read the old way.
    if weights is not None:
        if weights.get("target") == "sqrt_gain":
            margins = [max(0.0, ridge_predict(weights, f)) ** 2 - f["needed"]
                       for f in feats]
        else:
            margins = [ridge_predict(weights, f) - math.log1p(f["needed"])
                       for f in feats]
    else:
        margins = [0.0] * len(feats)
    z_ridge = zscores(margins)
    z_phys = zscores([f["physics_margin"] for f in feats])
    scored = []
    for i, f in enumerate(feats):
        composite = sum(z[k][i] for k in keys_pos) / len(keys_pos) - 0.5 * z["spike"][i]
        score = z_ridge[i] + 0.5 * composite + 1.0 * z_phys[i]
        scored.append((score, f))
    scored.sort(key=lambda t: (-t[0], t[1]["id"]))
    picks = []
    for score, f in scored:
        if score <= 0.0 or len(picks) >= cap:
            break
        if f["days"] > 60:
            continue  # no practice breakout was ever this old
        picks.append(f["id"])
    return picks


def main(argv):
    in_dir = argv[1] if len(argv) > 1 else "/input"
    out_dir = argv[2] if len(argv) > 2 else "/output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        answer = {"ranked": rank(snapshot)}
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(answer, fh)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
