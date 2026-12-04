#!/usr/bin/env python3
"""Fit the ridge regression on the 30-day gain from the 12 practice
snapshots shipped in the make.fun kit, and write weights.json.

Usage: python3 train/fit.py [examples_dir] [lambda]

examples_dir defaults to the kit's examples/ directory in this workspace.
The feature extraction is imported from ../main.py so training and the
entry can never drift apart. The fitted target is sqrt(gain30), where
gain30 is a game's visits 30 days after the snapshot minus its visits
at the snapshot (from the reference outcomes), over eligible games only
(visits < 25,000 at the snapshot). The square root keeps the fit from
being dominated by the few enormous gainers while still separating
40k-gain near misses from 100k+ breakouts far better than a log target
did in leave-one-case-out validation (see train/validate.py); main.py
squares the prediction back into visits to form its margin.
"""

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import main as entry  # noqa: E402  the entry's own feature code

DEFAULT_EXAMPLES = os.path.expanduser(
    "~/workspace/makefun/kit-radar/"
    "u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit/examples")
CASES = [f"p{i:02d}" for i in range(1, 13)]


TARGET = "sqrt_gain"


def target_of(gain):
    """The fitted target for a raw 30-day gain."""
    return math.sqrt(gain)


def load_dataset(examples_dir, cases=CASES):
    """Return (rows, gains): one feature dict + raw 30-day gain per
    eligible game of every listed practice snapshot."""
    rows, gains = [], []
    for cid in cases:
        with open(os.path.join(examples_dir, "input", cid + ".in"),
                  encoding="utf-8") as fh:
            snap = json.load(fh)
        with open(os.path.join(examples_dir, "reference", cid + ".out"),
                  encoding="utf-8") as fh:
            ref = json.load(fh)
        outcomes = ref["outcomes"]
        for game in snap["games"]:
            if game["visits"] >= entry.ELIGIBLE_MAX_VISITS:
                continue
            if game["id"] not in outcomes:
                continue
            gain = max(0, outcomes[game["id"]] - game["visits"])
            rows.append(entry.game_features(game))
            gains.append(gain)
    return rows, gains


def solve_linear(a, b):
    """Gaussian elimination with partial pivoting for a x = b."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            m[piv][col] = 1e-12
        m[col], m[piv] = m[piv], m[col]
        d = m[col][col]
        for r in range(n):
            if r != col and m[r][col] != 0.0:
                f = m[r][col] / d
                for c in range(col, n + 1):
                    m[r][c] -= f * m[col][c]
    return [m[i][n] / m[i][i] for i in range(n)]


def fit_ridge(rows, targets, lam, feature_names=None):
    """Standardize features, solve (X'X + lam I) w = X'y with an
    unpenalized intercept. Returns the weights dict main.py consumes."""
    names = feature_names or entry.RIDGE_FEATURES
    n = len(rows)
    p = len(names)
    means, sds = [], []
    for name in names:
        vals = [r[name] for r in rows]
        mu = sum(vals) / n
        var = sum((v - mu) ** 2 for v in vals) / n
        sd = math.sqrt(var)
        means.append(mu)
        sds.append(sd if sd > 1e-12 else 1.0)
    ybar = sum(targets) / n
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for r, y in zip(rows, targets):
        z = [(r[names[j]] - means[j]) / sds[j] for j in range(p)]
        yc = y - ybar
        for i in range(p):
            xty[i] += z[i] * yc
            for j in range(p):
                xtx[i][j] += z[i] * z[j]
    for i in range(p):
        xtx[i][i] += lam
    coef = solve_linear(xtx, xty)
    return {
        "features": names,
        "mean": means,
        "sd": sds,
        "coef": coef,
        "intercept": ybar,
        "lambda": lam,
        "n_train": n,
        "target": TARGET,
    }


def main(argv):
    examples_dir = argv[1] if len(argv) > 1 else DEFAULT_EXAMPLES
    lam = float(argv[2]) if len(argv) > 2 else 5.0
    rows, gains = load_dataset(examples_dir)
    targets = [target_of(g) for g in gains]
    weights = fit_ridge(rows, targets, lam)
    out = os.path.join(ROOT, "weights.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(weights, fh, indent=1)
        fh.write("\n")
    # in-sample fit quality
    sq, base = 0.0, 0.0
    ybar = sum(targets) / len(targets)
    for r, y in zip(rows, targets):
        pred = entry.ridge_predict(weights, r)
        sq += (pred - y) ** 2
        base += (y - ybar) ** 2
    print(f"trained on {len(rows)} eligible games, lambda={lam}")
    print(f"in-sample R^2 = {1.0 - sq / base:.3f}")
    for name, c in zip(weights["features"], weights["coef"]):
        print(f"  {name:16s} {c:+.4f}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
