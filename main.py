#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) and writes
{"ranked": [game ids]} with at most 10 eligible games (under 25,000 total
visits) most likely to pass 100,000 visits within the following 30 days.

Method (fitted offline on the kit's 12 public practice snapshots; see
README.md and train/fit.py):
  1. Per game, extract growth/level/quality features from the 14 daily
     visit counts. Slopes are computed only over days after release and
     are shrunk toward 0 for short histories (a slope over 2-3 days is
     mostly day-to-day noise).
  2. Score each game three ways and fuse them:
     - ridge regression on log(30-day gain), turned into a margin
       (predicted log gain minus log visits still needed);
     - a within-snapshot composite z-score of growth, level, favourites,
       session length and momentum, minus spike and age penalties;
     - a physics margin: if daily visits kept growing at the sustained
       rate, what would 30 days add, versus what is still needed.
  3. Week guard: if platform-wide drift is flat/down (last 3 days vs
     first 3 days of total daily visits), the week is a no-breakout week
     and the answer is the empty list -- the only answer that scores.
  4. The list length adapts to the drift: quiet weeks get at most 3
     picks, normal weeks at most 6, viral weeks at most 10, and a pick
     is included only while its ridge margin clears a threshold.

Standard library only, deterministic, no network, no randomness.

Input/output: `python3 main.py <input> <output>`; with one argument the
output path is derived from the input path; with no arguments it reads
the single *.in file under /input and writes /output/<id>.out; as a last
resort it reads stdin and writes stdout.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------- features

FEATURES = [
    'level_ratio', 'slope14', 'slope_rel', 'slope7', 'trim_diff', 'med_diff',
    'fav_share', 'session', 'log_age', 'log_visits', 'spike', 'momentum',
    'last7_ratio', 'pos_frac', 'log_last3', 'last1_ratio', 'accel', 'zero7',
]

# Fusion / policy constants (tuned by leave-one-case-out on the 12
# practice snapshots; see train/fit.py and README.md).
PHYSICS_HORIZON = 20.0      # effective days of sustained growth
W_COMPOSITE = 0.5
W_PHYSICS = 1.0
MARGIN_THRESHOLD = -1.0     # a pick must clear this ridge margin
GUARD_DRIFT_ALL = 1.07      # below this, the week is treated as no-breakout
GUARD_DRIFT_EST = 0.93
SHRINK_K = 5.0              # slope shrinkage n / (n + k)


def _slope(vals):
    """OLS slope of log(daily + 1) against day index."""
    m = len(vals)
    if m < 2:
        return 0.0
    ys = [math.log(v + 1) for v in vals]
    mx = (m - 1) / 2.0
    my = sum(ys) / m
    num = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    den = sum((i - mx) ** 2 for i in range(m))
    return num / den if den else 0.0


def game_features(g):
    """Feature dict for one game record."""
    d = list(g.get('daily_visits') or [])
    n = len(d)
    visits = g.get('visits') or 0
    need = 100000 - visits
    req = need / 30.0
    last3 = sum(d[-3:]) / 3.0 if n else 0.0
    last7 = sum(d[-7:]) / 7.0 if n else 0.0
    first3 = sum(d[:3]) / 3.0 if n else 0.0
    age = g.get('days_since_release') or 1
    if age < 1:
        age = 1
    # Only days after release carry signal; pre-release zeros are not data.
    rel = d[max(0, n - age):] if age < n else d
    if len(rel) < 2:
        rel = d
    # Day-to-day log changes, only where both days actually happened.
    diffs = [math.log(d[i] + 1) - math.log(d[i - 1] + 1)
             for i in range(1, n) if d[i - 1] > 0 and d[i] > 0]
    ds = sorted(diffs)
    med_diff = ds[len(ds) // 2] if ds else 0.0
    trim = ds[2:-2] if len(ds) > 5 else ds
    trim_diff = sum(trim) / len(trim) if trim else 0.0
    pos_frac = (sum(1 for x in diffs if x > 0.02) / len(diffs)) if diffs else 0.0
    # Shrinkage: a slope measured over few days is mostly noise.
    shrink = len(rel) / (len(rel) + SHRINK_K)
    shrink_d = len(diffs) / (len(diffs) + SHRINK_K) if diffs else 0.0
    med = sorted(d)[n // 2] if n else 0
    spike = (max(d) / med) if med > 0 else 0.0
    return {
        'last3': last3, 'req': req, 'need': need,
        'level_ratio': last3 / req if req > 0 else 0.0,
        'last7_ratio': last7 / req if req > 0 else 0.0,
        'slope14': _slope(d),
        'slope_rel': _slope(rel) * shrink,
        'slope7': _slope(d[-7:]),
        'med_diff': med_diff * shrink_d,
        'trim_diff': trim_diff * shrink_d,
        'slope_raw': _slope(rel),
        'trim_raw': trim_diff,
        'spike': spike,
        'fav_share': (g.get('favorites') or 0) / visits if visits else 0.0,
        'session': g.get('avg_session_min') or 0.0,
        'log_age': math.log(age),
        'log_visits': math.log(visits + 1),
        'momentum': (last3 / first3) if first3 > 0 else 0.0,
        'pos_frac': pos_frac,
        'log_last3': math.log(last3 + 1),
        'last1_ratio': d[-1] / req if (n and req > 0) else 0.0,
        'accel': (last3 / last7) if last7 > 0 else 0.0,
        'zero7': sum(1 for v in d[-7:] if v == 0),
        'age': age,
    }


def platform_drift(games):
    """(all-games drift, established-games drift): total daily visits in
    the last 3 days divided by the first 3 days."""
    def drift(gs):
        f = sum(sum((g.get('daily_visits') or [0])[:3]) for g in gs)
        l = sum(sum((g.get('daily_visits') or [0])[-3:]) for g in gs)
        return (l / f) if f else 1.0
    all_d = drift(games)
    est = [g for g in games if (g.get('visits') or 0) >= 25000]
    est_d = drift(est) if est else 1.0
    return all_d, est_d


# ------------------------------------------------------------------- model

def _zscore(vals):
    m = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)) or 1.0
    return [(v - m) / sd for v in vals]


def composite_score(rows):
    """Within-snapshot composite z-score per game id."""
    keys = [('trim_diff', 1.0), ('slope_rel', 0.8), ('level_ratio', 0.9),
            ('fav_share', 0.5), ('session', 0.4), ('momentum', 0.4),
            ('pos_frac', 0.6)]
    out = {r['id']: 0.0 for r in rows}
    for k, w in keys:
        for r, z in zip(rows, _zscore([x[k] for x in rows])):
            out[r['id']] += w * z
    for r, z in zip(rows, _zscore([math.log(x['spike'] + 1) for x in rows])):
        out[r['id']] -= 0.5 * z
    for r, z in zip(rows, _zscore([x['log_age'] for x in rows])):
        out[r['id']] -= 0.4 * z
    return out


def physics_margin(f):
    """log(predicted 30-day gain) - log(visits still needed), assuming the
    sustained daily growth rate holds for PHYSICS_HORIZON effective days."""
    s = max(f['slope_rel'], 0.0)
    if s <= 1e-9 or f['last3'] <= 0:
        return -9.0
    pred = f['last3'] * (math.exp(PHYSICS_HORIZON * s) - 1.0) / s
    return math.log(pred + 1) - math.log(f['need'])


def ridge_margin(weights, f):
    """Ridge prediction of log(30-day gain) minus log(visits needed)."""
    total = weights['intercept']
    for k, w in zip(FEATURES, weights['coef']):
        total += w * (f[k] - weights['mean'][k]) / weights['sd'][k]
    return total - math.log(f['need'])


def load_weights():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'weights.json'), 'r', encoding='utf-8') as fh:
        return json.load(fh)


def rank_games(games, weights):
    """Return the ranked list of game ids for one snapshot."""
    eligible = [g for g in games if (g.get('visits') or 0) < 25000]
    if not eligible:
        return []
    drift_all, drift_est = platform_drift(games)
    if drift_all < GUARD_DRIFT_ALL or drift_est < GUARD_DRIFT_EST:
        return []  # no-breakout week: only the empty list scores
    rows = []
    for g in eligible:
        f = game_features(g)
        f['id'] = g['id']
        rows.append(f)
    comp = composite_score(rows)
    margins = [ridge_margin(weights, r) for r in rows]
    mz = dict(zip([r['id'] for r in rows], _zscore(margins)))
    pm = [physics_margin(r) for r in rows]
    pz = dict(zip([r['id'] for r in rows], _zscore(pm)))
    fused = []
    for r, m in zip(rows, margins):
        fused.append((mz[r['id']] + W_COMPOSITE * comp[r['id']]
                      + W_PHYSICS * pz[r['id']], r['id'], m))
    fused.sort(key=lambda t: (-t[0], t[1]))
    if drift_all < 1.28:
        cap = 3
    elif drift_all < 1.45:
        cap = 6
    else:
        cap = 10
    return [gid for _, gid, m in fused if m > MARGIN_THRESHOLD][:cap]


# ------------------------------------------------------------------ ridge fit
# Used by train/fit.py only; kept here so training and runtime share the
# exact feature code.

def _solve(A, b):
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        if abs(piv) < 1e-12:
            continue
        for r in range(n):
            if r != c and M[r][c] != 0:
                fct = M[r][c] / piv
                for cc in range(c, n + 1):
                    M[r][cc] -= fct * M[c][cc]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0
            for i in range(n)]


def fit_ridge(rows, lam):
    """Fit ridge on log(30-day gain); rows carry features + 'log_gain'."""
    mu = {k: sum(r[k] for r in rows) / len(rows) for k in FEATURES}
    sd = {k: math.sqrt(sum((r[k] - mu[k]) ** 2 for r in rows) / len(rows)) or 1.0
          for k in FEATURES}
    d = len(FEATURES)
    A = [[0.0] * (d + 1) for _ in range(d + 1)]
    b = [0.0] * (d + 1)
    for r in rows:
        v = [1.0] + [(r[k] - mu[k]) / sd[k] for k in FEATURES]
        y = r['log_gain']
        for i in range(d + 1):
            b[i] += v[i] * y
            for j in range(d + 1):
                A[i][j] += v[i] * v[j]
    for i in range(1, d + 1):
        A[i][i] += lam
    w = _solve(A, b)
    return {'intercept': w[0], 'coef': w[1:], 'mean': mu, 'sd': sd,
            'features': FEATURES}


# ---------------------------------------------------------------------- I/O

def resolve_paths(argv):
    """Work out (input_path, output_path) from the command line / mounts."""
    if len(argv) >= 3:
        return argv[1], argv[2]
    if len(argv) == 2:
        inp = argv[1]
        out = inp.replace('/input/', '/output/')
        if out.endswith('.in'):
            out = out[:-3] + '.out'
        else:
            out += '.out'
        return inp, out
    if os.path.isdir('/input'):
        ins = sorted(f for f in os.listdir('/input') if f.endswith('.in'))
        if ins:
            stem = ins[0][:-3]
            os.makedirs('/output', exist_ok=True)
            return os.path.join('/input', ins[0]), \
                os.path.join('/output', stem + '.out')
    return None, None  # fall back to stdin / stdout


def main(argv):
    in_path, out_path = resolve_paths(argv)
    try:
        if in_path:
            with open(in_path, 'r', encoding='utf-8') as fh:
                snap = json.load(fh)
        else:
            snap = json.load(sys.stdin)
    except Exception:
        snap = {'games': []}
    games = snap.get('games') or []
    try:
        weights = load_weights()
        ranked = rank_games(games, weights)
    except Exception:
        ranked = []
    text = json.dumps({'ranked': ranked}, separators=(',', ':')) + '\n'
    if out_path:
        os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
        with open(out_path, 'w', encoding='utf-8') as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
