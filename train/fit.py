#!/usr/bin/env python3
"""Fit the ridge model for the Undervisited Radar entry.

Reads the kit's 12 public practice snapshots (examples/input/p*.in) and
their outcomes (examples/reference/p*.out: `breakouts` and `outcomes`,
the final total visits per game), fits a ridge regression on
log(30-day gain) over the features in main.py, and writes weights.json
next to main.py.

Usage:
    python3 train/fit.py --kit /path/to/kit [--lam 10]

The kit is only needed at training time; main.py at grading time reads
only weights.json. This script is not run by the grader.
"""

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import main as entry


def load_cases(kit):
    rows = []
    for i in range(1, 13):
        pid = 'p%02d' % i
        with open(os.path.join(kit, 'examples', 'input', pid + '.in'),
                  encoding='utf-8') as fh:
            snap = json.load(fh)
        with open(os.path.join(kit, 'examples', 'reference', pid + '.out'),
                  encoding='utf-8') as fh:
            ref = json.load(fh)
        outcomes = ref['outcomes']
        for g in snap['games']:
            if (g.get('visits') or 0) >= 25000:
                continue
            f = entry.game_features(g)
            f['log_gain'] = math.log(max(outcomes[g['id']] - g['visits'], 0) + 1)
            rows.append(f)
    return rows


def main_fit():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kit', default=os.path.expanduser(
        '~/workspace/makefun/kit-radar/u-janzen-madsen-2-undervisited-radar'
        '-rank-the-next-3384a9d4-kit'))
    ap.add_argument('--lam', type=float, default=10.0)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    rows = load_cases(args.kit)
    weights = entry.fit_ridge(rows, args.lam)
    weights['lam'] = args.lam
    weights['n_train'] = len(rows)
    weights['physics_horizon'] = entry.PHYSICS_HORIZON
    weights['w_composite'] = entry.W_COMPOSITE
    weights['w_physics'] = entry.W_PHYSICS
    weights['margin_threshold'] = entry.MARGIN_THRESHOLD
    weights['guard_drift_all'] = entry.GUARD_DRIFT_ALL
    weights['guard_drift_est'] = entry.GUARD_DRIFT_EST
    out = args.out or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'weights.json')
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump(weights, fh, indent=1, sort_keys=True)
        fh.write('\n')
    print('fitted ridge on %d eligible games from 12 practice snapshots' % len(rows))
    print('wrote %s' % out)
    print('intercept %.4f' % weights['intercept'])
    for k, w in zip(entry.FEATURES, weights['coef']):
        print('  %-12s %+.4f' % (k, w))
    return 0


if __name__ == '__main__':
    sys.exit(main_fit())
