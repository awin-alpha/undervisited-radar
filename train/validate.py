#!/usr/bin/env python3
"""Validate the shipped entry against the kit's public examples.

Two checks, both using the official scoring formula from RULES.txt
(score = sum of 1/log2(rank+1) over correct picks, divided by the same
sum over max(#picks, #breakouts) ranks, capped at 10; an empty list
scores 1 on a no-breakout week and 0 otherwise):

  1. End-to-end: run `python3 main.py <input> <output>` on every public
     example (ex1 + p01..p12), time each run, score the output. Note the
     weights were fitted on p01..p12, so these scores are in-sample;
     the honest generalisation estimate is check 2.
  2. Leave-one-case-out: for each practice case, refit the ridge on the
     other 11 cases (same lambda), rank with the shipped ranking code,
     and score. This is the number to quote for expected hidden-test
     performance.

Usage: python3 train/validate.py --kit /path/to/kit [--lam 10]
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import main as entry

W = [1 / math.log2(i + 1) for i in range(1, 11)]


def score(picks, breakouts):
    T = set(breakouts)
    if not T:
        return 1.0 if not picks else 0.0
    if not picks:
        return 0.0
    n = min(max(len(picks), len(T)), 10)
    num = sum(W[i] for i, p in enumerate(picks) if p in T)
    return num / sum(W[:n])


def load_case(kit, pid):
    with open(os.path.join(kit, 'examples', 'input', pid + '.in'),
              encoding='utf-8') as fh:
        snap = json.load(fh)
    with open(os.path.join(kit, 'examples', 'reference', pid + '.out'),
              encoding='utf-8') as fh:
        ref = json.load(fh)
    return snap, ref


def main_validate():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kit', default=os.path.expanduser(
        '~/workspace/makefun/kit-radar/u-janzen-madsen-2-undervisited-radar'
        '-rank-the-next-3384a9d4-kit'))
    ap.add_argument('--lam', type=float, default=10.0)
    args = ap.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs('/tmp/radar-val', exist_ok=True)

    print('=== 1. end-to-end runs of shipped main.py ===')
    e2e = {}
    worst_t = 0.0
    for pid in ['ex1'] + ['p%02d' % i for i in range(1, 13)]:
        inp = os.path.join(args.kit, 'examples', 'input', pid + '.in')
        out = '/tmp/radar-val/%s.out' % pid
        t0 = time.time()
        r = subprocess.run([sys.executable, os.path.join(root, 'main.py'),
                            inp, out], capture_output=True, text=True)
        dt = time.time() - t0
        worst_t = max(worst_t, dt)
        if r.returncode != 0:
            print('%s CRASH: %s' % (pid, r.stderr.strip()[:200]))
            e2e[pid] = 0.0
            continue
        with open(out, encoding='utf-8') as fh:
            picks = json.load(fh)['ranked']
        snap, ref = load_case(args.kit, pid)
        br = ref.get('breakouts', ['g114'] if pid == 'ex1' else [])
        sc = score(picks, br)
        e2e[pid] = sc
        print('%s score=%.3f picks=%d time=%.2fs %s' % (
            pid, sc, len(picks), dt,
            'PASS' if sc >= (1.0 if pid == 'ex1' else 0.4) else 'fail'))
    print('end-to-end: %d/13 pass, worst runtime %.2fs' % (
        sum(1 for p, s in e2e.items()
            if s >= (1.0 if p == 'ex1' else 0.4)), worst_t))
    print('no-breakout weeks p10-p12 all score 1.0: %s' % all(
        e2e['p%02d' % i] == 1.0 for i in (10, 11, 12)))

    print()
    print('=== 2. leave-one-case-out (ridge refit per fold) ===')
    cases = ['p%02d' % i for i in range(1, 13)]
    data = {}
    for pid in cases:
        snap, ref = load_case(args.kit, pid)
        rows = []
        for g in snap['games']:
            if (g.get('visits') or 0) >= 25000:
                continue
            f = entry.game_features(g)
            f['log_gain'] = math.log(
                max(ref['outcomes'][g['id']] - g['visits'], 0) + 1)
            rows.append(f)
        data[pid] = (snap, ref, rows)
    loo = {}
    for pid in cases:
        train_rows = [r for q in cases if q != pid for r in data[q][2]]
        w = entry.fit_ridge(train_rows, args.lam)
        snap, ref, _ = data[pid]
        picks = entry.rank_games(snap['games'], w)
        sc = score(picks, ref['breakouts'])
        loo[pid] = sc
        print('%s score=%.3f picks=%d %s' % (
            pid, sc, len(picks), 'PASS' if sc >= 0.4 else 'fail'))
    mean = sum(loo.values()) / len(loo)
    print('LOO mean score: %.3f, pass@0.4: %d/12' % (
        mean, sum(1 for v in loo.values() if v >= 0.4)))
    return 0


if __name__ == '__main__':
    sys.exit(main_validate())
