#!/usr/bin/env python3
"""Leave-one-case-out validation over the 12 practice snapshots.

For each snapshot: refit the ridge on the other 11 snapshots' games,
rank the held-out snapshot with those weights, and score the picks with
the competition formula (implemented here; cross-checked against the
kit's node checker). Also reports the shipped weights' in-sample scores
for contrast. Usage: python3 train/validate.py [examples_dir] [lambda]
"""

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import main as entry  # noqa: E402
import fit as fitmod  # noqa: E402

DEFAULT_EXAMPLES = fitmod.DEFAULT_EXAMPLES
CASES = fitmod.CASES


def score_picks(picks, breakouts):
    """The competition score: discounted credit for correct picks over
    the normalizer for max(len(picks), min(len(breakouts), 10)) ranks."""
    t = set(breakouts)
    if not t:
        return 1.0 if not picks else 0.0
    num = sum(1.0 / math.log2(i + 2) for i, g in enumerate(picks) if g in t)
    ranks = max(len(picks), min(len(t), 10))
    den = sum(1.0 / math.log2(i + 2) for i in range(ranks))
    return num / den


def load_case(examples_dir, cid):
    with open(os.path.join(examples_dir, "input", cid + ".in"),
              encoding="utf-8") as fh:
        snap = json.load(fh)
    with open(os.path.join(examples_dir, "reference", cid + ".out"),
              encoding="utf-8") as fh:
        ref = json.load(fh)
    return snap, ref


def main(argv):
    examples_dir = argv[1] if len(argv) > 1 else DEFAULT_EXAMPLES
    lam = float(argv[2]) if len(argv) > 2 else 5.0
    loo_scores, full_scores = {}, {}
    shipped = entry.load_weights()
    for cid in CASES:
        train_cases = [c for c in CASES if c != cid]
        rows, gains = fitmod.load_dataset(examples_dir, train_cases)
        targets = [fitmod.target_of(g) for g in gains]
        fold_weights = fitmod.fit_ridge(rows, targets, lam)
        snap, ref = load_case(examples_dir, cid)
        loo_scores[cid] = score_picks(entry.rank(snap, fold_weights),
                                      ref["breakouts"])
        full_scores[cid] = score_picks(entry.rank(snap, shipped),
                                       ref["breakouts"])
    bar = 0.4
    for cid in CASES:
        print(f"{cid}: LOO {loo_scores[cid]:.4f} "
              f"{'PASS' if loo_scores[cid] >= bar else 'fail'}   "
              f"full-fit {full_scores[cid]:.4f}")
    for name, table in (("LOO", loo_scores), ("full-fit", full_scores)):
        vals = list(table.values())
        print(f"{name}: mean {sum(vals) / len(vals):.4f}, "
              f"pass {sum(1 for v in vals if v >= bar)}/12 at {bar}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
