# Undervisited Radar — Rank the Next Roblox Breakout

Entry for the make.fun bounty
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`.

`main.py` reads one snapshot of Roblox game records and writes a ranked
shortlist (at most 10) of the eligible games (under 25,000 total visits)
most likely to pass 100,000 visits within the following 30 days.

## How to run

```sh
python3 main.py <input.in> <output.out>
```

With one argument the output path is derived from the input path; with no
arguments it reads the single `*.in` file under `/input` and writes
`/output/<id>.out`; as a last resort it reads stdin and writes stdout.

Python 3 standard library only — no third-party packages, no network,
no randomness, fully deterministic (two runs write identical bytes).
Typical runtime is ~0.07 s per snapshot, far inside the 2 s cap.

## Approach

Three signals are fused into one ranking:

1. **Ridge regression on log 30-day gain.** Fitted offline on the kit's
   12 public practice snapshots (`train/fit.py`, λ = 10, 2,325 eligible
   games). Features are computed from the 14 daily visit counts:
   recent daily level relative to the daily rate a breakout still
   needs, sustained log-growth of daily visits, favourites share,
   average session length, game age, total visits, and a spike ratio.
   The ridge prediction is turned into a *margin*: predicted log gain
   minus log(visits still needed). Only picks whose margin clears a
   threshold are listed.
2. **Composite z-score ranker.** Within the snapshot, z-scores of
   sustained growth, recent level, favourites share, session length,
   momentum and growth consistency, minus penalties for one-day spikes
   and for game age. This is a relative signal: it finds the strongest
   growers *in this week*, whatever the week's overall level.
3. **Physics margin.** If daily visits kept growing at the game's
   sustained rate for 20 effective days, how much would 30 days add,
   versus how much the game still needs? This is the exponential-growth
   extrapolation `last3 * (exp(20·s) − 1) / s`.

The three are fused as `z(ridge margin) + 0.5 · composite
+ 1.0 · z(physics margin)`.

Two details mattered most in validation:

- **Slope shrinkage.** A growth slope measured over 2–3 days (a game
  released yesterday) is mostly day-to-day noise. Slopes are computed
  only over days after release and shrunk by `n / (n + 5)`; without
  this, brand-new games with one lucky jump dominate the list and
  almost never break out.
- **The no-breakout guard.** The week type is not in the snapshot, but
  it shows in platform drift: total daily visits in the last 3 days
  versus the first 3 days, across all games and across established
  games (≥ 25,000 visits). On the practice data, no-breakout weeks sit
  at drift ≤ 1.05 / ≤ 0.88 while every breakout week is ≥ 1.14 /
  ≥ 0.98. When drift is below the guard thresholds the program outputs
  the empty list — the only answer that scores on such a week.
- **Adaptive list length.** The score's denominator grows with the
  number of picks, so listing 10 names on a quiet week (2–3 breakouts)
  caps the score below the passing bar even if every pick is right.
  The cap follows the drift: at most 3 picks on quiet-looking weeks,
  6 on normal weeks, 10 on viral weeks.

## Validation (official scoring formula, `train/validate.py`)

Leave-one-case-out over the 12 practice snapshots (ridge refit on the
other 11 cases each fold, same policy otherwise):

| case | type | score | pass @ 0.4 |
|------|------|-------|------------|
| p01 | quiet | 0.235 | — |
| p02 | quiet | 0.235 | — |
| p03 | quiet | 0.765 | ✓ |
| p04 | normal | 0.454 | ✓ |
| p05 | normal | 0.293 | — |
| p06 | normal | 0.527 | ✓ |
| p07 | viral | 0.646 | ✓ |
| p08 | viral | 0.867 | ✓ |
| p09 | viral | 0.826 | ✓ |
| p10 | none | 1.000 | ✓ |
| p11 | none | 1.000 | ✓ |
| p12 | none | 1.000 | ✓ |

**LOO mean score 0.654, 9/12 pass at the 0.4 bar.** End-to-end runs of
the shipped `main.py` pass 10/13 public examples (including ex1 at
1.000 with exactly `{"ranked": ["g114"]}`) and all three no-breakout
weeks at 1.000. Worst measured runtime: 0.07 s per case.

The three failures are quiet/normal weeks where one breakout each is a
game that is flat at the snapshot and only starts rising inside the
30 days after it — the kit's own rules say nothing in the snapshot
shows that, so those picks are not recoverable by any snapshot-only
program.

## Files

- `main.py` — the entry (stdlib only). Also holds the ridge solver used
  by training, so training and runtime share the exact feature code.
- `weights.json` — fitted ridge coefficients (intercept, per-feature
  weights, means and standard deviations), plus the policy constants.
- `train/fit.py` — fits `weights.json` from the kit's practice data
  (`--kit` points at the unpacked kit; the kit is only needed at
  training time).
- `train/validate.py` — end-to-end runs plus leave-one-case-out scoring.
- `LICENSE` — MIT.
