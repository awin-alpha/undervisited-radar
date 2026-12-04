# Undervisited Radar — Rank the Next Roblox Breakout

Entry for the make.fun bounty *Undervisited Radar: Rank the Next Roblox
Breakout*. `main.py` reads one snapshot of Roblox game records from
`/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`:
the games under 25,000 total visits it expects to pass 100,000 visits
within the next 30 days, likeliest first (at most 10, possibly none).
Python 3 standard library only, deterministic, no network, ~0.02 s per
snapshot against a 2 s cap.

## Approach

Each eligible game (visits < 25,000) is scored by a fusion of three
within-snapshot signals:

```
score = z(ridge margin) + 0.5 * composite + 1.0 * z(physics margin)
```

- **Ridge margin.** A ridge regression (train/fit.py, λ = 5) fitted on
  the 12 practice snapshots predicts a game's 30-day gain from 19
  features: recent level vs the required daily rate (`req_gap`),
  sustained log-growth (`slope`, `slope_recent`, both least-squares
  slopes of log1p daily visits shrunk by n/(n+5) and computed only over
  post-release days), favourites share, session length, age, spike
  ratio, momentum, consistency, three projection margins, lifetime pace,
  recent share of lifetime visits, acceleration, and a slope×favourites
  interaction. The margin is the predicted gain minus the visits still
  needed to reach 100,000. The fitted target is sqrt(gain): in
  leave-one-case-out validation a log target compressed exactly the
  differences that matter (a 40k near miss vs a 120k breakout) and
  scored clearly worse (LOO mean 0.56 vs 0.62).
- **Physics margin.** The last-3-days level compounded at the sustained
  growth rate s for 20 days, `last3 * (exp(20 s) - 1) / s`, against the
  visits still needed (log1p difference).
- **Composite.** The mean z-score of slope, level, growth span,
  favourites share, session length, momentum and consistency, minus
  half the spike z-score.

Three calibrated policies sit around the fusion:

- **Platform-drift guard.** If the last-3-days vs first-3-days total
  daily visits over games with a full 14-day window falls below 0.98,
  the week is a no-breakout kind of week and the answer is the empty
  list. (Practice: the three no-breakout weeks sit at 0.877–0.933, the
  nine breakout weeks at 1.027–1.799.)
- **Drift-adaptive cap.** The pick cap follows the *established* games'
  drift (25,000+ visits — the week's-kind signal the rules name, and
  unpolluted by small games exploding): 4 picks below 1.00, 7 below
  1.20, else 10. Only games with a positive fused score are listed.
- **Age filter.** Games released more than 60 days ago are never
  picked: across all 12 practice snapshots, 0 of 868 such eligible
  games broke out, against 68 of 1,457 younger ones (the oldest
  practice breakout was 59 days old).

Snapshots with fewer than 5 eligible games (the brief's own example)
skip the z-scores and are judged on the absolute physics margin alone.

## Validation

Kit checker (`examples/reference/checker/pack/main.ts`), shipped
weights, bar 0.4 (ex1 bar 1.0): **10/13 public examples pass,
76/100 dev points.** Leave-one-case-out (ridge refit on the other 11
snapshots each time, train/validate.py): **mean 0.618, 9/12 pass** —
close to the full-fit numbers, so the fit is not propped up by
memorising the practice weeks.

| case | kind | breakouts | checker | LOO |
|------|------|-----------|---------|-----|
| ex1 | brief's example | 1 | 1.000 | – |
| p01 | quiet | 2 | 0.246 | 0.246 |
| p02 | quiet | 2 | 0.280 | 0.280 |
| p03 | quiet | 3 | 0.637 | 0.637 |
| p04 | normal | 5 | 0.491 | 0.504 |
| p05 | quiet | 4 | 0.412 | 0.412 |
| p06 | normal | 7 | 0.225 | 0.235 |
| p07 | viral | 15 | 0.625 | 0.625 |
| p08 | viral | 14 | 0.860 | 0.852 |
| p09 | viral | 16 | 0.572 | 0.621 |
| p10 | none | 0 | 1.000 | 1.000 |
| p11 | none | 0 | 1.000 | 1.000 |
| p12 | none | 0 | 1.000 | 1.000 |

The three misses are honest ones: each contains breakouts that were
flat at the snapshot and only started rising inside the following 30
days (the rules note such games exist and nothing in the snapshot
shows them), plus spike-shaped false positives that faded.

## Files

- `main.py` — the entry.
- `weights.json` — fitted ridge weights (written by train/fit.py).
- `train/fit.py` — refits the ridge from the kit's practice snapshots:
  `python3 train/fit.py [examples_dir] [lambda]`.
- `train/validate.py` — leave-one-case-out validation:
  `python3 train/validate.py [examples_dir] [lambda]`.

## License

MIT — see LICENSE.
