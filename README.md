[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/huydieu9296/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/huydieu9296/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

A program that reads one snapshot of Roblox game records and ranks the new
titles under 25,000 visits most likely to pass 100,000 visits within the
following month. Entry for the make.fun bounty **Undervisited Radar: Rank the
Next Roblox Breakout** ($500, 15 places paid).

## Run

```sh
python3 main.py            # reads /input/*.in, writes /output/*.out
python3 main.py in.json out.json   # single file, for local checks
```

Pure Python 3.13 standard library, deterministic, no network, well inside
the 2-second cap (a few milliseconds per snapshot plus interpreter start).

## How it works

The kit ships 12 practice snapshots with their breakouts and every game's
30-day outcome, so the forecaster is fitted on real labelled data instead
of guessed at:

- **Sustained level** of a game is the median of its nonzero daily visits.
  A 3-day mean is fooled by one-day spikes; the median is not.
- **Growth multiplier** `R = (30-day visits) / level`. `log R` is modelled
  as normal with mean `mu(features)` and a fitted residual sd, separately
  for new games (5 or fewer nonzero days: launch ramp, wide variance,
  favorites rate decides) and established games (the shape of the growth
  curve decides). `mu` is an OLS fit on the practice games.
- **New-game log-R fit is ridge-shrunk** (lambda 1.0, unstandardised): with
  only 327 new games spread over 12 weekly drift values, the raw OLS fit
  over-trusts the week drift (coefficient 14.3) and the launch slope.
  Shrinkage leaves the honest signals standing.
- **Established log-R fit drops two near-noise signals**, session length and
  log days since release (partial correlations with the outcome near 0.1
  and 0.0 once slope is controlled; dropping them leaves the fit quality
  unchanged). Session length still enters through the slope-times-session
  term.
- **A second model is fitted on the same features**: a logistic regression
  on the breakout indicator itself (eligible game reaches 100,000 total
  visits within 30 days), per regime, ridge 1.0. Alone it is worse than
  the log-R model (leave-one-snapshot-out 8.38 vs 8.77), but it wins
  different cases (p04, p06, p08, p09) and loses different ones (p02,
  p03, p05) — the two models disagree where each is weak.
- **P(breakout) is the 50/50 average of the two models' probabilities.**
  The average beats either model alone (see validation below).
- **Week kind** is read off the platform: the median log-slope of the
  established games (visits >= 25,000). Viral weeks drift near +0.027,
  normal weeks near 0, quiet weeks near -0.005 to -0.012, no-breakout
  weeks near -0.022 to -0.025. A week drifting below -0.017 is answered
  with an empty list — any pick scores 0 there.
- **How many to list depends on the kind**, because the score divides by
  the ranks up to max(picks, breakouts): quiet weeks hold 2-4 breakouts,
  so a third pick usually only grows the divisor (list 2); normal weeks
  hold 4-8 (list up to 8, keeping only games with P >= 0.15); viral
  weeks hold 11-18 (list 10). Picks are the games with P above the
  kind's floor, best first. The first pick is nearly free (an empty list
  scores 0 whenever anything broke out), so it needs only P >= 0.05.

## What v4 changed, and why

v3.1 was a single log-R model: full-fit 9.86/13, leave-one-snapshot-out
8.77/12. Three further ideas were tested and rejected in-session — the
logistic model alone (LOSO 8.38), a heteroscedastic sd as a function of
nonzero days (LOSO 8.68, p06 fell to 0.39), and week-kind-specific
established fits (LOSO 6.95, badly overfit on 3 snapshots per kind).
What survived is the ensemble: averaging the log-R probability with the
logistic probability. The two models make different mistakes, so the
average lifts both the full fit (+0.10) and the honest out-of-sample
estimate (+0.11), and lifts the worst practice case, p06, from 0.53 to
0.55 (full fit) and from 0.48 to 0.55 (leave-one-out). Policy thresholds,
week-kind logic, and features are unchanged.

## Validation

The shipped program (both models fitted on all 12 practice snapshots)
scores **9.959/13** on the public examples — **8.959/12** on the practice
snapshots plus a perfect example — measured with the kit's own checker
(`examples/reference/checker/pack/main.ts`). Every case passes the 0.4
bar, worst case p06 at 0.55.

| snapshot | week | score | result |
|----------|------|-------|--------|
| ex1 | example | 1.00 | pass (`["g114"]`) |
| p01 | quiet | 0.61 | pass |
| p02 | quiet | 0.61 | pass |
| p03 | quiet | 0.77 | pass |
| p04 | normal | 0.64 | pass |
| p05 | normal | 0.57 | pass |
| p06 | normal | 0.55 | pass |
| p07 | viral | 0.63 | pass |
| p08 | viral | 0.80 | pass |
| p09 | viral | 0.77 | pass |
| p10 | none | 1.00 | pass (empty) |
| p11 | none | 1.00 | pass (empty) |
| p12 | none | 1.00 | pass (empty) |

Honest generalization estimate: leave-one-snapshot-out (refit both models
on 11, score the held-out one) gives 8.886/12 in total score — 12 of 12
pass, worst case p06 at 0.55. Runtime is well under 0.5 s per snapshot,
and two runs produce byte-identical output.

## Files

- `main.py` — the whole program (entrypoint).
- `LICENSE` — MIT.
