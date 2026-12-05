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
- **New-game fit is ridge-shrunk** (lambda 1.0, unstandardised): with only
  327 new games spread over 12 weekly drift values, the raw OLS fit
  over-trusts the week drift (coefficient 14.3) and the launch slope.
  Shrinkage leaves the honest signals standing.
- **Established fit drops two near-noise signals**, session length and
  log days since release (partial correlations with the outcome near 0.1
  and 0.0 once slope is controlled; dropping them leaves the fit quality
  unchanged). Session length still enters through the slope-times-session
  term.
- **P(breakout)** = P(R >= (100000 - visits) / level) under that normal.
- **Week kind** is read off the platform: the median log-slope of the
  established games (visits >= 25,000). Viral weeks drift near +0.027,
  normal weeks near 0, quiet weeks near -0.005 to -0.012, no-breakout
  weeks near -0.022 to -0.025. A week drifting below -0.017 is answered
  with an empty list — any pick scores 0 there.
- **How many to list depends on the kind**, because the score divides by
  the ranks up to max(picks, breakouts): quiet weeks hold 2-4 breakouts,
  so a third pick usually only grows the divisor (list 2); normal weeks
  hold 4-8 (list up to 8, but only while the extra candidates are strong,
  P >= 0.15); viral weeks hold 11-18 (list 10). Picks are the
  games with P above the kind's floor, best first. The first pick is
  nearly free (an empty list scores 0 whenever anything broke out), so
  it needs only P >= 0.05.

## What v3 changed, and why

v2 (dev score 92/100) listed at most 4 games in normal weeks. That cap was
wrong for the top of the normal range. Diagnosing the one failing practice
case, p06 (a normal week with 7 breakouts):

- v2's list was `[g30221, g50733, g18407, g75302]`: 2 hits, 2 misses,
  score 0.393 — 0.007 under the 0.4 bar.
- Two further breakouts sat at ranks 7 and 8 (`g13643` P 0.157,
  `g24556` P 0.152), cut off by the cap, while ranks 2-3 were misses.
  The other misses are mostly variance, not bias: a residual analysis
  of the established fit shows steep low-level growers are *not*
  systematically under-predicted (mean residual -0.10 for slope >= 0.15),
  and the remaining unreached breakouts are flat-at-snapshot late risers
  (e.g. p04 `g11256`, p07 `g75162`) that nothing in the snapshot shows.

So v3 keeps the fitted model exactly as v2 fitted it and changes only the
normal-week list rule: **list up to 8, gated by a 0.15 floor on the extra
ranks**. The floor is what makes the extension safe — p04's and p05's
rank-5 candidates are all below 0.15, so their lists (and scores) are
unchanged, and only p06 extends, where ranks 5-8 carry P 0.15-0.23.

Everything else was tried and rejected on the data: extra features
(acceleration, slope-x-level, log visits, daily-visit CV, last-3-days
level), recency-weighted levels (last-3 mean, fitted end value, last-7
median — all worse, spikes fool them), linear instead of capped slope,
ridge on the established fit, sd rescaling, damping variants, regime P
rescaling, direct logistic ranking on the breakout label, and greedy
expected-score list sizing (worse: P underestimates breakout counts, so
it under-lists). None of them beat v2 on both in-sample and
leave-one-snapshot-out; the policy change is the only one that does.

## Validation

The shipped program (fitted on all 12 practice snapshots) scores **9.86
out of 13** on the public examples (12 practice + the brief's example),
measured with the kit's own checker
(`examples/reference/checker/pack/main.ts`): practice total 8.86/12, up
from v2's 8.73, and the failing practice case p06 moves from 0.39 to
0.53, passing the bar.

| snapshot | week | score | result |
|----------|------|-------|--------|
| ex1 | example | 1.00 | pass (`["g114"]`) |
| p01 | quiet | 0.61 | pass |
| p02 | quiet | 0.61 | pass |
| p03 | quiet | 0.77 | pass |
| p04 | normal | 0.51 | pass |
| p05 | normal | 0.75 | pass |
| p06 | normal | 0.53 | pass |
| p07 | viral | 0.60 | pass |
| p08 | viral | 0.71 | pass |
| p09 | viral | 0.77 | pass |
| p10 | none | 1.00 | pass (empty) |
| p11 | none | 1.00 | pass (empty) |
| p12 | none | 1.00 | pass (empty) |

Honest generalization estimate: leave-one-snapshot-out (refit on 11, score
the held-out one) gives 8.77/12 in total score — 12 of 12 pass (p06, the
weakest, at 0.485). Under the more pessimistic leave-one-out variant
(new-game fit unshrunk, as in v2's reported 8.22), v3 gives 8.33/12
against v2's 8.22, so the improvement holds under both procedures.
Runtime is 0.05–0.20 s per snapshot, and two runs produce byte-identical
output.

## Files

- `main.py` — the whole program (entrypoint).
- `LICENSE` — MIT.
