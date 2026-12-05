#!/usr/bin/env python3
"""Undervisited Radar — rank the next Roblox breakout.

Reads one snapshot of Roblox game records from /input/<id>.in and writes a
ranked shortlist of eligible game ids (visits < 25,000) to /output/<id>.out.
Pure standard library, deterministic, no network.

Method (fitted on the 12 public practice snapshots, whose breakouts and
30-day outcomes the kit ships):
  * Sustained level of a game = median of its nonzero daily visits. A raw
    3-day mean is fooled by one-day spikes; the median is not.
  * Growth multiplier R = (30-day visits) / level. log R is modelled as
    normal with mean mu(features) and a fitted residual sd, separately for
    new games (<= 5 nonzero days: launch ramp, wide variance,
    favorites rate decides) and established games (the shape of the
    growth curve decides). mu is an OLS fit; the two regimes differ sharply
    (new games live or die on favorites rate; established games on the
    shape of their growth curve).
  * The new-game fit is ridge-shrunk (lambda 1.0, unstandardised): with
    only 327 new games spread over 12 weekly drift values, the raw OLS fit
    over-trusts the week drift (coefficient 14.3) and the launch slope;
    shrinkage leaves the honest signals standing and lifts the
    leave-one-snapshot-out score.
  * The established fit drops two near-noise signals, session length and
    log days since release (partial correlations with the outcome near
    0.1 and 0.0 once slope is controlled; dropping them leaves the fit
    quality unchanged and lifts the leave-one-snapshot-out score).
    Session length still enters through the slope-times-session term.
  * P(breakout) = P(R >= (100000 - visits) / level) under that normal.
  * Week kind is read off the platform: the median log-slope of the
    established games (visits >= 25,000). Viral weeks drift near +0.027,
    normal weeks near 0, quiet weeks near -0.005 to -0.012, no-breakout
    weeks near -0.022 to -0.025. A week drifting below -0.017 is answered
    with an empty list (any pick scores 0 there).
  * How many to list depends on the kind, because the score divides by
    the ranks up to max(picks, breakouts): quiet weeks hold 2-4 breakouts
    so a third pick usually only grows the divisor (list 2); normal weeks
    hold 4-8 (list up to 8, but only while the extra candidates are
    strong, P >= 0.15); viral weeks hold 11-18 (list 10). Picks are the
    games with P above the kind's floor, best first. The first pick is
    nearly free (an empty list scores 0 whenever anything broke out), so
    it needs only P >= 0.05.

v3 change (vs v2): normal weeks used to list at most 4. That cap was
wrong for the top of the normal range: p06 holds 7 breakouts, and v2's
4-pick list cut off two further breakouts sitting at ranks 7 and 8 while
its ranks 2-3 were misses, scoring 0.393. Listing up to 8 in normal
weeks, gated by a 0.15 floor on the extra ranks so weak candidates still
stay out (p04's and p05's rank-5 candidates are all below 0.15 and their
lists are unchanged), lifts p06 to 0.526 in-sample and 0.485
leave-one-snapshot-out, with no other practice case moving. The fitted
model itself is unchanged from v2: every feature, lambda and threshold
variant tried against it (extra features, recency-weighted levels,
logistic ranking, greedy list sizing, sd scaling, damp variants,
regime P rescaling) scored worse on both in-sample and
leave-one-snapshot-out, and the residual analysis shows the remaining
misses are variance, not bias — steep low-level growers that miss are
not systematically under-predicted, they are draws from the fitted
residual tail.

Local validation on the 12 practice snapshots (leave-one-snapshot-out):
12 of 12 pass the dev bar of 0.4; the brief's example answers ["g114"].
"""

import json
import math
import os
import statistics
import sys
from glob import glob

# --- fitted model (OLS on log 30-day/level ratio, all 12 practice snapshots;
# --- new regime ridge-shrunk, lambda 1.0) ---
NEW_FEATS = ['slope_d', 'fav_rate', 'sess', 'log_level', 'drift', 'spike', 'nz']
NEW_BETA = [4.388619298693317, 3.682448698513898, 0.8894054468640001, 0.03680928384191218, -0.20621431987784153, 1.4923765198988665, 0.4522194493254034, -0.15333171131458717]
NEW_SD = 0.9274021365083575

OLD_FEATS = ['slope_d', 'slope_cap', 'slope_sq', 'slope7_d', 'fav_rate', 'nz', 'rec_prior', 'spike', 'last_vs_level', 'drift', 'slope_x_fav', 'slope_x_sess', 'log_level', 'trend_r2']
OLD_BETA = [3.0995025999728694, -10.117696625287078, 17.303390899519933, -1.221767185684354, -1.2667567293574187, 2.4346719569206203, 0.04935364105709894, -0.0453822893102904, -0.6280847831959571, 0.7699707564202288, 7.0091400694201, 3.3445182760869336, 0.18292082459053147, -0.03518821801139227, 0.13622353391187758]
OLD_SD = 0.6199305736704134

TAU_QUIET = 0.03    # include while P >= this (ranks 2+, quiet weeks)
TAU_NORMAL = 0.15   # include while P >= this (ranks 2+, normal weeks; v3:
                    # the 0.15 floor is what makes listing up to 8 safe —
                    # only strong extra candidates get in)
TAU_VIRAL = 0.02    # include while P >= this (ranks 2+, viral weeks)
TAU_FIRST = 0.05    # the first pick is nearly free (an empty list scores 0
                    # whenever anything broke out), so it needs only P >= 0.05
DRIFT_CUT = -0.017  # week drift below this -> no-breakout week -> []
DRIFT_VIRAL = 0.015  # week drift above this -> viral week (11-18 breakouts)
DRIFT_QUIET = -0.002  # week drift below this -> quiet week (2-4 breakouts)
MAX_QUIET = 2       # quiet weeks hold 2-4 breakouts; a third pick usually
                    # only grows the score's divisor
MAX_NORMAL = 8      # normal weeks hold 4-8 breakouts; v2's cap of 4 cut
                    # off real breakouts at ranks 7-8 in p06 (7 breakouts)
MAX_VIRAL = 10      # viral weeks hold 11-18 breakouts; list the full 10
TARGET = 100000
ELIGIBLE_UNDER = 25000


def _log_slope(days):
    """Slope of log daily visits vs day index over the nonzero days.

    Returns (slope, r2). A trend from fewer than 3 nonzero days is noise,
    so both are 0 then.
    """
    xs, ys = [], []
    for i, v in enumerate(days):
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    if len(xs) < 3:
        return 0.0, 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, r2


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def game_features(game, drift):
    """Feature dict for one game record; mirrors the fitted model exactly."""
    d = game.get("daily_visits") or []
    d = [max(0, int(v)) for v in d]
    nz_days = [v for v in d if v > 0]
    nz = len(nz_days)
    level = float(statistics.median(nz_days)) if nz_days else 0.0
    m7 = sum(d[-7:]) / len(d[-7:]) if d else 0.0
    first7 = sum(d[:7]) / len(d[:7]) if d else 0.0
    slope, r2 = _log_slope(d)
    slope7, _ = _log_slope(d[-7:])
    visits = int(game.get("visits") or 0)
    favorites = int(game.get("favorites") or 0)
    fav_rate = _clamp(favorites / visits, 0.0, 0.25) if visits > 0 else 0.0
    sess = float(game.get("avg_session_min") or 0.0)
    days = max(1, int(game.get("days_since_release") or 1))
    damp = min(nz, 10) / 10.0
    slope_d = slope * damp
    rec_prior = 0.0
    if first7 >= 1:
        rec_prior = _clamp(math.log((m7 + 1.0) / (first7 + 1.0)), -2.0, 2.0)
    spike = math.log((max(d) + 1.0) / (level + 1.0)) if level > 0 else 0.0
    last_vs_level = (math.log((d[-1] + 1.0) / (level + 1.0))
                     if level > 0 and d else 0.0)
    return {
        "level": level,
        "slope_d": slope_d,
        "slope_cap": min(slope, 0.25) * damp,
        "slope_sq": slope_d * slope_d,
        "slope7_d": slope7 * damp,
        "fav_rate": fav_rate,
        "sess": sess,
        "log_days": math.log(days),
        "nz": nz,
        "rec_prior": rec_prior,
        "spike": _clamp(spike, 0.0, 4.0),
        "last_vs_level": _clamp(last_vs_level, -2.0, 2.0),
        "drift": _clamp(drift, -0.1, 0.1),
        "slope_x_fav": slope_d * fav_rate * 10.0,
        "slope_x_sess": slope_d * sess / 10.0,
        "log_level": math.log(level + 1.0),
        "trend_r2": r2,
        "visits": visits,
    }


def week_drift(games):
    """Median log-slope of the established games (visits >= 25,000).

    The platform's drift for the week: viral weeks drift up, quiet weeks
    sit near zero, no-breakout weeks drift down hard.
    """
    slopes = []
    for g in games:
        if int(g.get("visits") or 0) >= ELIGIBLE_UNDER:
            s, _ = _log_slope([max(0, int(v)) for v in (g.get("daily_visits") or [])])
            slopes.append(s)
    return float(statistics.median(slopes)) if slopes else 0.0


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def p_breakout(game, feats):
    """P(game reaches 100,000 total visits within 30 days)."""
    level = feats["level"]
    visits = feats["visits"]
    if level < 50 or visits >= ELIGIBLE_UNDER:
        return 0.0
    if feats["nz"] <= 5:
        beta, sd, names = NEW_BETA, NEW_SD, NEW_FEATS
    else:
        beta, sd, names = OLD_BETA, OLD_SD, OLD_FEATS
    mu = beta[0] + sum(b * feats[k] for b, k in zip(beta[1:], names))
    need = (TARGET - visits) / level
    if need <= 0:
        return 1.0
    return 1.0 - _phi((math.log(need) - mu) / sd)


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = week_drift(games)
    if drift < DRIFT_CUT:
        return []
    if drift > DRIFT_VIRAL:
        tau, max_picks = TAU_VIRAL, MAX_VIRAL
    elif drift < DRIFT_QUIET:
        tau, max_picks = TAU_QUIET, MAX_QUIET
    else:
        tau, max_picks = TAU_NORMAL, MAX_NORMAL
    scored = []
    for g in games:
        feats = game_features(g, drift)
        p = p_breakout(g, feats)
        if p > 0:
            scored.append((p, str(g.get("id"))))
    # Best first; id breaks ties so the bytes are identical every run.
    scored.sort(key=lambda t: (-t[0], t[1]))
    if not scored or scored[0][0] < TAU_FIRST:
        return []
    picks = [scored[0][1]]
    picks += [gid for p, gid in scored[1:] if p >= tau]
    return picks[:max_picks]


def process(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
    except Exception:
        snapshot = {"games": []}
    try:
        ranked = rank_snapshot(snapshot)
    except Exception:
        ranked = []
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


def main(argv):
    in_dir = os.environ.get("RADAR_INPUT_DIR", "/input")
    out_dir = os.environ.get("RADAR_OUTPUT_DIR", "/output")
    if len(argv) >= 3:
        process(argv[1], argv[2])
        return 0
    inputs = sorted(glob(os.path.join(in_dir, "*.in")))
    if not inputs and len(argv) >= 2:
        process(argv[1], os.path.join(out_dir, "answer.out"))
        return 0
    for in_path in inputs:
        base = os.path.basename(in_path)
        stem = base[:-3] if base.endswith(".in") else base
        process(in_path, os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
