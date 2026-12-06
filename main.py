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
    new games (<= 5 nonzero days: launch ramp, wide variance) and
    established games. mu is an OLS fit; the two regimes differ sharply
    (new games live or die on favorites rate; established games on the
    shape of their growth curve).
  * The new-game log-R fit is ridge-shrunk (lambda 1.0, unstandardised):
    with only 327 new games over 12 weekly drift values, the raw OLS fit
    over-trusts the week drift (coefficient 14.3) and the launch slope;
    shrinkage leaves the honest signals standing and lifts the
    leave-one-snapshot-out score.
  * The established log-R fit drops two near-noise signals, session length
    and log days since release (partial correlations with the outcome near
    0.1 and 0.0 once slope is controlled; dropping them leaves the fit
    quality unchanged and lifts the leave-one-snapshot-out score).
    Session length still enters through the slope-times-session term.
  * A second, discriminative model is fitted on the same features: a
    logistic regression on the breakout indicator itself (eligible game
    reaches 100,000 total visits within 30 days), per regime, ridge 1.0.
    Alone it scores worse than the log-R model (LOSO 8.38 vs 8.77), but
    it wins different cases (p04, p06, p08, p09) and loses different ones
    (p02, p03, p05) — the two models disagree where each is weak.
  * P(breakout) is the 50/50 average of the two models' probabilities.
    The average beats either model alone: full-fit 8.959/12 practice,
    leave-one-snapshot-out 8.886/12, 12/12 pass, worst case 0.55.
  * Week kind is read off the platform: the median log-slope of the
    established games (visits >= 25,000). Viral weeks drift near +0.027,
    normal weeks near 0, quiet weeks near -0.005 to -0.012, no-breakout
    weeks near -0.022 to -0.025. A week drifting below -0.017 is answered
    with an empty list (any pick scores 0 there).
  * How many to list depends on the kind, because the score divides by
    the ranks up to max(picks, breakouts): quiet weeks hold 2-4 breakouts
    so a third pick usually only grows the divisor (list 2), normal weeks
    hold 4-8 (list up to 8, keeping only games with P >= 0.15), viral
    weeks hold 11-18 (list 10). Picks are the games with P above the
    kind's floor, best first. The first pick is nearly free (an empty
    list scores 0 whenever anything broke out), so it needs only
    P >= 0.05; an empty list is written only when even the best game is
    below 0.05.

Local validation on the 12 practice snapshots (leave-one-snapshot-out):
12 of 12 pass the dev bar of 0.4, worst case p06 at 0.55 (LOSO p06 0.55,
p04 0.62); the shipped program scores 9.959/13 on the public examples
(8.959/12 practice plus the example at 1.00), measured with the kit's
own checker.
"""

import json
import math
import os
import statistics
import sys
from glob import glob

# --- fitted models (both fitted in-session on all 12 practice snapshots;
# --- log-R: new regime ridge lambda 1.0, established plain OLS;
# --- logistic: ridge lambda 1.0, both regimes) ---
NEW_FEATS = ['slope_d', 'fav_rate', 'sess', 'log_level', 'drift', 'spike', 'nz']
NEW_BETA = [4.388619298693317, 3.682448698513898, 0.8894054468640001, 0.03680928384191218, -0.20621431987784153, 1.4923765198988665, 0.4522194493254034, -0.15333171131458717]
NEW_SD = 0.927402136508358
NEW_LOGIT_BETA = [-7.993108709735812, 0.48814012813752466, 0.1612937414883316, 0.08140423618228758, 0.7439199167170059, 0.3297023308646788, 0.7432649406948881, -0.3182837874738989]

OLD_FEATS = ['slope_d', 'slope_cap', 'slope_sq', 'slope7_d', 'fav_rate', 'nz', 'rec_prior', 'spike', 'last_vs_level', 'drift', 'slope_x_fav', 'slope_x_sess', 'log_level', 'trend_r2']
OLD_BETA = [3.0995025999728694, -10.117696625287078, 17.303390899519933, -1.221767185684354, -1.2667567293574187, 2.4346719569206203, 0.04935364105709894, -0.0453822893102904, -0.6280847831959571, 0.7699707564202288, 7.0091400694201, 3.3445182760869336, 0.18292082459053147, -0.03518821801139227, 0.13622353391187758]
OLD_SD = 0.6199305736704136
OLD_LOGIT_BETA = [-16.10144750352068, 0.7316312679595415, 0.7131644267595582, 0.21469281225279002, 0.07105285262919013, 0.5816987079099724, 0.5024167570691956, 1.918747222785555, -2.258537551692875, 1.9417964814193154, 0.38590953521089666, 1.1390893839807605, 2.059989048681386, 0.9676819364077487, 0.3860484275038963]

W_LOGR = 0.5  # ensemble weight on the log-R model (0.5 = plain average)

TAU_QUIET = 0.03    # include while P >= this (ranks 2+, quiet weeks)
TAU_NORMAL = 0.15   # include while P >= this (ranks 2+, normal weeks)
TAU_VIRAL = 0.02    # include while P >= this (ranks 2+, viral weeks)
TAU_FIRST = 0.05    # the first pick is nearly free (an empty list scores 0
                    # whenever anything broke out), so it needs only P >= 0.05
DRIFT_CUT = -0.017  # week drift below this -> no-breakout week -> []
DRIFT_VIRAL = 0.015  # week drift above this -> viral week (11-18 breakouts)
DRIFT_QUIET = -0.002  # week drift below this -> quiet week (2-4 breakouts)
MAX_QUIET = 2       # quiet weeks hold 2-4 breakouts; a third pick usually
                    # only grows the score's divisor
MAX_NORMAL = 8      # normal weeks hold 4-8 breakouts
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
    """Feature dict for one game record; mirrors the fitted models exactly."""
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


def _p_logr(game, feats):
    """P(breakout) from the log-R normal model."""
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


def _p_logit(game, feats):
    """P(breakout) from the logistic model on the breakout indicator."""
    level = feats["level"]
    visits = feats["visits"]
    if level < 50 or visits >= ELIGIBLE_UNDER:
        return 0.0
    if feats["nz"] <= 5:
        beta, names = NEW_LOGIT_BETA, NEW_FEATS
    else:
        beta, names = OLD_LOGIT_BETA, OLD_FEATS
    z = beta[0] + sum(b * feats[k] for b, k in zip(beta[1:], names))
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def p_breakout(game, feats):
    """P(game reaches 100,000 total visits within 30 days): the 50/50
    average of the log-R model and the logistic model."""
    return W_LOGR * _p_logr(game, feats) + (1.0 - W_LOGR) * _p_logit(game, feats)


def _week_plan(drift):
    """(tau, max_picks) for a week of the given platform drift.

    Viral weeks hold 11-18 breakouts, so list the full 10 at a low floor;
    quiet weeks hold 2-4, so a third pick usually only grows the score's
    divisor; normal weeks hold 4-8, so list up to 8 but only games the
    model is actually confident about. A week drifting below DRIFT_CUT
    is a no-breakout week: no plan at all.
    """
    if drift < DRIFT_CUT:
        return None
    if drift > DRIFT_VIRAL:
        return TAU_VIRAL, MAX_VIRAL
    if drift < DRIFT_QUIET:
        return TAU_QUIET, MAX_QUIET
    return TAU_NORMAL, MAX_NORMAL


def _take_picks(scored, tau, max_picks):
    """Picks from a best-first (P, id) list: the first pick is nearly free
    (an empty list scores 0 whenever anything broke out), so it needs
    only P >= TAU_FIRST; later picks need P >= tau. The list is capped
    at max_picks, because extra picks only grow the score's divisor.
    """
    if not scored or scored[0][0] < TAU_FIRST:
        return []
    picks = [scored[0][1]]
    picks += [gid for p, gid in scored[1:] if p >= tau]
    return picks[:max_picks]


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = week_drift(games)
    plan = _week_plan(drift)
    if plan is None:
        return []
    tau, max_picks = plan
    scored = []
    for g in games:
        feats = game_features(g, drift)
        p = p_breakout(g, feats)
        if p > 0:
            scored.append((p, str(g.get("id"))))
    # Best first; id breaks ties so the bytes are identical every run.
    scored.sort(key=lambda t: (-t[0], t[1]))
    return _take_picks(scored, tau, max_picks)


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
