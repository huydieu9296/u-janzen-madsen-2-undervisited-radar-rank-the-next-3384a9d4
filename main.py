#!/usr/bin/env python3
"""Undervisited Radar — rank the next Roblox breakout.

Reads one snapshot of Roblox game records from /input/<id>.in and writes a
ranked shortlist of at most 10 eligible game ids (visits < 25,000) to
/output/<id>.out. Pure standard library, deterministic, no network.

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
  * P(breakout) = P(R >= (100000 - visits) / level) under that normal.
  * Week kind is read off the platform: the median log-slope of the
    established games (visits >= 25,000). In no-breakout weeks it sits
    near -0.023 while quiet weeks sit near -0.005, so a week drifting
    below -0.017 is answered with an empty list (any pick scores 0 there).
  * Picks are the games with P >= 0.12, best first, at most 10. The first
    pick is nearly free (an empty list scores 0 whenever anything broke
    out), so it needs only P >= 0.05; an empty list is written only when
    even the best game is below 0.05.

Local validation on the 12 practice snapshots (leave-one-snapshot-out):
11 of 12 pass the dev bar of 0.4 (the 12th scores 0.24); all three
no-breakout weeks are answered empty. The brief's example answers ["g114"].
"""

import json
import math
import os
import statistics
import sys
from glob import glob

# --- fitted model (OLS on log 30-day/level ratio, all 12 practice snapshots) ---
NEW_FEATS = ["slope_d", "fav_rate", "sess", "log_level", "drift", "spike", "nz"]
NEW_BETA = [4.164158086699848, 10.128842286638333, 4.743367439619006,
            0.028338659126225872, -0.18535160578405588, 14.312524814353925,
            0.8149851422505539, -0.14877045743968684]
NEW_SD = 0.8348416265798225

OLD_FEATS = ["slope_d", "slope_cap", "slope_sq", "slope7_d", "fav_rate", "sess",
             "log_days", "nz", "rec_prior", "spike", "last_vs_level", "drift",
             "slope_x_fav", "slope_x_sess", "log_level", "trend_r2"]
OLD_BETA = [3.30669641377821, -13.187104274769762, 21.49038803195079,
            2.2885376292515978, -1.4309403308755306, 1.5317579641472885,
            0.005696875464501258, -0.08376401210005689, 0.06859079750374628,
            -0.06172490788236025, -0.7035622740412527, 0.6581318786495648,
            6.249359393979708, 3.259030567957651, 0.11293021185387744,
            -0.060686826153778545, 0.042950914130283735]
OLD_SD = 0.603215532244656

TAU = 0.12          # include a game while P(breakout) >= TAU (ranks 2-10)
TAU_FIRST = 0.05    # the first pick is nearly free (an empty list scores 0
                    # whenever anything broke out), so it needs only P >= 0.05
TAU_EMPTY = 0.05    # write [] only when even the best game is below this;
                    # no-breakout weeks are caught by the drift rule instead
DRIFT_CUT = -0.017  # week drift below this -> no-breakout week -> []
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
    scored = []
    for g in games:
        feats = game_features(g, drift)
        p = p_breakout(g, feats)
        if p > 0:
            scored.append((p, str(g.get("id"))))
    # Best first; id breaks ties so the bytes are identical every run.
    scored.sort(key=lambda t: (-t[0], t[1]))
    if not scored or scored[0][0] < TAU_EMPTY:
        return []
    picks = [scored[0][1]] if scored[0][0] >= TAU_FIRST else []
    picks += [gid for p, gid in scored[1:] if p >= TAU]
    return picks[:10]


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
