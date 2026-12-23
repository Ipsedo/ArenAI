"""Readings of the trigger's candidates of the 2026-12-23 idea round, on probe exports with exact shot pairing.

Input: probe prefixes (<prefix>.csv per decision of a living tank, <prefix>_shots.csv per landed shell).
Armed = can_fire; dry = shells 0; angle = best_angle, the gun axis off the launch direction on the best target.
Per prefix, share ± se clustered by tank life:
- the fire tendency (logit of p_fire) against its mean over the armed decisions: share above, by angle;
- the gun command at rest (it moves the axis by less than 2 deg in the decision: |x| < 2/18, |y| < 2/7.2),
  sampled command and most probable command, by angle; the hits fired with the gun moving;
- a dry living tank on a shot that lands (< 2 deg under 150 m, < 5 deg under 100 m), and the seconds of it per
  dry life;
- hit per shell of the shells fired at or above a quantile of the armed p_fire.
Known answer printed per prefix: the centred logit has mean 0 and rebuilds p_fire.
Usage: trigger_candidate_readings.py <prefix> [<prefix> ...]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

BANDS = [("<2", 0, 2), ("2-5", 2, 5), ("5-20", 5, 20), (">=20", 20, 181)]
REST_X, REST_Y = 2.0 / 18.0, 2.0 / 7.2  # 2 deg in one decision at 180 and 72 deg/s
COLS = ["episode", "step", "tank", "best_angle", "best_distance", "can_fire", "shells", "p_fire", "fire",
        "mu_canon_x", "mu_canon_y", "act_canon_x", "act_canon_y"]


def se_share(x, clusters):
    """Share and its standard error clustered by tank life."""
    g = pd.DataFrame({"x": x.astype(float), "c": clusters}).groupby("c")["x"].agg(["sum", "count"])
    n, k = g["count"].sum(), len(g)
    if n == 0 or k < 2:
        return float("nan"), float("nan")
    m = g["sum"].sum() / n
    r = g["sum"] - m * g["count"]
    return m, float(np.sqrt(k / (k - 1) * (r ** 2).sum()) / n)


def fmt(ms):
    return f"{ms[0]:.3f}±{ms[1]:.3f}"


def main():
    for prefix in sys.argv[1:]:
        label, name = Path(prefix).name, prefix
        d = pd.read_csv(prefix + ".csv", sep=";", usecols=COLS)
        s = pd.read_csv(prefix + "_shots.csv", sep=";")
        d["life"] = d["episode"] * 100 + d["tank"]
        armed = d[d["can_fire"] == 1].copy()
        dry = d[d["shells"] == 0]
        p = armed["p_fire"].clip(1e-7, 1 - 1e-7)
        armed["l"] = np.log(p / (1 - p))
        lbar = armed["l"].mean()
        armed["above"] = armed["l"] > lbar
        armed["pz"] = 1 / (1 + np.exp(-(armed["l"] - lbar)))
        armed["rest"] = (armed["act_canon_x"].abs() < REST_X) & (armed["act_canon_y"].abs() < REST_Y)
        armed["rest_mu"] = (np.tanh(armed["mu_canon_x"]).abs() < REST_X) & (
            np.tanh(armed["mu_canon_y"]).abs() < REST_Y)
        print(f"\n=== {label}  armed {len(armed)}  dry living {len(dry)}  lives {d['life'].nunique()}")

        # known answer: the centred tendency has mean zero; p rebuilt from the logit equals p_fire
        print(f"known answer: mean centred logit {(armed['l'] - lbar).mean():+.1e}, "
              f"max |sigmoid(l) - p_fire| {(1 / (1 + np.exp(-armed['l'])) - armed['p_fire']).abs().max():.1e}")

        print(f"armed mean logit {lbar:+.2f}; all armed above mean {fmt(se_share(armed['above'], armed['life']))}")
        for b, lo, hi in BANDS:
            a = armed[(armed["best_angle"] >= lo) & (armed["best_angle"] < hi)]
            print(f"   {b:>5} n={len(a):6d}  p now {a['p_fire'].mean():.3f}  centred p {a['pz'].mean():.3f}  "
                  f"above mean {fmt(se_share(a['above'], a['life']))}"
                  f"   | gun at rest, sampled {fmt(se_share(a['rest'], a['life']))}  most probable "
                  f"{fmt(se_share(a['rest_mu'], a['life']))}")

        # a dry living tank on a shot that lands
        for nm, ang, dist in [("<2deg <150m", 2, 150), ("<5deg <100m", 5, 100)]:
            on_dry = (dry["best_angle"] < ang) & (dry["best_distance"] < dist)
            on_arm = (armed["best_angle"] < ang) & (armed["best_distance"] < dist)
            dry_s = len(dry) / 10 / max(dry["life"].nunique(), 1)
            m, e = se_share(on_dry, dry["life"])
            print(f"dry on a shot {nm}: dry living decisions {fmt((m, e))} (armed {fmt(se_share(on_arm, armed['life']))}); "
                  f"dry life {dry_s:.1f} s -> {m * dry_s:.2f} s on such a shot per dry life")

        # shots joined to their decision
        j = s.merge(d, left_on=["episode", "tank", "fire_step"], right_on=["episode", "tank", "step"], how="left")
        if j["p_fire"].isna().any():
            print(f"   unmatched shots {j['p_fire'].isna().sum()}", file=sys.stderr)
            j = j.dropna(subset=["p_fire"])
        j["hit"] = (j["hit"] > 0).astype(float)
        out = []
        for q in (0, 0.5, 0.75, 0.9, 0.95, 0.99):
            thr = armed["p_fire"].quantile(q) if q else 0.0
            k = j[j["p_fire"] >= thr]
            m, e = se_share(k["hit"], k["life"])
            out.append(f"q{q:<4} p>={thr:.3f} n={len(k):5d} {m:.3f}±{e:.3f}")
        print("hit per shell above a quantile of armed p_fire:\n   " + "\n   ".join(out))
        j["rest"] = (j["act_canon_x"].abs() < REST_X) & (j["act_canon_y"].abs() < REST_Y)
        hits = j[j["hit"] > 0]
        print(f"shots fired at rest {fmt(se_share(j['rest'], j['life']))}; hits fired with the gun moving "
              f"{fmt(se_share(~hits['rest'], hits['life']))} of {len(hits)}; hit per shell at rest "
              f"{fmt(se_share(j[j['rest']]['hit'], j[j['rest']]['life']))}, moving "
              f"{fmt(se_share(j[~j['rest']]['hit'], j[~j['rest']]['life']))}")


main()
