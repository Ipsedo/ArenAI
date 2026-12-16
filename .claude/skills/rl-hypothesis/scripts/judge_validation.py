"""Validation of the removal test T1: a fine-lay cell that an oracle passes, and a label check on the fire cells (no launch).

Usage: judge_validation.py [--probes outputs/train_570_ppo_liquid/probes] [--only save_36 ...]
Exports, credit and rule of `dense_candidates_replay.py` (side 500 saves 9 / 19 / 36 / 56; `_shots.csv` for landings).
1. Corrected fine lay. Within 5 deg of the nearest, armed, by range: the yaw response b (deg per unit of canon_x action)
   is the slope of y_{t+1} - y_t on the action; y_mean = y_{t+1} - b (a - tanh mu) is where the mean command leaves
   the error; the gesture is the canon_x noise oriented toward 0 from y_mean (sign -b y_mean). Positive control: the
   oracle income -|y_{t+1}| / 180 and the run's reward, one step and on the lambda-return.
2. Label check, rewards whose game verdict on the reserve is known (dry at 30 s in game match):
   run 570    : 3 h + k + b + x (event reward)                                       reference
   561-like   : event + gamma Phi' - Phi, Phi = P (union over visible enemies of the 2.4 m bell of the shell that
                would leave now)                                                     561 better than 557 (0.28 vs 0.57)
   574        : sum over landed shells of bell(m, 2) - 0.1 (1 - bell(m, 15)) + k + b + x, m the shell's passing
                distance (`group_miss`)                                              0.04 at save_20, best
   575-like   : 574 + 0.1 a P, a = 1 while armed (the virtual shell, its well omitted) 0.65 at save_11, worst
   Read on fire 20 deg off, fire at a decor shape, fire at an empty centre, fire aligned < 100 m. Confounds: 574 / 575
   trained under a cubic command, 561 under the refill era; one seed each.
"""

import argparse

import numpy as np
import pandas as pd

from dense_candidates_replay import EXPORTS, cells, credits, frame, load, rates, velocities
from dense_round2_replay import pair_sums
from muzzle_shot_removal import KEY
from replacement_reward_replay import backward_sum
from weighted_potential_replay import Ground

LAY_BANDS = ((0, 60), (60, 100), (100, 150))
FIRE = ("fire 20 off", "fire shape", "fire empty", "fire al <100")


def bell(m, w):
    return np.exp(-m ** 2 / (2 * w ** 2))


def corrected_lay(d, end):
    """{band: (oriented noise, mask)} and the fitted yaw response b per band."""
    y = d.yaw.values
    y1 = d.groupby(KEY).yaw.shift(-1).values
    a = d.act_canon_x.values
    mean = np.tanh(d.mu_canon_x.values)
    z = ((np.arctanh(np.clip(a, -0.999999, 0.999999)) - d.mu_canon_x) / d.sigma_canon_x).clip(-4, 4).values
    ok = ((d.shells > 0) & (d.step >= 10)).values & ~end & ~np.isnan(y1) & (np.abs(y) < 5)
    out, gains = {}, {}
    for lo, hi in LAY_BANDS:
        m = ok & (d.distance.values >= lo) & (d.distance.values < hi)
        b = np.polyfit(a[m], (y1 - y)[m], 1)[0]
        y_mean = y1 - b * (a - mean)
        out[f"lay* {lo}-{hi}"] = (z * -np.sign(b * y_mean), m)
        gains[f"{lo}-{hi}"] = b
    return out, gains


def landed_reward(d, prefix):
    s = pd.read_csv(prefix + "_shots.csv", sep=";")
    s = s[s.group_miss.notna()]
    s["pay"] = bell(s.group_miss, 2.0) - 0.1 * (1 - bell(s.group_miss, 15.0))
    per = s.rename(columns={"land_step": "step"}).groupby(KEY + ["step"]).pay.sum().reset_index()
    return d[KEY + ["step"]].merge(per, on=KEY + ["step"], how="left").pay.fillna(0).values


def fmt(c):
    return "/".join(f"{v:+.1f}" for v in c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", default="outputs/train_570_ppo_liquid/probes")
    ap.add_argument("--heightmap", default="resources/heightmap/heightmap6.png")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    args = ap.parse_args()
    decay = args.gamma * args.lam
    ground = Ground(args.heightmap)
    for name, prefix in EXPORTS:
        if args.only and name not in args.only or "1000" in name:
            continue
        path = f"{args.probes}/{prefix}"
        d = load(path)
        velocities(d)
        _, end, lives, parities = frame(d)
        lay, gains = corrected_lay(d, end)
        print(f"##### {name}  yaw response b (deg per unit action): "
              + "  ".join(f"{k} {v:+.2f}" for k, v in gains.items()))
        err = d.yaw.abs().values / 180.0
        oracle = -np.where(end, err, np.r_[err[1:], 0.0])
        run = d.reward.values.astype(float)
        print(f"  {'cell':<16}{'oracle 1 step':>18}{'oracle lambda':>18}{'run lambda':>18}")
        for cell, (z, m) in lay.items():
            c = [credits(backward_sum(r, dec, end), {cell: (z, m)}, lives, parities)[cell]
                 for r, dec in ((oracle, 0.0), (oracle, decay), (run, decay))]
            print(f"  {cell:<16}" + "".join(f"{fmt(x):>18}" for x in c) + f"   n {int(m.sum())}")
        _, w_yaw, w_elev = rates(d)
        P, _, _ = pair_sums(d, ground, w_yaw, w_elev, 0.0)
        armed = (d.shells > 0).values.astype(float)
        phi_next = np.where(end, 0.0, np.r_[P[1:], 0.0])
        h, k, b, x = (d[c].values.astype(float) for c in ("hit", "kill", "received", "death"))
        landed = landed_reward(d, path)
        base574 = landed + k + b + x
        rewards = {"run 570": run, "561-like": run + args.gamma * phi_next - P, "574": base574,
                   "575-like": base574 + 0.1 * armed * P}
        cs = {f: cells(d, end)[f] for f in FIRE}
        res = {r: credits(backward_sum(v, decay, end), cs, lives, parities) for r, v in rewards.items()}
        print(f"  {'cell':<16}" + "".join(f"{r:>18}" for r in rewards))
        for f in FIRE:
            print(f"  {f:<16}" + "".join(f"{fmt(res[r][f]):>18}" for r in rewards) + f"   n {int(cs[f][1].sum())}")


if __name__ == "__main__":
    main()
