"""Credit of a turret gesture under an alternative aim potential and a shorter credit horizon.

Usage: potential_horizon_replay.py <probe prefix> <save folder>
Needs <prefix>.csv (aim_p, value) and <prefix>_rewards.csv; <save folder>/return_scaler.pt.
Potentials: `aim_p` (code: maximum over the enemies in sight) and `p_near` (nearest living enemy only,
recomputed from its yaw / pitch in the gun frame with the ballistic drop, line of sight not checked).
Turret: corr(z toward the nearest enemy, sum_l (gamma lambda)^l (gamma P' - P)), critic-free.
Trigger: corr(fire - p_fire, GAE(lambda) with the probe's critic), aligned < 5 deg and < 100 m.
"""

import sys

import numpy as np
import pandas as pd
import torch

GAMMA = 0.998
LAMBDAS = (0.0, 0.5, 0.8, 0.95)
KNEE = np.radians(15.0)


def profile(error_deg):
    return 1 - np.log1p(np.radians(error_deg) / KNEE) / np.log1p(np.pi / KNEE)


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 30 else float("nan")


def main():
    prefix, save = sys.argv[1], sys.argv[2]
    var = float(dict(torch.jit.load(f"{save}/return_scaler.pt").named_buffers())["var"])
    d = pd.read_csv(prefix + ".csv", sep=";").merge(
        pd.read_csv(prefix + "_rewards.csv", sep=";"), on=["episode", "step", "tank"], how="left"
    )
    d = d.sort_values(["episode", "tank", "step"]).reset_index(drop=True)
    drop = np.degrees(np.arctan(9.8 * d.distance.clip(lower=0) / (2 * 250.0**2)))
    d["p_near"] = np.where(
        d.distance > 0, 0.15 * (profile(d.yaw.abs()) + profile((d.pitch + drop).abs())), 0.0
    )
    nxt = d.groupby(["episode", "tank"]).shift(-1)
    end = ((d.done > 0) | (d.truncated > 0) | nxt.step.isna() | (nxt.step != d.step + 1)).values
    key = d.episode.values * 1000 + d.tank.values

    def lam_sum(x, lam):
        out, run = np.zeros(len(x)), 0.0
        for i in range(len(x) - 1, -1, -1):
            if i == len(x) - 1 or key[i] != key[i + 1] or end[i]:
                run = 0.0
            run = x[i] + GAMMA * lam * run
            out[i] = run
        return out

    def shaping(column):
        return (np.where(end, 0.0, GAMMA * nxt[column].fillna(0)) - d[column]).values

    z = (np.arctanh(d.act_canon_x.clip(-0.999999, 0.999999)) - d.mu_canon_x) / d.sigma_canon_x
    turn = ((nxt.yaw - d.yaw + 180) % 360) - 180
    live = (d.distance > 0) & (nxt.distance > 0) & ~end
    small = live & (turn.abs() < 40)
    toward = z * (-np.sign(corr(d.act_canon_x[small], turn[small])) * np.sign(d.yaw))
    armed = live & (d.shells > 0) & (z.abs() < 4)

    print("turret, nearest < 100 m: offset n | " + " | ".join(
        f"{name} lam {lam}" for name in ("nearest", "code") for lam in LAMBDAS))
    for a, b in ((5, 30), (30, 90), (90, 181)):
        m = (armed & (d.distance < 100) & (d.yaw.abs() >= a) & (d.yaw.abs() < b)).values
        cells = [corr(toward[m], lam_sum(shaping(c), lam)[m])
                 for c in ("p_near", "aim_p") for lam in LAMBDAS]
        print(f"{a}-{b} {m.sum()} | " + " | ".join(f"{c:+.3f}" for c in cells))

    reward = d.reward.fillna(0).values / np.sqrt(var)
    delta = reward + GAMMA * np.where(end, 0.0, nxt.value.fillna(0).values) - d.value.values
    eps = (d.fire - d.p_fire).values
    fire_ok = ((d.can_fire > 0) & (d.shells > 0) & (d.step >= 10) & (d.distance > 0)).values
    aligned = fire_ok & (d.best_angle.values < 5) & (d.best_distance.values < 100)
    print(f"trigger, aligned n {aligned.sum()}: " + " | ".join(
        f"lam {lam} {corr(eps[aligned], lam_sum(delta, lam)[aligned]):+.3f}" for lam in LAMBDAS))


if __name__ == "__main__":
    main()
