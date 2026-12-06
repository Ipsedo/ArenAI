"""Turret credit of GAE(shot rewards, critic) + c F one-step, F = gamma P' (1 - e) - P, with the probe's critic.

Usage: critic_scale_replay.py <probe prefix> <save folder> [scales] [lambda 0.95]
The run's critic learnt the shaped return: V_shots(s) = value + aim_p / sigma (telescoping of the shaping).
corr(z toward the nearest < 100 m, normalised advantage), by off-field band.
"""

import sys

import numpy as np
import pandas as pd
import torch

GAMMA = 0.998


def main():
    prefix, save = sys.argv[1], sys.argv[2]
    scales = [float(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,3,10,30,100,300").split(",")]
    lam = float(sys.argv[4]) if len(sys.argv) > 4 else 0.95
    sigma = float(dict(torch.jit.load(f"{save}/return_scaler.pt").named_buffers())["var"]) ** 0.5
    cols = ["episode", "step", "tank", "distance", "yaw", "mu_canon_x", "sigma_canon_x", "act_canon_x", "shells",
            "aim_p", "value"]
    d = pd.read_csv(prefix + ".csv", sep=";", usecols=cols).merge(
        pd.read_csv(prefix + "_rewards.csv", sep=";"), on=["episode", "step", "tank"], how="left")
    d = d.sort_values(["episode", "tank", "step"]).reset_index(drop=True)
    nxt = d.groupby(["episode", "tank"]).shift(-1)
    cut = ((d.done > 0) | (d.truncated > 0)).values
    end = cut | (nxt.step.isna() | (nxt.step != d.step + 1)).values
    key = d.episode.values * 1000 + d.tank.values

    v = (d.value + d.aim_p / sigma).values
    v_next = np.where(cut, 0.0, (nxt.value + nxt.aim_p / sigma).fillna(0).values)
    delta = d.reward.fillna(0).values / sigma + GAMMA * v_next - v
    delta[end & ~cut] = np.nan  # segment cut by the probe's record gap: no next value
    shaping = (np.where(cut, 0.0, GAMMA * nxt.aim_p.fillna(0)) - d.aim_p).values / sigma

    adv, run = np.zeros(len(d)), 0.0
    for i in range(len(d) - 1, -1, -1):
        if i == len(d) - 1 or key[i] != key[i + 1] or end[i]:
            run = 0.0
        run = np.nan_to_num(delta[i]) + GAMMA * lam * run
        adv[i] = run

    z = (np.arctanh(d.act_canon_x.clip(-0.999999, 0.999999)) - d.mu_canon_x) / d.sigma_canon_x
    turn = ((nxt.yaw - d.yaw + 180) % 360) - 180
    live = (d.distance > 0) & (nxt.distance > 0) & ~end
    small = live & (turn.abs() < 40)
    sign = -np.sign(np.corrcoef(d.act_canon_x[small], turn[small])[0, 1])
    toward = (z * sign * np.sign(d.yaw)).values
    armed = (live & (d.shells > 0) & (z.abs() < 4)).values

    print(f"sigma {sigma:.3f}, lambda {lam}; sd per step: shot advantage {adv.std():.4f}, F {shaping.std():.5f}")
    print("scale c | 30-90 | 90-180 | 5-30")
    for c in scales:
        a = adv + c * shaping
        cells = []
        for lo, hi in ((30, 90), (90, 181), (5, 30)):
            m = armed & (d.distance.values < 100) & (np.abs(d.yaw.values) >= lo) & (np.abs(d.yaw.values) < hi)
            cells.append(f"{np.corrcoef(toward[m], a[m])[0, 1]:+.3f}")
        print(f"x{c:g} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
