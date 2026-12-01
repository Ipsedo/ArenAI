"""Does the advantage pay for laying and holding the gun on a close enemy? Credit of the canon noise per state bucket.

Input: probe export prefix (<prefix>.csv, <prefix>_rewards.csv) and the checkpoint folder (return_scaler.pt).
Advantage: GAE(gamma, lambda) per tank from the probe's critic value and the rewards scaled as in training
(r / sqrt(var), emptied-reserve penalty restored on pre-game-rule refills), cut at done / truncated / a missing step, then normalised over the file.
Noise: eps = (atanh(a) - mu) / sigma of canon_x (yaw) and canon_y (pitch), stochastic probes only.
Per bucket of « nearest enemy < max_distance » x |yaw| of that enemy from the gun:
  toward  = mean(A * eps * dir), dir = sign that lowers the error: the per-sample policy gradient on mu, in sigma
            units, projected on the oracle direction; > 0 = credit pays for moving the gun toward the enemy;
  sigma   = mean(A * (eps^2 - 1)): the policy gradient on log sigma; < 0 = credit pays for a quieter gun;
  null    = same with eps permuted inside the bucket (known answer 0).
se = clustered by (episode, tank).
Usage: aim_hold_credit.py <prefix> <save_folder> [max_distance=100]
"""

import sys

import numpy as np
import pandas as pd
import torch

GAMMA, LAMBDA = 0.998, 0.95
EMPTY_RESERVE_PENALTY = 0.25
KEYS = ["episode", "tank"]


def gae(group):
    r, v, end = group.reward.values, group.value.values, group.end.values
    adv = np.zeros(len(r))
    last = 0.0
    for t in range(len(r) - 1, -1, -1):
        nxt = 0.0 if end[t] or t == len(r) - 1 else v[t + 1]
        delta = r[t] + GAMMA * nxt - v[t]
        last = delta + (0.0 if end[t] else GAMMA * LAMBDA * last)
        adv[t] = last
    return pd.Series(adv, index=group.index)


def clustered(values, groups):
    sums = pd.Series(values).groupby(groups).agg(["sum", "size"])
    mean = sums["sum"].sum() / sums["size"].sum()
    resid = sums["sum"] - mean * sums["size"]
    k = len(sums)
    se = np.sqrt(k / max(k - 1, 1) * (resid ** 2).sum()) / sums["size"].sum()
    return mean, se


def load(prefix, save_folder):
    d = pd.read_csv(prefix + ".csv", sep=";")
    r = pd.read_csv(prefix + "_rewards.csv", sep=";")
    scaler = dict(torch.jit.load(save_folder + "/return_scaler.pt", map_location="cpu").named_buffers())
    factor = 1.0 / float(torch.sqrt(scaler["var"] + 1e-8))
    m = r.merge(d, on=["episode", "step", "tank"], how="inner").sort_values(KEYS + ["step"]).reset_index(drop=True)
    # refill (binaries before the game rule): a truncated step the same tank outlives; restore its training penalty
    emptied = (m.truncated > 0) & (m.step < m.groupby(KEYS).step.transform("max"))
    m.loc[emptied, "reward"] -= EMPTY_RESERVE_PENALTY
    m["reward"] *= factor
    gap = m.groupby(KEYS).step.diff(-1).abs() > 1
    m["end"] = (m.done > 0) | (m.truncated > 0) | gap
    m["adv"] = m.groupby(KEYS, group_keys=False).apply(gae)
    m["adv"] = (m.adv - m.adv.mean()) / m.adv.std()
    for axis in ("x", "y"):
        a = m[f"act_canon_{axis}"].clip(-0.999999, 0.999999)
        m[f"eps_{axis}"] = (np.arctanh(a) - m[f"mu_canon_{axis}"]) / m[f"sigma_canon_{axis}"]
    # sign of the action that raises the enemy's yaw / pitch error, read from the data
    signs = {}
    for axis, error in (("x", "yaw"), ("y", "pitch")):
        change = m.groupby(KEYS)[error].diff(-1).mul(-1)
        if error == "yaw":
            change = (change + 180) % 360 - 180
        ok = (m.distance < 200) & change.abs().lt(15) & ~m.end
        signs[axis] = np.sign(np.corrcoef(m.loc[ok, f"act_canon_{axis}"], change[ok])[0, 1])
    m["dir_x"] = -signs["x"] * np.sign(m.yaw)
    m["dir_y"] = -signs["y"] * np.sign(m.pitch)
    return m, signs


def main(prefix, save_folder, max_distance=100.0):
    m, signs = load(prefix, save_folder)
    rng = np.random.default_rng(0)
    pop = m[(m.step >= 10) & (m.distance < max_distance)].copy()
    pop["cluster"] = pop.episode * 1000 + pop.tank
    pop["bucket"] = pd.cut(pop.yaw.abs(), [0, 5, 20, 40, 180], right=False)
    print(f"# {prefix}  rows {len(m)}  close-enemy rows {len(pop)}  action signs {signs}")
    print("known answer (sign): mean(mu_canon_x * dir_x) off-axis 5-40° = "
          f"{(pop.mu_canon_x * pop.dir_x)[(pop.yaw.abs() >= 5) & (pop.yaw.abs() < 40)].mean():+.3f} (> 0 expected)")
    for bucket, g in pop.groupby("bucket", observed=True):
        line = f"|yaw| {str(bucket):12s} n {len(g):6d}"
        for axis in ("x", "y"):
            eps, direction = g[f"eps_{axis}"].values, g[f"dir_{axis}"].values
            toward, se_t = clustered(g.adv.values * eps * direction, g.cluster.values)
            sigma, se_s = clustered(g.adv.values * (eps ** 2 - 1), g.cluster.values)
            null, se_n = clustered(g.adv.values * rng.permutation(eps) * direction, g.cluster.values)
            line += (f" | {axis}: toward {toward:+.4f} ± {se_t:.4f} ({toward / se_t:+.1f})"
                     f" sigma {sigma:+.4f} ± {se_s:.4f} ({sigma / se_s:+.1f}) null {null / se_n:+.1f} se")
        print(line)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *map(float, sys.argv[3:]))
