"""Which armed states push the fire logit down? Policy-gradient contribution A_t (a_t - p_t) per bucket.

Input: probe export prefix (<prefix>.csv decisions with value/p_fire/fire, <prefix>_rewards.csv).
GAE(gamma, lambda) per tank from the probe's critic values and rewards; done/truncated cut the trace.
Output per (angle, distance) bucket of armed decisions (can_fire, shells > 0, step >= 10): n, mean A when firing,
mean A when not firing, sum A (a - p) normalised by the total |sum|; negative = pushes the fire logit down.
Usage: fire_bias_gradient.py <prefix> [gamma] [lambda]
"""

import sys

import numpy as np
import pandas as pd


def gae(group, gamma, lam):
    r, v, end = group.reward.values, group.value.values, group.end.values
    adv = np.zeros(len(r))
    last = 0.0
    for t in range(len(r) - 1, -1, -1):
        nxt = 0.0 if end[t] or t == len(r) - 1 else v[t + 1]
        delta = r[t] + gamma * nxt - v[t]
        last = delta + (0.0 if end[t] else gamma * lam * last)
        adv[t] = last
    return pd.Series(adv, index=group.index)


def main(prefix, gamma=0.998, lam=0.95):
    d = pd.read_csv(prefix + ".csv", sep=";")
    r = pd.read_csv(prefix + "_rewards.csv", sep=";")
    m = r.merge(d, on=["episode", "step", "tank"], how="inner").sort_values(["episode", "tank", "step"])
    m["end"] = (m.done > 0) | (m.truncated > 0)
    m["adv"] = m.groupby(["episode", "tank"], group_keys=False).apply(lambda g: gae(g, gamma, lam))
    a = m[(m.step >= 10) & (m.can_fire > 0) & (m.shells > 0)].copy()
    a["g"] = a.adv * (a.fire - a.p_fire)
    a["ang"] = pd.cut(a.best_angle, [0, 5, 20, 180], right=False)
    a["dist"] = pd.cut(a.best_distance, [0, 40, 100, 200, 400, 5000])
    total = a.g.abs().sum()
    t = a.groupby(["ang", "dist"], observed=True).apply(
        lambda g: pd.Series({"n": len(g), "p_fire": g.p_fire.mean(), "A_fire": g.adv[g.fire > 0].mean(),
                             "A_hold": g.adv[g.fire == 0].mean(), "push": g.g.sum() / total}))
    print(f"{len(a)} armed decisions, net push {a.g.sum() / total:+.3f}, adv sd {a.adv.std():.4f}")
    print(t.round(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1], *map(float, sys.argv[2:]))
