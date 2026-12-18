"""Which armed states push the fire logit down? Policy-gradient contribution A_t (a_t - p_t) per bucket.

Input: probe export prefix (<prefix>.csv decisions with value/p_fire/fire, <prefix>_rewards.csv).
GAE(gamma, lambda) per tank from the probe's critic values and rewards; done/truncated cut the trace.
Output per (angle, distance) bucket of armed decisions (can_fire, shells > 0, first <= step < last): n, mean A when
firing, mean A when not firing, their difference in se clustered by tank life, sum A (a - p) normalised by the total
|sum|; negative = pushes the fire logit down. Default window: step >= 10 (past the spawn reflex); --steps 0 100 reads
the opening 10 s.
Usage: fire_bias_gradient.py <prefix> [--gamma 0.998] [--lam 0.95] [--steps FIRST LAST]
"""

import argparse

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


def cluster_se(g):
    """se of the mean of g.adv, with the decisions of one tank life as one cluster."""
    c = g.groupby(["episode", "tank"]).adv.agg(["sum", "size"])
    if len(c) < 2:
        return np.nan
    res = c["sum"] - c["size"] * c["sum"].sum() / c["size"].sum()
    return np.sqrt((res**2).sum() * len(c) / (len(c) - 1)) / c["size"].sum()


def bucket(g, total):
    fire, hold = g[g.fire > 0], g[g.fire == 0]
    diff = fire.adv.mean() - hold.adv.mean()
    return pd.Series({"n": len(g), "n_fire": len(fire), "p_fire": g.p_fire.mean(), "A_fire": fire.adv.mean(),
                      "A_hold": hold.adv.mean(), "diff_se": diff / np.hypot(cluster_se(fire), cluster_se(hold)),
                      "push": g.g.sum() / total})


def main(prefix, gamma, lam, first, last):
    d = pd.read_csv(prefix + ".csv", sep=";")
    r = pd.read_csv(prefix + "_rewards.csv", sep=";")
    m = r.merge(d, on=["episode", "step", "tank"], how="inner").sort_values(["episode", "tank", "step"])
    m["end"] = (m.done > 0) | (m.truncated > 0)
    m["adv"] = m.groupby(["episode", "tank"], group_keys=False).apply(lambda g: gae(g, gamma, lam))
    a = m[(m.step >= first) & (m.step < last) & (m.can_fire > 0) & (m.shells > 0)].copy()
    a["g"] = a.adv * (a.fire - a.p_fire)
    a["ang"] = pd.cut(a.best_angle, [0, 5, 20, 180], right=False)
    a["dist"] = pd.cut(a.best_distance, [0, 40, 100, 200, 400, 5000])
    total = a.g.abs().sum()
    t = a.groupby(["ang", "dist"], observed=True).apply(lambda g: bucket(g, total))
    print(f"{len(a)} armed decisions, net push {a.g.sum() / total:+.3f}, adv sd {a.adv.std():.4f}")
    print(t.round(4).to_string())
    print(bucket(a, total).round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix")
    parser.add_argument("--gamma", type=float, default=0.998)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--steps", type=int, nargs=2, default=[10, 10**9], metavar=("FIRST", "LAST"))
    args = parser.parse_args()
    main(args.prefix, args.gamma, args.lam, *args.steps)
