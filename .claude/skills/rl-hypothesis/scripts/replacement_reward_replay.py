"""Whole replacement rewards replayed on a probe export with reward components (probe after 2026-12-14).

Usage: replacement_reward_replay.py <probe prefix> [...] [--gamma 0.998] [--lam 0.95] [--axis canon_x] [--hold 10]
Needs <prefix>.csv and <prefix>_rewards.csv with hit, kill, received, death, fired, hits. Candidates (each replaces
the reward):
  today      : the run's reward
  kill-death : kill + death                       (eliminate, survive)
  exchange   : hit + received                     (damage dealt minus damage received)
  armed time : 0.1 * 1[shells > 0]                (stay dangerous)
  dealt      : hit                                (damage dealt only)
  economy    : hits - fired / 2                   (reserve-neutral shot: close to the refused fire cost)
Credit (in se: rows assumed independent / robust to correlation inside a tank life) of each gesture's noise on the critic-free lambda-return; `held` = the same with the noise summed over
the next --hold decisions (a gesture that lasts). Rule (stated before reading): a candidate is retained iff turn,
fine lay < 100 m and aligned fire > +2 se and off-axis fire < -2 se.
"""
import argparse

import numpy as np
import pandas as pd

CANDIDATES = {
    "today": lambda d: d.reward,
    "kill-death": lambda d: d.kill + d.death,
    "exchange": lambda d: d.hit + d.received,
    "armed time": lambda d: 0.1 * (d.shells > 0),
    "dealt": lambda d: d.hit,
    "economy": lambda d: d.hits - 0.5 * d.fired,
}


def cluster_t(z, x, cl):
    """slope / se with the se robust to correlation inside a cluster (one tank life)."""
    m = np.isfinite(x) & np.isfinite(z)
    z, x, cl = z[m], x[m], cl[m]
    if len(z) < 50 or z.std() == 0:
        return np.nan
    zc = z - z.mean()
    b = (zc * (x - x.mean())).sum() / (zc ** 2).sum()
    res = x - x.mean() - b * zc
    score = pd.Series(zc * res).groupby(cl).sum().values
    return b / (np.sqrt((score ** 2).sum()) / (zc ** 2).sum())


def backward_sum(x, decay, reset):
    out, run = np.zeros(len(x)), 0.0
    for i in range(len(x) - 1, -1, -1):
        if reset[i]:
            run = 0.0
        run = x[i] + decay * run
        out[i] = run
    return out


def slope_se(z, x):
    m = np.isfinite(x) & np.isfinite(z)
    z, x = z[m], x[m]
    if len(z) < 50 or z.std() == 0:
        return np.nan
    zc = z - z.mean()
    b = (zc * (x - x.mean())).sum() / (zc ** 2).sum()
    res = x - x.mean() - b * zc
    return b / (res.std() / (z.std() * np.sqrt(len(z))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--axis", default="canon_x")
    ap.add_argument("--hold", type=int, default=10)
    ap.add_argument("--episodes", choices=["all", "even", "odd"], default="all",
                    help="episode subset: two parities are independent replications")
    args = ap.parse_args()
    for prefix in args.prefixes:
        d = pd.read_csv(prefix + ".csv", sep=";")
        d = d.merge(pd.read_csv(prefix + "_rewards.csv", sep=";"), on=["episode", "step", "tank"], how="left")
        if args.episodes != "all":
            d = d[d.episode % 2 == (0 if args.episodes == "even" else 1)]
        d = d.sort_values(["episode", "tank", "step"]).reset_index(drop=True).fillna(0)
        nxt = d.groupby(["episode", "tank"]).shift(-1)
        cut = ((d.done > 0) | (d.truncated > 0)).values
        gap = (nxt.step.isna() | (nxt.step != d.step + 1)).values
        end = cut | gap
        life = pd.Series(np.concatenate([[0], np.cumsum(end[:-1].astype(int))]))
        lives = (d.episode.astype(str) + "_" + d.tank.astype(str)).values

        act, mu, sg = d["act_" + args.axis], d["mu_" + args.axis], d["sigma_" + args.axis]
        z = (np.arctanh(act.clip(-0.999999, 0.999999)) - mu) / sg
        fut = d.groupby(["episode", "tank"]).yaw.shift(-5)
        turn5 = ((fut - d.yaw + 180) % 360) - 180
        small = (~end) & fut.notna() & (turn5.abs() < 90)
        sign = -np.sign(np.corrcoef(act[small], turn5[small])[0, 1])
        z = (z * sign * np.sign(d.yaw)).clip(-4, 4)
        zh = z.groupby(life).transform(lambda v: v[::-1].rolling(args.hold, min_periods=args.hold).sum()[::-1]).values
        z = z.values
        u = (d.fire - d.p_fire).values
        ok = ((d.shells > 0) & (d.step >= 10)).values & ~end
        dist, ay = d.distance.values, d.yaw.abs().values
        cells = [
            ("turn off-field < 100 m", z, ok & (dist < 100) & (ay >= 30) & (ay < 150)),
            ("turn held < 100 m", zh, ok & (dist < 100) & (ay >= 30) & (ay < 150)),
            ("fine lay < 5, < 100 m", z, ok & (dist < 100) & (ay < 5)),
            ("fine lay held < 100 m", zh, ok & (dist < 100) & (ay < 5)),
            ("fire aligned < 2, < 100 m", u, ok & (ay < 2) & (dist < 100)),
            ("fire >= 20 off", u, ok & (ay >= 20)),
        ]
        returns = {k: backward_sum(f(d).astype(float).values, args.gamma * args.lam, end) for k, f in CANDIDATES.items()}
        print(f"##### {prefix.split('/')[-1]}  rows {len(d)}  axis {args.axis}  episodes {args.episodes}")
        print(f"  {'cell (se rows / se lives)':<26} " + " ".join(f"{k:>11}" for k in CANDIDATES))
        for name, noise, m in cells:
            print(f"  {name:<26} " + " ".join(
                f"{slope_se(noise[m], returns[k][m]):>+5.1f}/{cluster_t(noise[m], returns[k][m], lives[m]):>+5.1f}"
                for k in CANDIDATES))


if __name__ == "__main__":
    main()
