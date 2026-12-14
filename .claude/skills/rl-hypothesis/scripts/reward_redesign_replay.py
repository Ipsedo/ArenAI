"""Credit each gesture would get under candidate reward terms, replayed on sampled probe exports (no launch).

Usage: reward_redesign_replay.py <probe prefix> [...] [--gamma 0.998] [--lam 0.95] [--sigma_m 2]
Needs <prefix>.csv, <prefix>_rewards.csv. Terms, per decision of a living tank:
  real : the run's reward
  armed: 1[shells > 0]                                   (stay dangerous: pays every armed decision)
  lay  : 1[shells > 0] exp(-(d tan|yaw|)^2 / 2 s^2)      (gun laid on the nearest, metric bell, s = sigma_m)
  lay1 : 1[shells > 0] exp(-yaw^2 / 2 (1 deg)^2)         (angular bell, 1 deg)
  mix  : sum of w_k term_k / sd(term_k), --weights real,armed,lay (each term at unit return sd)
Credit = slope of the gesture noise on the critic-free lambda-return (se). Yaw = nearest enemy, pitch not used.
"""
import argparse

import numpy as np
import pandas as pd

DIST = ((0, 60), (60, 100), (100, 150), (150, 250))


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


def slope(z, x):
    m = np.isfinite(x) & np.isfinite(z)
    z, x = z[m], x[m]
    if len(z) < 50:
        return np.nan, np.nan
    zc = z - z.mean()
    b = (zc * (x - x.mean())).sum() / (zc ** 2).sum()
    res = x - x.mean() - b * zc
    return b, res.std() / (z.std() * np.sqrt(len(z)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--axis", default="canon_x", help="noise axis: canon_x, or canon_o (heading jump, run 573)")
    ap.add_argument("--sigma_m", type=float, default=2.0)
    ap.add_argument("--weights", default="1,1,1", help="mix weights real,armed,lay")
    args = ap.parse_args()
    for prefix in args.prefixes:
        d = pd.read_csv(prefix + ".csv", sep=";")
        d = d.merge(pd.read_csv(prefix + "_rewards.csv", sep=";"), on=["episode", "step", "tank"], how="left")
        d = d.sort_values(["episode", "tank", "step"]).reset_index(drop=True)
        nxt = d.groupby(["episode", "tank"]).shift(-1)
        cut = ((d.done > 0) | (d.truncated > 0)).values
        gap = (nxt.step.isna() | (nxt.step != d.step + 1)).values
        end = cut | gap
        armed = (d.shells > 0).astype(float).values
        yaw = np.radians(d.yaw.abs().clip(upper=89).values)
        terms = {
            "real": d.reward.fillna(0).values,
            "armed": armed,
            "lay": armed * np.exp(-(d.distance.values * np.tan(yaw)) ** 2 / (2 * args.sigma_m ** 2)),
            "lay1": armed * np.exp(-np.degrees(yaw) ** 2 / 2.0),
        }
        ret = {k: backward_sum(v, args.gamma * args.lam, end) for k, v in terms.items()}
        w = [float(x) for x in args.weights.split(",")]
        ret["mix"] = sum(wi * ret[k] / ret[k].std() for wi, k in zip(w, ("real", "armed", "lay")))

        turn = ((nxt.yaw - d.yaw + 180) % 360) - 180
        act, mu, sg = d["act_" + args.axis], d["mu_" + args.axis], d["sigma_" + args.axis]
        z = (np.arctanh(act.clip(-0.999999, 0.999999)) - mu) / sg
        # sign of the noise toward the enemy from the yaw change 5 decisions later (a jump runs over several)
        fut = d.groupby(["episode", "tank"]).yaw.shift(-5)
        turn5 = ((fut - d.yaw + 180) % 360) - 180
        small = (~end) & turn5.notna() & (turn5.abs() < 90)
        sign = -np.sign(np.corrcoef(act[small], turn5[small])[0, 1])
        zz = (z * sign * np.sign(d.yaw)).values
        u = (d.fire - d.p_fire).values
        ok = (~end) & (z.abs() < 4).values & (d.step >= 10).values & (armed > 0)
        dist, ay = d.distance.values, d.yaw.abs().values

        cells = []
        for lo, hi in DIST[:3]:
            cells.append((f"turn off-field {lo}-{hi}", zz, ok & (dist >= lo) & (dist < hi) & (ay >= 30) & (ay < 150)))
        for lo, hi in DIST:
            cells.append((f"fine lay <5 {lo}-{hi}", zz, ok & (dist >= lo) & (dist < hi) & (ay < 5)))
        cells.append(("fire, nearest >= 20 off", u, ok & (ay >= 20)))
        cells.append(("fire, 5-20 off", u, ok & (ay >= 5) & (ay < 20)))
        cells.append(("fire, < 2 & < 100 m", u, ok & (ay < 2) & (dist < 100)))
        cells.append(("fire, < 2 & 100-250 m", u, ok & (ay < 2) & (dist >= 100) & (dist < 250)))
        names = ["real", "armed", "lay", "lay1", "mix"]
        print(f"##### {prefix.split('/')[-1]}  rows {len(d)}")
        print(f"  {'cell':<26} {'n':>7} | " + " | ".join(f"{k:>13}" for k in names))
        for name, noise, m in cells:
            out = []
            for k in names:
                b, se = slope(noise[m], ret[k][m])
                out.append(f"{b / se:+6.1f} se" if np.isfinite(b) else "    n<50")
            print(f"  {name:<26} {m.sum():>7} | " + " | ".join(f"{o:>13}" for o in out))


if __name__ == "__main__":
    main()
