"""Batch of reward-side candidate causes, read on sampled probe exports (no launch).

Usage: reward_root_batch.py <probe prefix> [...] [--gamma 0.998] [--lam 0.95]
Needs <prefix>.csv, <prefix>_rewards.csv, <prefix>_shots.csv.
T1 others' events drown the own-aim credit: credit (noise slope, se) of turn / fine lay / trigger on the
   critic-free lambda-return of (a) the full reward, (b) own shells only (hits x mean pay per hit, at landing),
   (c) the rest (received damage, death, kill); share of return variance per part.
T2 immobile targets ignored: nearest enemy speed (m/s, from the decision rows' positions, nearest = closest
   other living tank, checked against `distance`); per speed class x distance band: armed share within 5 deg,
   armed p_fire within 5 deg.
T3 a kept shell dies with its tank: shells held at death, remaining life at armed decisions.
"""
import argparse

import numpy as np
import pandas as pd

DIST = ((0, 60), (60, 100), (100, 150), (150, 250))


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


def load(prefix, gamma, lam):
    d = pd.read_csv(prefix + ".csv", sep=";")
    d = d.merge(pd.read_csv(prefix + "_rewards.csv", sep=";"), on=["episode", "step", "tank"], how="left")
    d = d.sort_values(["episode", "tank", "step"]).reset_index(drop=True)
    shots = pd.read_csv(prefix + "_shots.csv", sep=";")
    nxt = d.groupby(["episode", "tank"]).shift(-1)
    cut = ((d.done > 0) | (d.truncated > 0)).values
    gap = (nxt.step.isna() | (nxt.step != d.step + 1)).values
    end = cut | gap

    # own shells: hits at landing x mean pay per hit (pay fitted on rows with own hits and no death)
    own_hits = shots.assign(h=shots.group_hits / shots.group_size).groupby(["episode", "tank", "land_step"]).h.sum()
    d["own_hits"] = own_hits.reindex(pd.MultiIndex.from_frame(d[["episode", "tank", "step"]])).fillna(0).values
    clean = (d.own_hits > 0) & (d.done == 0)
    pay = (d.reward[clean] / d.own_hits[clean]).median()
    d["r_own"] = d.own_hits * pay
    d["r_rest"] = d.reward.fillna(0) - d.r_own
    for k in ("reward", "r_own", "r_rest"):
        d["L_" + k] = backward_sum(d[k].fillna(0).values, gamma * lam, end)
        d["G_" + k] = backward_sum(d[k].fillna(0).values, gamma, end)

    turn = ((nxt.yaw - d.yaw + 180) % 360) - 180
    z = (np.arctanh(d.act_canon_x.clip(-0.999999, 0.999999)) - d.mu_canon_x) / d.sigma_canon_x
    small = (~end) & (turn.abs() < 40)
    sign = -np.sign(np.corrcoef(d.act_canon_x[small], turn[small])[0, 1])
    d["z"] = z * sign * np.sign(d.yaw)
    d["u"] = d.fire - d.p_fire
    d["ok"] = (~end) & (z.abs() < 4) & (d.step >= 10)
    d["armed"] = (d.can_fire > 0.5) & (d.shells > 0)
    d["end"], d["cut"] = end, cut
    return d, pay, shots


def nearest_speed(d):
    out = np.full(len(d), np.nan)
    err = []
    pos = d.set_index(["episode", "step", "tank"])[["position_x", "position_z"]]
    prev = pos.copy()
    prev.index = pd.MultiIndex.from_arrays([prev.index.get_level_values(0), prev.index.get_level_values(1) + 1,
                                            prev.index.get_level_values(2)])
    for (e, s), g in d.groupby(["episode", "step"]):
        if len(g) < 2:
            continue
        xy = g[["position_x", "position_z"]].values
        dist = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
        np.fill_diagonal(dist, np.inf)
        j = dist.argmin(1)
        tanks = g.tank.values
        for i, row_i in enumerate(g.index):
            err.append(abs(dist[i, j[i]] - g.distance.values[i]))
            key = (e, s, tanks[j[i]])
            if key in prev.index:
                p0 = prev.loc[key].values
                out[row_i] = np.hypot(*(xy[j[i]] - p0)) / 0.1
    return out, np.median(err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    args = ap.parse_args()
    for prefix in args.prefixes:
        d, pay, shots = load(prefix, args.gamma, args.lam)
        print(f"##### {prefix.split('/')[-1]}  rows {len(d)}  pay per own hit {pay:.3f}")

        # T1
        v = {k: d["G_" + k].var() for k in ("reward", "r_own", "r_rest")}
        print(f"T1 return variance (gamma, to life end): full {v['reward']:.3f}  own {v['r_own']:.3f}  "
              f"rest {v['r_rest']:.3f}  rest/full {v['r_rest'] / v['reward']:.2f}")
        cells = []
        for lo, hi in DIST[:3]:
            cells.append((f"turn off-field {lo}-{hi}", "z",
                          d.ok & d.armed & d.distance.between(lo, hi, inclusive="left") & d.yaw.abs().between(30, 150)))
        for lo, hi in DIST[:3]:
            cells.append((f"fine lay <5 {lo}-{hi}", "z",
                          d.ok & d.armed & d.distance.between(lo, hi, inclusive="left") & (d.yaw.abs() < 5)))
        cells.append(("fire, nearest >= 20 off", "u", d.ok & d.armed & (d.yaw.abs() >= 20)))
        cells.append(("fire, nearest < 2 & < 100 m", "u", d.ok & d.armed & (d.yaw.abs() < 2) & (d.distance < 100)))
        print(f"  {'cell':<28} {'n':>7} | {'full':>16} | {'own only':>16} | {'rest only':>16}")
        for name, noise, m in cells:
            m = m.values
            out = []
            for k in ("L_reward", "L_r_own", "L_r_rest"):
                b, se = slope(d[noise].values[m], d[k].values[m])
                out.append(f"{b:+.4f} ({b / se:+5.1f})")
            print(f"  {name:<28} {m.sum():>7} | " + " | ".join(out))

        # T2
        sp, err = nearest_speed(d)
        d["nsp"] = sp
        print(f"T2 nearest check: median |recomputed - distance| {err:.2f} m")
        print(f"  {'band':<10} {'speed':<9} {'n armed':>8} {'<5 share':>9} {'p_fire<5':>9}")
        for lo, hi in DIST:
            for lab, a, b in (("< 0.5", 0, 0.5), ("0.5-3", 0.5, 3), (">= 3", 3, 1e9)):
                m = d.armed & (d.step >= 10) & d.distance.between(lo, hi, inclusive="left") & d.nsp.between(a, b, inclusive="left")
                al = m & (d.yaw.abs() < 5)
                print(f"  {lo:>3}-{hi:<5} {lab:<9} {m.sum():>8} {al.sum() / max(m.sum(), 1):>9.3f} "
                      f"{d.p_fire[al].mean() if al.sum() else float('nan'):>9.3f}")

        # T3
        death = d.cut & (d.done > 0)
        print(f"T3 shells at death: mean {d.shells[death].mean():.2f}, share dying with >= 3 shells "
              f"{(d.shells[death] >= 3).mean():.2f} (n {death.sum()})")
        life_end = d.groupby(["episode", "tank"]).step.transform("max")
        rem = (life_end - d.step) * 0.1
        a = d.armed & (d.step >= 10)
        print(f"   remaining life at armed decisions, median {rem[a].median():.1f} s, p25 {rem[a].quantile(0.25):.1f} s")


if __name__ == "__main__":
    main()
