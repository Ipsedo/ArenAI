"""Limit test of the « sparse event reward » lead: does a perfect per-decision reward pay every wanted gesture?

Usage: limit_dense_credit.py <probe prefix> [<probe prefix> ...] [--gamma 0.998] [--lam 0.95]
Needs <prefix>.csv (sampled decisions) and <prefix>_shots.csv; <prefix>_rewards.csv for the real-reward rows.
Limit reward, in hits. Shot quality h(d, |yaw|) = hit / shell of the export's own shots on the nearest enemy,
table by distance band x |yaw| bucket; laid value H(d) = h(d, 0-1 deg). Worth of the state
  Phi_t = shells_t * H(d_t) * gamma^(max(|yaw_t| - 1, 0) / w),  w = turret rate (deg per decision, p95 of |dyaw|)
Dense reward r_t = gamma Phi_{t+1} (1 - e_t) - Phi_t + fire_t * [h_t (1 + 2 H) - H] (a fired shell: h hits, 2h
shells refunded, one shell spent).
Credit of a gesture = slope of its noise on the reward (per sigma, se), z = yaw noise toward the nearest (as
turn_credit_decomposition.py), u = fire sample - p_fire. Cells: off-field turn 30-150 deg, fine lay 0-5 deg,
by distance; trigger by shot quality h vs break-even h* = H / (1 + 2H).
Columns: dense one-step, dense lambda-return, real-reward lambda-return to the life end (critic-free).
"""
import argparse

import numpy as np
import pandas as pd

DIST = ((0, 60), (60, 100), (100, 150), (150, 250))
YAW = (0, 1, 2, 3, 5, 10, 30, 181)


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
        return np.nan, np.nan, len(z)
    zc = z - z.mean()
    b = (zc * (x - x.mean())).sum() / (zc ** 2).sum()
    res = x - x.mean() - b * zc
    return b, res.std() / (z.std() * np.sqrt(len(z))), len(z)


def band(d):
    for i, (lo, hi) in enumerate(DIST):
        if lo <= d < hi:
            return i
    return -1


def hit_table(shots):
    s = shots.copy()
    s["b"] = s.fire_distance.map(band)
    s["y"] = np.digitize(s.fire_yaw.abs(), YAW) - 1
    s["h"] = s.group_hits / s.group_size
    t = s[s.b >= 0].groupby(["b", "y"]).h.agg(["mean", "size"])
    table = np.zeros((len(DIST), len(YAW) - 1))
    for (b, y), row in t.iterrows():
        table[b, y] = row["mean"] if row["size"] >= 20 else np.nan
    for b in range(len(DIST)):
        last = 0.0
        for y in range(len(YAW) - 1):
            if np.isnan(table[b, y]):
                table[b, y] = last
            last = table[b, y]
    return table


def load(prefix, gamma, lam):
    cols = ["episode", "step", "tank", "distance", "yaw", "mu_canon_x", "sigma_canon_x", "act_canon_x", "shells",
            "can_fire", "p_fire", "fire"]
    d = pd.read_csv(prefix + ".csv", sep=";", usecols=cols)
    try:
        d = d.merge(pd.read_csv(prefix + "_rewards.csv", sep=";"), on=["episode", "step", "tank"], how="left")
    except FileNotFoundError:
        d["reward"], d["done"], d["truncated"] = np.nan, 0, 0
    d = d.sort_values(["episode", "tank", "step"]).reset_index(drop=True)
    shots = pd.read_csv(prefix + "_shots.csv", sep=";")
    table = hit_table(shots)

    nxt = d.groupby(["episode", "tank"]).shift(-1)
    cut = ((d.done > 0) | (d.truncated > 0)).values
    gap = (nxt.step.isna() | (nxt.step != d.step + 1)).values
    end = cut | gap
    turn = ((nxt.yaw - d.yaw + 180) % 360) - 180
    w = np.nanpercentile(turn.abs()[~end], 95)

    b = d.distance.map(band).values
    y = np.digitize(d.yaw.abs(), YAW) - 1
    ok_b = b >= 0
    H = np.where(ok_b, table[np.clip(b, 0, None), 0], 0.0)
    h = np.where(ok_b, table[np.clip(b, 0, None), np.clip(y, 0, len(YAW) - 2)], 0.0)
    phi = np.clip(d.shells.values, 0, None) * H * gamma ** (np.clip(d.yaw.abs().values - 1, 0, None) / w)
    phi_next = np.where(cut, 0.0, pd.Series(phi).groupby([d.episode, d.tank]).shift(-1).fillna(0).values)
    fired = (d.fire > 0.5).values & (d.can_fire > 0.5).values & (d.shells > 0).values
    r = gamma * phi_next - phi + fired * (h * (1 + 2 * H) - H)
    r[gap & ~cut] = gamma * 0 - phi[gap & ~cut] + (fired * (h * (1 + 2 * H) - H))[gap & ~cut]
    d["dense1"] = r
    d["denseL"] = backward_sum(r, gamma * lam, end)
    d["realL"] = backward_sum(d.reward.fillna(0).values, gamma * lam, end)
    d["h"], d["H"] = h, H
    d["hstar"] = H / (1 + 2 * H)

    z = (np.arctanh(d.act_canon_x.clip(-0.999999, 0.999999)) - d.mu_canon_x) / d.sigma_canon_x
    small = (~end) & (turn.abs() < 40)
    sign = -np.sign(np.corrcoef(d.act_canon_x[small], turn[small])[0, 1])
    d["z"] = z * sign * np.sign(d.yaw)
    d["u"] = d.fire - d.p_fire
    d["ok"] = (~end) & (z.abs() < 4) & (d.step >= 10)
    d["armed"] = (d.can_fire > 0.5) & (d.shells > 0)
    return d, table, w


def row(name, d, m, noise, terms):
    out = []
    for t in terms:
        b, se, n = slope(d[noise].values[m], d[t].values[m])
        out.append(f"{b:+.4f} ({b / se:+5.1f} se)" if np.isfinite(b) else f"{'n<50':>18}")
    print(f"{name:<26} {m.sum():>7} | " + " | ".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    args = ap.parse_args()
    terms = ["dense1", "denseL", "realL"]
    for prefix in args.prefixes:
        d, table, w = load(prefix, args.gamma, args.lam)
        print(f"##### {prefix.split('/')[-1]}  rows {len(d)}  turret rate {w:.1f} deg/decision")
        print("hit/shell table (rows distance band, cols |yaw| " + " ".join(map(str, YAW[:-1])) + "):")
        for (lo, hi), t in zip(DIST, table):
            print(f"  {lo:>3}-{hi:<3} m  " + " ".join(f"{v:.2f}" for v in t) + f"   h* {t[0] / (1 + 2 * t[0]):.2f}")
        # known answer: the gun noise moves the gun toward the enemy in view
        m = (d.ok & (d.distance < 100) & d.yaw.abs().between(5, 30)).values
        nxt_abs = d.groupby(["episode", "tank"]).yaw.shift(-1).abs()
        b, se, n = slope(d.z.values[m], (nxt_abs - d.yaw.abs()).values[m])
        print(f"known: in view dyaw_1 {b:+.3f} deg/sigma ({b / se:+.1f} se, n {n}) — must be < 0")
        print(f"{'gesture / cell':<26} {'n':>7} | " + " | ".join(f"{t:>18}" for t in terms))
        for lo, hi in DIST[:3]:
            m = (d.ok & d.armed & d.distance.between(lo, hi, inclusive="left") & d.yaw.abs().between(30, 150)).values
            row(f"turn off-field {lo}-{hi} m", d, m, "z", terms)
        for lo, hi in DIST:
            m = (d.ok & d.armed & d.distance.between(lo, hi, inclusive="left") & (d.yaw.abs() < 5)).values
            row(f"fine lay <5° {lo}-{hi} m", d, m, "z", terms)
        a = d.ok & d.armed & (d.H > 0)
        row("trigger, h < h*", d, (a & (d.h < d.hstar)).values, "u", terms)
        row("trigger, h* <= h < 0.5", d, (a & (d.h >= d.hstar) & (d.h < 0.5)).values, "u", terms)
        row("trigger, h >= 0.5", d, (a & (d.h >= 0.5)).values, "u", terms)
        row("trigger, no target in band", d, (d.ok & d.armed & (d.H == 0)).values, "u", terms)


if __name__ == "__main__":
    main()
