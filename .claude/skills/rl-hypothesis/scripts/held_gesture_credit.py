"""Would a gesture that lasts W decisions be credited? Window readings on sampled probe exports (no launch).

Usage: held_gesture_credit.py <probe prefix> [...] [--gamma 0.998] [--lam 0.95] [--windows 1,3,10,30]
Needs <prefix>.csv and <prefix>_rewards.csv. z_t = yaw noise toward the nearest enemy (as turn_credit_decomposition.py),
u_t = fire sample - p_fire. For each window W (all W decisions in the same life):
  move  : |yaw|_{t+W} - |yaw|_t per unit of Z = sum_{i<W} z_{t+i}  (deg; < 0 = the summed gesture closes the angle)
  sumZ  : credit of Z (se robust inside a tank life: windows overlap) on the critic-free lambda-return from t (se) — a W-long gesture made of the policy's own
          independent noises (lower bound of a held or correlated gesture, which the policy cannot undo inside W)
  winR  : credit of z_t alone on the window reward sum_{i<W} L_{t+i} / W (se) — a reward window on today's
          independent per-decision noise
Cells: turn off-field 30-150 deg and fine lay < 5 deg by distance (armed), fire (u) off-axis >= 20 deg and aligned < 2 deg.
"""
import argparse

import numpy as np
import pandas as pd

DIST = ((0, 60), (60, 100), (100, 150))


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
    if len(z) < 50 or z.std() == 0:
        return np.nan, np.nan
    zc = z - z.mean()
    b = (zc * (x - x.mean())).sum() / (zc ** 2).sum()
    res = x - x.mean() - b * zc
    return b, res.std() / (z.std() * np.sqrt(len(z)))


def cluster_t(z, x, cl):
    """slope / se robust to correlation inside a tank life (overlapping windows share rows)."""
    m = np.isfinite(x) & np.isfinite(z)
    z, x, cl = z[m], x[m], cl[m]
    if len(z) < 50 or z.std() == 0:
        return np.nan
    zc = z - z.mean()
    b = (zc * (x - x.mean())).sum() / (zc ** 2).sum()
    res = x - x.mean() - b * zc
    score = pd.Series(zc * res).groupby(cl).sum().values
    return b / (np.sqrt((score ** 2).sum()) / (zc ** 2).sum())


def forward_window(x, life, w):
    """sum_{i<w} x_{t+i} when t..t+w-1 share a life, else nan."""
    s = pd.Series(x)
    out = s.groupby(life).transform(lambda v: v[::-1].rolling(w, min_periods=w).sum()[::-1])
    return out.values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--axis", default="canon_x", help="noise axis: canon_x, or canon_o (heading jump, run 573)")
    ap.add_argument("--windows", default="1,3,10,30")
    args = ap.parse_args()
    windows = [int(w) for w in args.windows.split(",")]
    for prefix in args.prefixes:
        d = pd.read_csv(prefix + ".csv", sep=";")
        d = d.merge(pd.read_csv(prefix + "_rewards.csv", sep=";"), on=["episode", "step", "tank"], how="left")
        d = d.sort_values(["episode", "tank", "step"]).reset_index(drop=True)
        nxt = d.groupby(["episode", "tank"]).shift(-1)
        cut = ((d.done > 0) | (d.truncated > 0)).values
        gap = (nxt.step.isna() | (nxt.step != d.step + 1)).values
        end = cut | gap
        life = np.concatenate([[0], np.cumsum(end[:-1].astype(int))])
        L = backward_sum(d.reward.fillna(0).values, args.gamma * args.lam, end)

        turn = ((nxt.yaw - d.yaw + 180) % 360) - 180
        act, mu, sg = d["act_" + args.axis], d["mu_" + args.axis], d["sigma_" + args.axis]
        z = (np.arctanh(act.clip(-0.999999, 0.999999)) - mu) / sg
        # sign of the noise toward the enemy from the yaw change 5 decisions later (a jump runs over several)
        fut = d.groupby(["episode", "tank"]).yaw.shift(-5)
        turn5 = ((fut - d.yaw + 180) % 360) - 180
        small = (~end) & turn5.notna() & (turn5.abs() < 90)
        sign = -np.sign(np.corrcoef(act[small], turn5[small])[0, 1])
        z = (z * sign * np.sign(d.yaw)).clip(-4, 4).values
        u = (d.fire - d.p_fire).values
        armed = (d.shells > 0).values
        ok = armed & (d.step >= 10).values
        dist, ay = d.distance.values, d.yaw.abs().values
        absyaw = pd.Series(ay)

        cells = []
        for lo, hi in DIST:
            cells.append((f"turn off-field {lo}-{hi}", "z", ok & (dist >= lo) & (dist < hi) & (ay >= 30) & (ay < 150)))
        for lo, hi in DIST:
            cells.append((f"fine lay <5 {lo}-{hi}", "z", ok & (dist >= lo) & (dist < hi) & (ay < 5)))
        cells.append(("fire >= 20 off", "u", ok & (ay >= 20)))
        cells.append(("fire aligned < 2, < 100 m", "u", ok & (ay < 2) & (dist < 100)))

        print(f"##### {prefix.split('/')[-1]}  rows {len(d)}")
        head = " | ".join(f"W{w:<2} move / sumZ / winR" for w in windows)
        print(f"  {'cell':<26} {'n':>7} | {head}")
        cache = {}
        for w in windows:
            fut = absyaw.groupby(life).shift(-w).values
            cache[w] = {
                "Zz": forward_window(z, life, w), "Zu": forward_window(u, life, w),
                "move": fut - ay, "win": forward_window(L, life, w) / w,
            }
        for name, kind, m in cells:
            out = []
            noise = z if kind == "z" else u
            for w in windows:
                c = cache[w]
                Z = c["Zz"] if kind == "z" else c["Zu"]
                bm, _ = slope(Z[m], c["move"][m]) if kind == "z" else (np.nan, np.nan)
                t1 = cluster_t(Z[m], L[m], life[m])
                b2, s2 = slope(noise[m], c["win"][m])
                mv = f"{bm:+.2f}" if np.isfinite(bm) else "  -  "
                out.append(f"{mv} / {t1:+5.1f} / {b2 / s2:+5.1f}")
            print(f"  {name:<26} {m.sum():>7} | " + " | ".join(out))


if __name__ == "__main__":
    main()
