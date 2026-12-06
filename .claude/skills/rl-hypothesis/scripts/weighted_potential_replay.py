"""Turret credit under a distance-weighted aim potential over every enemy in line of sight.

Usage: weighted_potential_replay.py <probe prefix> <heightmap png> [--episodes N]
Needs <prefix>.csv (positions, gun heading and elevation, aim_p) and <prefix>_rewards.csv.
Potentials (scale 0.3, q_j = quality of the code's profile toward enemy j):
  code     : `aim_p` as exported (nearest living enemy in line of sight)
  near_rec : the same recomputed offline (control: must reproduce `code`)
  w1 / w2  : sum_j w(d_j) q_j / sum_j w(d_j) over enemies in line of sight, w = 1/d, 1/d^2
  smT      : same with w = exp(-d / T), T in m (softmax over -d / T)
Offline line of sight: ray against the height map only (tanks do not occlude); heights of the gun pivot and of
the chassis origin above ground are fitted on `aim_p`.
Turret credit: corr(z toward the nearest enemy, sum_l (gamma lambda)^l (gamma P' - P)), nearest < 100 m, by offset.
"""

import argparse

import numpy as np
import pandas as pd
from PIL import Image

GAMMA = 0.998
LAMBDAS = (0.95,)
KNEE = np.radians(15.0)
SCALE = 0.3
SPEED, G = 250.0, 9.8
TERRAIN_POS, TERRAIN_SCALE = np.array([0.0, 40.0, 0.0]), np.array([10.0, 200.0, 10.0])
EYE_ABOVE_PIVOT = 1.5
# m
SOFTMAX_TEMPERATURES = (5, 10, 20, 40)


def profile(err):
    return 1 - np.log1p(err / KNEE) / np.log1p(np.pi / KNEE)


class Ground:
    def __init__(self, png):
        img = np.asarray(Image.open(png).convert("RGB"), dtype=np.float64).mean(2) / 255.0
        self.h = img
        self.rows, self.cols = img.shape
        self.center = 0.5 * (img.min() + img.max())

    def __call__(self, x, z):
        u = (x - TERRAIN_POS[0]) / TERRAIN_SCALE[0] + (self.cols - 1) / 2
        v = (z - TERRAIN_POS[2]) / TERRAIN_SCALE[2] + (self.rows - 1) / 2
        u = np.clip(u, 0, self.cols - 1.001)
        v = np.clip(v, 0, self.rows - 1.001)
        u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
        fu, fv = u - u0, v - v0
        h = (self.h[v0, u0] * (1 - fu) * (1 - fv) + self.h[v0, u0 + 1] * fu * (1 - fv)
             + self.h[v0 + 1, u0] * (1 - fu) * fv + self.h[v0 + 1, u0 + 1] * fu * fv)
        return TERRAIN_POS[1] + (h - self.center) * TERRAIN_SCALE[1]


def low_elevation(x, y):
    disc = SPEED ** 4 - G * (G * x * x + 2 * y * SPEED ** 2)
    ok = (x > 0) & (disc >= 0)
    el = np.arctan((G * x * x + 2 * y * SPEED ** 2) / (x * (SPEED ** 2 + np.sqrt(np.maximum(disc, 0)))))
    return np.where(ok, el, np.nan)


def pairs(d, ground, h_pivot, h_chassis):
    """Every (row, other living tank) pair of the same step: distance, quality, line of sight."""
    key = d.episode.values * 100000 + d.step.values
    order = np.argsort(key, kind="stable")
    k = key[order]
    starts = np.r_[0, np.flatnonzero(np.diff(k)) + 1]
    ends = np.r_[starts[1:], len(k)]
    gx, gz = d.position_x.values, d.position_z.values
    ground_y = ground(gx, gz)
    heading = np.radians(d.chassis_heading.values + d.turret_yaw.values)
    elev = np.radians(d.canon_elevation.values)
    a_idx, b_idx = [], []
    for s, e in zip(starts, ends):
        rows = order[s:e]
        a, b = np.meshgrid(rows, rows, indexing="ij")
        m = a != b
        a_idx.append(a[m])
        b_idx.append(b[m])
    a, b = np.concatenate(a_idx), np.concatenate(b_idx)
    dx, dz = gx[b] - gx[a], gz[b] - gz[a]
    horiz = np.hypot(dx, dz)
    pivot_y = ground_y[a] + h_pivot
    target_y = ground_y[b] + h_chassis
    yaw_err = np.abs((np.arctan2(dx, dz) - heading[a] + np.pi) % (2 * np.pi) - np.pi)
    el_err = np.abs(elev[a] - low_elevation(horiz, target_y - pivot_y))
    q = np.where(np.isnan(el_err), 0.0, 0.5 * (profile(yaw_err) + profile(np.nan_to_num(el_err))))
    # line of sight: samples every 5 m from the eye to the target, above ground
    eye_y = pivot_y + EYE_ABOVE_PIVOT
    seen = np.ones(len(a), bool)
    t_max = int(np.ceil(horiz.max() / 5.0))
    for t in range(1, t_max):
        f = np.minimum(t * 5.0 / np.maximum(horiz, 1e-6), 1.0)
        live = (f < 0.98) & seen
        if not live.any():
            continue
        y = eye_y[live] + f[live] * (target_y[live] - eye_y[live])
        under = y < ground(gx[a][live] + f[live] * dx[live], gz[a][live] + f[live] * dz[live]) - 0.5
        idx = np.flatnonzero(live)
        seen[idx[under]] = False
    seen &= horiz > 6.0
    return a, b, np.sqrt(horiz ** 2 + (target_y - pivot_y) ** 2), q, seen


def potentials(n, a, dist, q, seen):
    near = np.full(n, np.inf)
    np.minimum.at(near, a[seen], dist[seen])
    is_near = seen & (dist == near[a])
    p = {"near_rec": np.zeros(n)}
    np.add.at(p["near_rec"], a[is_near], SCALE * q[is_near])
    # softmax over -d / T, shifted by the nearest distance for stability
    weights = {"w1": lambda: 1.0 / np.maximum(dist, 1.0), "w2": lambda: 1.0 / np.maximum(dist, 1.0) ** 2}
    for t in SOFTMAX_TEMPERATURES:
        weights[f"sm{t:g}"] = lambda t=t: np.exp(-(dist - near[a]) / t)
    for name, weight in weights.items():
        w = np.where(seen, weight(), 0.0)
        num, den = np.zeros(n), np.zeros(n)
        np.add.at(num, a, w * q)
        np.add.at(den, a, w)
        p[name] = np.where(den > 0, SCALE * num / np.maximum(den, 1e-12), 0.0)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("heightmap")
    ap.add_argument("--episodes", type=int, default=0, help="first N episodes only (0 = all)")
    args = ap.parse_args()

    cols = ["episode", "step", "tank", "distance", "yaw", "mu_canon_x", "sigma_canon_x", "act_canon_x",
            "turret_yaw", "canon_elevation", "position_x", "position_z", "chassis_heading", "shells", "aim_p"]
    d = pd.read_csv(args.prefix + ".csv", sep=";", usecols=cols)
    if args.episodes:
        d = d[d.episode < args.episodes]
    d = d.merge(pd.read_csv(args.prefix + "_rewards.csv", sep=";"), on=["episode", "step", "tank"], how="left")
    d = d.sort_values(["episode", "tank", "step"]).reset_index(drop=True)
    ground = Ground(args.heightmap)

    # fit the two heights on the code's potential (known answer)
    sub = d[d.episode == d.episode.min()].reset_index(drop=True)
    best = None
    for hp in (2.5, 3.5, 4.5, 5.5):
        for hc in (0.5, 1.5, 2.5):
            a, b, dist, q, seen = pairs(sub, ground, hp, hc)
            p = potentials(len(sub), a, dist, q, seen)["near_rec"]
            err = np.median(np.abs(p - sub.aim_p.values))
            if best is None or err < best[0]:
                best = (err, hp, hc)
    print(f"fit (first episode): median |near_rec - aim_p| {best[0]:.4f} at pivot {best[1]} m, chassis {best[2]} m")

    a, b, dist, q, seen = pairs(d, ground, best[1], best[2])
    p = potentials(len(d), a, dist, q, seen)
    err = np.abs(p["near_rec"] - d.aim_p.values)
    print(f"control on all rows: median |near_rec - aim_p| {np.median(err):.4f}, p90 {np.percentile(err, 90):.4f}, "
          f"corr {np.corrcoef(p['near_rec'], d.aim_p)[0, 1]:.3f}; visible enemies per tank median "
          f"{np.median(np.bincount(a[seen], minlength=len(d))):.0f}")
    d["code"] = d.aim_p
    for k, v in p.items():
        d[k] = v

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

    def corr(x, y):
        return float(np.corrcoef(x, y)[0, 1]) if len(x) > 30 else float("nan")

    z = (np.arctanh(d.act_canon_x.clip(-0.999999, 0.999999)) - d.mu_canon_x) / d.sigma_canon_x
    turn = ((nxt.yaw - d.yaw + 180) % 360) - 180
    live = (d.distance > 0) & (nxt.distance > 0) & ~end
    small = live & (turn.abs() < 40)
    toward = z * (-np.sign(corr(d.act_canon_x[small], turn[small])) * np.sign(d.yaw))
    armed = live & (d.shells > 0) & (z.abs() < 4)

    names = ("code", "w1", "w2") + tuple(f"sm{t:g}" for t in SOFTMAX_TEMPERATURES)
    credit = {(c, lam): lam_sum((np.where(end, 0.0, GAMMA * nxt[c].fillna(0)) - d[c]).values, lam)
              for c in names for lam in LAMBDAS}
    print("turret credit, nearest < 100 m: offset n | " + " | ".join(f"{c} lam {lam}" for c in names for lam in LAMBDAS))
    for lo, hi in ((5, 30), (30, 90), (90, 181)):
        m = (armed & (d.distance < 100) & (d.yaw.abs() >= lo) & (d.yaw.abs() < hi)).values
        print(f"{lo}-{hi} {m.sum()} | " + " | ".join(f"{corr(toward[m], credit[(c, lam)][m]):+.3f}"
                                                    for c in names for lam in LAMBDAS))


if __name__ == "__main__":
    main()
