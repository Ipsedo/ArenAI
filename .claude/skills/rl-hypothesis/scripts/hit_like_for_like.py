"""Hit/shell at equal aim error and clear fire path — to compare a policy export with oracle or substitution exports.

Usage: hit_like_for_like.py <heightmap png> <probe prefix> [<probe prefix> ...]
Needs <prefix>.csv (positions, sampled gun commands) and <prefix>_shots.csv. Shots whose best-aligned target is the
nearest enemy. Error at the fire decision: |yaw|, |pitch + drop| (the oracle's own criterion). Clearance: min of
(low ballistic arc - ground) along the path, as fire_line_clearance.py. Command: |act_canon_x|, |act_canon_y| of
the fire decision, share of full scale.
"""

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from weighted_potential_replay import SPEED, G, Ground, low_elevation  # noqa: E402

H_PIVOT, H_CHASSIS = 4.5, 2.5
BANDS = ((0, 60), (60, 100), (100, 150), (150, 250))


def report(prefix, ground):
    cols = ["episode", "step", "tank", "position_x", "position_z", "act_canon_x", "act_canon_y"]
    d = pd.read_csv(prefix + ".csv", sep=";", usecols=cols).sort_values(["episode", "step", "tank"]).reset_index(drop=True)
    s = pd.read_csv(prefix + "_shots.csv", sep=";")
    s = s[(s.fire_best_distance - s.fire_distance).abs() < 1].copy()
    s["hit"] = s.group_hits / s.group_size
    s["el"] = s.fire_pitch + np.degrees(np.arctan(G * s.fire_distance / (2 * SPEED**2)))
    idx = d.groupby(["episode", "step"]).indices
    px, pz, tk = d.position_x.values, d.position_z.values, d.tank.values
    clear, cx, cy = [], [], []
    for r in s.itertuples():
        g = idx.get((r.episode, r.fire_step))
        me = g[tk[g] == r.tank] if g is not None else []
        others = g[tk[g] != r.tank] if g is not None else []
        if len(me) == 0 or len(others) == 0:
            clear.append(np.nan), cx.append(np.nan), cy.append(np.nan)
            continue
        me = me[0]
        dist = np.hypot(px[others] - px[me], pz[others] - pz[me])
        t, h = others[dist.argmin()], dist.min()
        y0, y1 = float(ground(px[me], pz[me])) + H_PIVOT, float(ground(px[t], pz[t])) + H_CHASSIS
        el = float(low_elevation(np.array([h]), np.array([y1 - y0]))[0])
        x = np.arange(4.0, max(h - 5.0, 4.1), 2.0)
        arc = y0 + x * np.tan(el) - G * x * x / (2 * SPEED**2 * np.cos(el) ** 2)
        gy = ground(px[me] + (px[t] - px[me]) * x / h, pz[me] + (pz[t] - pz[me]) * x / h)
        clear.append(np.nan if np.isnan(el) else float((arc - gy).min()))
        cx.append(abs(d.act_canon_x.values[me])), cy.append(abs(d.act_canon_y.values[me]))
    s["clear"], s["cx"], s["cy"] = clear, cx, cy
    print(f"\n== {prefix.rsplit('/', 1)[-1]}: shots on the nearest {len(s)}")
    print("band | all: n, hit | clear > 1 m: n, hit | both errors < 1 deg: n, hit, blocked share | both < 1 deg and clear: n, hit (se) | "
          "median |yaw command| / |pitch command| of those | same, both commands < 0.15: n, hit")
    for lo, hi in BANDS:
        b = s[(s.fire_distance >= lo) & (s.fire_distance < hi)]
        if len(b) < 30:
            continue

        def cell(m):
            return f"{int(m.sum())}, {b.hit[m].mean():.3f}" if m.sum() >= 20 else f"{int(m.sum())}, -"

        both = (b.fire_yaw.abs() < 1) & (b.el.abs() < 1)
        fine = both & (b.clear > 1)
        se = np.sqrt(b.hit[fine].var() / max(fine.sum(), 1)) if fine.sum() >= 20 else np.nan
        print(f"{lo}-{hi} | {len(b)}, {b.hit.mean():.3f} | {cell(b.clear > 1)} | {cell(both)}, {(b.clear[both] < 0).mean():.3f} | {cell(fine)} ({se:.3f}) | "
              f"{b.cx[fine].median():.2f} / {b.cy[fine].median():.2f} | {cell(fine & (b.cx < 0.15) & (b.cy < 0.15))}")


if __name__ == "__main__":
    terrain = Ground(sys.argv[1])
    for p in sys.argv[2:]:
        report(p, terrain)
