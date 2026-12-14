"""How does the policy treat idle tanks? Read a probe export run with --idle_every N.

Usage: idle_target_reading.py <export prefix> [--every 4]
Active tanks only (index not a multiple of N), armed, step >= 10. Nearest tank recomputed from the positions of the
same step (checked against `distance`); per distance band and nearest idle / active: armed share with the gun within
5 deg of the nearest, p_fire when within 5 deg.
"""
import argparse

import numpy as np
import pandas as pd

DIST = ((0, 100), (100, 200), (200, 1e9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--every", type=int, default=4)
    args = ap.parse_args()
    d = pd.read_csv(args.prefix + ".csv", sep=";",
                    usecols=["episode", "step", "tank", "distance", "yaw", "shells", "p_fire", "position_x", "position_z"])
    near_idle = np.zeros(len(d), dtype=bool)
    err = []
    for _, g in d.groupby(["episode", "step"]):
        xy = g[["position_x", "position_z"]].values
        dist = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
        np.fill_diagonal(dist, np.inf)
        j = dist.argmin(1)
        near_idle[g.index.values] = (g.tank.values[j] % args.every) == 0
        err.extend(np.abs(dist[np.arange(len(g)), j] - g.distance.values))
    d["near_idle"] = near_idle
    print(f"nearest check: median |recomputed - distance| {np.median(err):.2f} m")
    a = d[(d.tank % args.every != 0) & (d.shells > 0) & (d.step >= 10)]
    print(f"{'band':<10} {'nearest':<7} {'n':>7} {'<5 share':>9} {'p_fire<5':>9}")
    for lo, hi in DIST:
        for lab, flag in (("idle", True), ("active", False)):
            m = a[(a.distance >= lo) & (a.distance < hi) & (a.near_idle == flag)]
            al = m[m.yaw.abs() < 5]
            print(f"{lo:>3}-{hi if hi < 1e8 else '':<6} {lab:<7} {len(m):>7} {len(al) / max(len(m), 1):>9.3f} "
                  f"{al.p_fire.mean() if len(al) else float('nan'):>9.3f}")


if __name__ == "__main__":
    main()
