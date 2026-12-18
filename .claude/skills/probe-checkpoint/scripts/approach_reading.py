"""Does the policy drive toward the nearest enemy? Reads probe exports (decisions CSV with nearest_x / nearest_z).

Per export: 1 s displacement of the tank projected on the direction to the nearest living enemy at its start,
cos over moving tanks (> 1 m/s), share cos > 0.7 (0.25 for a uniform heading), speed, nearest distance over time,
hits per tank-episode. Usage: approach_reading.py <name>=<export prefix> ...
"""
import argparse

import numpy as np
import pandas as pd

WINDOW = 10  # decisions = 1 s at 0.1 s per decision
BANDS = [(0, 100), (100, 200), (200, 400), (400, 2000)]
TIMES_S = [0, 5, 10, 30, 60, 120]


def read(prefix):
    d = pd.read_csv(prefix + ".csv", sep=";",
                    usecols=["episode", "step", "tank", "distance", "shells", "position_x", "position_z",
                             "nearest_x", "nearest_z"]).sort_values(["episode", "tank", "step"])
    g = d.groupby(["episode", "tank"])
    later = g.shift(-WINDOW)
    same = later["step"].eq(d["step"] + WINDOW)
    dx, dz = later["position_x"] - d["position_x"], later["position_z"] - d["position_z"]
    tx, tz = d["nearest_x"] - d["position_x"], d["nearest_z"] - d["position_z"]
    move, target = np.hypot(dx, dz), np.hypot(tx, tz)
    d["speed"] = move / (WINDOW * 0.1)
    d["cos"] = (dx * tx + dz * tz) / (move * target)
    d.loc[~same | (target < 1e-3), ["speed", "cos"]] = np.nan
    r = pd.read_csv(prefix + "_rewards.csv", sep=";")
    return d, r


def summary(name, d, r):
    moving = d[d["speed"] > 1.0]
    te = r.groupby(["episode", "tank"])["hits"].sum()
    ep_s = d.groupby("episode")["step"].max().mean() * 0.1
    print(f"\n## {name}: {len(te)} tank-episodes, episode {ep_s:.1f} s, hits/tank-episode {te.mean():.3f} "
          f"({int(te.sum())} hits)")
    print(f"moving share {d['speed'].gt(1.0).mean():.2f}, median speed {d['speed'].median():.1f} m/s, "
          f"cos mean {moving['cos'].mean():+.3f}, cos > 0.7 {moving['cos'].gt(0.7).mean():.2f} (chance 0.25), "
          f"n {len(moving)}")
    armed = moving[moving["shells"] > 0]
    print(f"armed moving: cos mean {armed['cos'].mean():+.3f}, cos > 0.7 {armed['cos'].gt(0.7).mean():.2f}, "
          f"n {len(armed)}")
    for lo, hi in BANDS:
        b = moving[(moving["distance"] >= lo) & (moving["distance"] < hi)]
        if len(b):
            print(f"  nearest {lo}-{hi} m: cos {b['cos'].mean():+.3f}, > 0.7 {b['cos'].gt(0.7).mean():.2f}, "
                  f"n {len(b)}")
    print("median nearest distance (m) at " + ", ".join(
        f"{t} s: {d.loc[d['step'] == t * 10, 'distance'].median():.0f}"
        for t in TIMES_S if (d["step"] == t * 10).any()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", nargs="+", help="name=prefix (prefix without .csv)")
    args = parser.parse_args()
    for item in args.exports:
        name, prefix = item.split("=", 1)
        summary(name, *read(prefix))


if __name__ == "__main__":
    main()
