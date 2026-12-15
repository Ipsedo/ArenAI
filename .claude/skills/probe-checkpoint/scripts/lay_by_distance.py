"""How far off the gun stays from the enemy closest to its axis, by that enemy's distance.

Usage: lay_by_distance.py <name>=<export prefix> [...]
A probe export (<prefix>.csv, sampled actions, train rules) or a game-match export (<prefix>_tanks.csv,
deterministic, no sampling noise) is recognised by its files.
Rows: living tanks past the first second, an enemy within 22.5 deg of the gun axis (zoomed field), gun more
than -20 deg up; straight-line angle `best_angle`, no ballistic drop, no line of sight.
Per distance band of that enemy:
  angle   : median angle off the gun axis, mean +- sd over episodes or matches (deg)
  <1 <2 <5: share of the rows under 1, 2 and 5 deg
  miss    : median of distance * angle (m)
  hull    : half-width of a hull (3.75 m) seen from the band's median distance (deg)
  noise   : probe only, rows under 5 deg: sd of the sampled minus the mean turret rotation (deg / decision)
  still   : match only, rows under 5 deg: share of turret commands under 0.05 (a rotation under 0.003 deg)
"""
import os
import sys

import numpy as np
import pandas as pd

BANDS = [(0, 60), (60, 100), (100, 150), (150, 250), (250, 1e9)]
HULL = 3.75


def load(prefix):
    if os.path.exists(prefix + "_tanks.csv"):
        d = pd.read_csv(prefix + "_tanks.csv", sep=";")
        d = d[(d.alive == 1) & (d.second >= 1.0)]
        d = d.rename(columns={"match": "group"})
        d["still"] = (d.turret.abs() < 0.05).astype(float)
        return d[(d.best_angle < 22.5) & (d.canon_elevation > -20)], "still"
    cols = ["episode", "step", "best_angle", "best_distance", "mu_canon_x", "act_canon_x", "canon_relative_elevation"]
    d = pd.read_csv(prefix + ".csv", sep=";", usecols=cols)
    d = d[d.step >= 10].rename(columns={"episode": "group"})
    d["noise"] = 18 * (d.act_canon_x ** 3 - np.tanh(d.mu_canon_x) ** 3)
    return d[(d.best_angle < 22.5) & (d.canon_relative_elevation > -20)], "noise"


def main():
    for arg in sys.argv[1:]:
        name, prefix = arg.split("=", 1)
        d, extra = load(prefix)
        print(f"\n== {name} ({'game match' if extra == 'still' else 'probe'})")
        for lo, hi in BANDS:
            c = d[(d.best_distance >= lo) & (d.best_distance < hi)]
            if len(c) < 300:
                continue
            per = c.groupby("group").best_angle.median()
            near = c[c.best_angle < 5]
            last = f"still {near.still.mean():.2f}" if extra == "still" else f"noise {near.noise.std():.2f}"
            label = f"{lo:g}-{hi:g}" if hi < 1e9 else f">= {lo:g}"
            print(f"  {label:>8} m n {len(c):6d} | angle {per.mean():5.2f} +- {per.std():.2f} | "
                  f"<1 {(c.best_angle < 1).mean():.2f} <2 {(c.best_angle < 2).mean():.2f} <5 {(c.best_angle < 5).mean():.2f} | "
                  f"miss {(c.best_distance * np.radians(c.best_angle)).median():5.1f} | "
                  f"hull {np.degrees(HULL / c.best_distance.median()):.1f} | {last}")


if __name__ == "__main__":
    main()
