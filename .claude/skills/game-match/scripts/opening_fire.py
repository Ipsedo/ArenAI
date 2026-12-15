"""Opening fire in game: when and at what the reserve is spent.

Usage: opening_fire.py <name>=<match export prefix> ...   (reads <prefix>_tanks.csv, ~2 s per export)

Rows: living tanks holding a shell at the start of the decision. The gun's state is the miss of its
line on the enemy closest to its axis (distance x sin(angle)): on target < 3 m, foot 3-6 m, beside
6-32 m, void >= 32 m; "no enemy in the field" = none within 22.5 deg of the axis. Prints, per export:
time share and shells per armed second by gun state; shells per armed second with no enemy in the
field by time since the start; shells fired per tank in the first 10 s; what becomes of the tanks
whose first 5 shells land no hit (hits credited up to 3 s after the 5th shell).
"""
import sys

import numpy as np
import pandas as pd

BANDS = [(0, 3, "on target (<3 m)"), (3, 6, "foot (3-6 m)"), (6, 32, "beside (6-32 m)"), (32, 1e9, "void (>=32 m)")]
WINDOWS = [(0, 10), (10, 30), (30, 120), (120, 300)]


def main():
    for arg in sys.argv[1:]:
        name, prefix = arg.split("=", 1)
        d = pd.read_csv(prefix + "_tanks.csv", sep=";").sort_values(["match", "tank", "second"])
        d = d[d.alive == 1].copy()
        d["miss"] = d.best_distance * np.sin(np.radians(d.best_angle.clip(upper=90)))
        d.loc[d.best_angle >= 90, "miss"] = 1e6
        d["armed"] = d.groupby(["match", "tank"]).shells.shift(1).fillna(1 / 3) > 0
        a = d[d.armed]
        print(f"== {name}: {len(a) * 0.1:.0f} armed tank-seconds, {int(a.fired.sum())} shells")
        for lo, hi, label in BANDS:
            x = a[(a.miss >= lo) & (a.miss < hi)]
            print(f"   {label:18s} time {len(x) / len(a):.3f}  shells/s {x.fired.sum() / (len(x) * 0.1):.2f}"
                  f"  share of shells {x.fired.sum() / a.fired.sum():.3f}")
        blind = a[a.best_angle >= 22.5]
        for lo, hi in WINDOWS:
            x = blind[(blind.second > lo) & (blind.second <= hi)]
            print(f"   no enemy in the field, {lo:3d}-{hi:3d} s: shells/s {x.fired.sum() / max(len(x), 1) * 10:.2f}"
                  f" ({len(x) * 0.1:.0f} tank-seconds)")
        first = d[d.second <= 10].groupby(["match", "tank"]).fired.sum()
        print(f"   shells per tank in the first 10 s: 0-2 {(first <= 2).mean():.2f}, 3-7"
              f" {((first >= 3) & (first <= 7)).mean():.2f}, 8+ {(first >= 8).mean():.2f}")
        rows = []
        for _, x in d.groupby(["match", "tank"]):
            fired, hits = x.fired.cumsum().to_numpy(), x.hits.cumsum().to_numpy()
            second, shells = x.second.to_numpy(), x.shells.to_numpy()
            if fired[-1] < 5:
                continue
            i = np.searchsorted(fired, 5)
            j = min(len(second) - 1, np.searchsorted(second, second[i] + 3))
            dry = np.flatnonzero(shells <= 0)
            rows.append((hits[j] > 0, len(dry) > 0))
        r = pd.DataFrame(rows, columns=["hit", "dry"])
        for hit, x in r.groupby("hit"):
            print(f"   first 5 shells {'with' if hit else 'without'} a hit: {len(x) / len(r):.2f} of the tanks,"
                  f" ending dry {x.dry.mean():.2f}")


if __name__ == "__main__":
    main()
