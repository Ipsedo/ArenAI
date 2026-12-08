"""Aim error once the nearest enemy is near the gun axis, per probe export — to compare exports (zoom on / off).

Usage: aim_error_in_window.py <probe prefix> [<probe prefix> ...]
Needs <prefix>.csv. Population: step >= 10, nearest living enemy within 5 deg in yaw and in pitch of the gun
axis; by distance band. Per export: share of decisions in the population, median and RMS of the yaw and pitch
error (deg), share within 1 deg in both, gun yaw motion per decision (median |yaw_t - yaw_t-1|, same target),
mean p_zoom. A bootstrap over tank-episodes gives the sd of each median.
"""

import sys

import numpy as np
import pandas as pd

BANDS = ((0, 60), (60, 100), (100, 150), (150, 250))
WINDOW = 5.0


def spread(values, groups, stat, draws=200, seed=0):
    rng = np.random.default_rng(seed)
    by = pd.Series(values).groupby(groups).apply(lambda s: s.values)
    return np.std([stat(np.concatenate(by.sample(len(by), replace=True, random_state=int(rng.integers(1 << 31))).values)) for _ in range(draws)])


def report(prefix):
    d = pd.read_csv(prefix + ".csv", sep=";")
    d = d.sort_values(["episode", "tank", "step"]).reset_index(drop=True)
    key = (d.episode.values * 1000 + d.tank.values).astype(int)
    yaw, pitch, dist = d.yaw.values, d.pitch.values, d.distance.values
    late = d.step.values >= 10
    box = late & (np.abs(yaw) < WINDOW) & (np.abs(pitch) < WINDOW)
    same = np.r_[False, (key[1:] == key[:-1]) & (np.abs(dist[1:] - dist[:-1]) < 5)]
    move = np.abs(np.r_[0.0, yaw[1:] - yaw[:-1]])
    print(f"\n##### {prefix.rsplit('/', 1)[-1]}: decisions {len(d)}, mean p_zoom {d.p_zoom.mean():.2f}")
    print("band | decisions with the nearest there | in the window | tank-episodes | median |yaw| (sd) | median |pitch| (sd) | RMS yaw | RMS pitch | within 1 deg both | median gun yaw motion per decision")
    for lo, hi in BANDS:
        band = late & (dist >= lo) & (dist < hi)
        m = band & box
        if m.sum() < 200:
            print(f"{lo}-{hi} | {int(band.sum())} | {int(m.sum())} | too few")
            continue
        ay, ap = np.abs(yaw[m]), np.abs(pitch[m])
        print(f"{lo}-{hi} | {int(band.sum())} | {m.sum() / band.sum():.3f} | {len(np.unique(key[m]))} | "
              f"{np.median(ay):.2f} ({spread(ay, key[m], np.median):.2f}) | {np.median(ap):.2f} ({spread(ap, key[m], np.median):.2f}) | "
              f"{np.sqrt((ay ** 2).mean()):.2f} | {np.sqrt((ap ** 2).mean()):.2f} | {((ay < 1) & (ap < 1)).mean():.3f} | {np.median(move[m & same]):.2f}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        report(p)
