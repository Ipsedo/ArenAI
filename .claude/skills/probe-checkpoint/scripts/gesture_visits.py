"""Does an exploration mode make the policy visit durable gestures? Compare probe exports of one save.

Usage: gesture_visits.py <name>=<export prefix> [...]   (first = reference)
Per episode (mean ± sd over episodes; (x) = (this - reference) / se):
  settled on target : armed decisions, nearest < 150 m, |yaw| < 2 deg and |dyaw| < 0.5 deg to the next decision
  turned in 3 s     : nearest off-field (|yaw| 30-150 deg) at t ⟹ |yaw| < 15 deg at t + 30 (same life)
  within 5 deg      : armed decisions with |yaw| < 5 deg to the nearest
  hits per tank     : landed hits per tank-episode (shots export)
  shells per tank   : shells fired per tank-episode
  emptied           : tank-episodes whose reserve reaches 0
"""
import statistics as st
import sys

import numpy as np
import pandas as pd


def per_episode(prefix):
    d = pd.read_csv(prefix + ".csv", sep=";", usecols=["episode", "step", "tank", "distance", "yaw", "shells"])
    d = d.sort_values(["episode", "tank", "step"]).reset_index(drop=True)
    g = d.groupby(["episode", "tank"])
    nxt_step, nxt_yaw = g.step.shift(-1), g.yaw.shift(-1)
    fut_step, fut_yaw = g.step.shift(-30), g.yaw.shift(-30)
    dyaw = ((nxt_yaw - d.yaw + 180) % 360 - 180).abs().where(nxt_step == d.step + 1)
    armed = (d.shells > 0) & (d.step >= 10)
    ay = d.yaw.abs()
    d["settled"] = (armed & (d.distance < 150) & (ay < 2) & (dyaw < 0.5)).astype(float).where(armed & (d.distance < 150))
    off = armed & ay.between(30, 150) & (fut_step == d.step + 30)
    d["turned"] = (fut_yaw.abs() < 15).astype(float).where(off)
    d["within5"] = (ay < 5).astype(float).where(armed)
    out = d.groupby("episode")[["settled", "turned", "within5"]].mean()
    tanks = d.groupby("episode").tank.nunique()
    emptied = d.groupby(["episode", "tank"]).shells.min().eq(0).groupby("episode").mean()
    s = pd.read_csv(prefix + "_shots.csv", sep=";")
    out["hits per tank"] = (s.assign(h=s.group_hits / s.group_size).groupby("episode").h.sum() / tanks)
    out["shells per tank"] = s.groupby("episode").size() / tanks
    out["emptied"] = emptied
    return out


def main():
    data = {}
    for arg in sys.argv[1:]:
        name, prefix = arg.split("=", 1)
        data[name] = per_episode(prefix)
    names = list(data)
    ref = data[names[0]]
    cols = ["settled", "turned", "within5", "hits per tank", "shells per tank", "emptied"]
    print(f"{'metric':<16} " + " ".join(f"{n:>24}" for n in names))
    for c in cols:
        cells = []
        for n in names:
            v = data[n][c].dropna()
            m, sd = v.mean(), v.std()
            if n == names[0]:
                cells.append(f"{m:.3f} ± {sd:.3f}")
            else:
                r = ref[c].dropna()
                se = np.sqrt(sd ** 2 / len(v) + r.std() ** 2 / len(r))
                cells.append(f"{m:.3f} ± {sd:.3f} ({(m - r.mean()) / se:+.1f})")
        print(f"{c:<16} " + " ".join(f"{x:>24}" for x in cells))


if __name__ == "__main__":
    main()
