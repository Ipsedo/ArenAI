"""Shells fired away from every enemy in game: how many, and locked to what.

Usage: void_fire.py <name>=<match export prefix> ...   (reads <prefix>_tanks.csv, ~2 s per export)

Rows: living tanks holding a shell at the start of the decision. The gun's line is judged on the enemy
closest to its axis: miss = distance x sin(angle). Prints, per export:
  - the shells by class: on the enemy (< 6 m), beside (6-32 m), void with an enemy within 22.5 deg of
    the axis (line >= 32 m off), void with no enemy within 22.5 deg; the distance of that enemy;
  - for the last class, shells per armed second by time since the start, for every tank and for the
    tanks still armed with an empty field after 120 s (a rate that falls for all and not for them is
    the leaking tanks going dry, not a clock);
  - the same rate by time since the gun was last within 6 m of an enemy, by distance of the nearest
    enemy and by turret motion over 0.3 s.
"""
import sys

import numpy as np
import pandas as pd

WINDOWS = [0, 10, 30, 120, 300, 1e9]
CLASSES = ("on the enemy (< 6 m)", "beside (6-32 m)", "void, enemy within 22.5 deg", "void, no enemy within 22.5 deg")


def rate(f):
    return f"{f.fired.sum() / max(len(f) * 0.1, 1e-9):.3f} ({len(f) * 0.1:.0f} s)"


def window(k):
    return f"{k.left:g}-{k.right if k.right < 1e8 else 'end'}"


def load(prefix):
    d = pd.read_csv(prefix + "_tanks.csv", sep=";").sort_values(["match", "tank", "second"]).reset_index(drop=True)
    d = d[d.alive == 1].copy()
    g = d.groupby(["match", "tank"])
    d["armed"] = g.shells.shift(1).fillna(1 / 3) > 0
    d["miss"] = np.where(d.best_angle >= 90, 1e6, d.best_distance * np.sin(np.radians(d.best_angle.clip(upper=90))))
    d["cls"] = np.select([d.miss < 6, d.miss < 32, d.best_angle < 22.5], CLASSES[:3], CLASSES[3])
    d["win"] = pd.cut(d.second, WINDOWS, right=False)
    contact = d.second.where(d.miss < 6)
    d["since"] = d.second - contact.groupby([d.match, d.tank]).ffill()
    d["turn"] = g.turret.diff(3).abs() if "turret" in d else np.nan
    return d, g.ngroups


def main():
    for arg in sys.argv[1:]:
        name, prefix = arg.split("=", 1)
        d, tanks = load(prefix)
        a = d[d.armed]
        total = a.fired.sum()
        print(f"== {name}: {tanks} tank-matches, {int(total)} shells ({total / tanks:.1f} per tank), hit / shell {d.hits.sum() / total:.3f}")
        for c in CLASSES:
            s = a[(a.cls == c) & (a.fired > 0)]
            print(f"   {c:<32} share {s.fired.sum() / total:.2f}  that enemy at {s.best_distance.median():.0f} m"
                  f" (p25 {s.best_distance.quantile(0.25):.0f}, p75 {s.best_distance.quantile(0.75):.0f})")
        near = pd.cut(a.nearest_distance, [0, 100, 150, 250, 400, 1e5], right=False)
        print("   armed time by distance of the nearest enemy: " + "  ".join(
            f"{k}: {v / len(a):.2f}" for k, v in a.groupby(near, observed=True).size().items()))
        v = a[a.best_angle >= 22.5]
        print("   no enemy within 22.5 deg, shells/s by time since the start: " + "  ".join(
            f"{window(k)}: {rate(f)}" for k, f in v.groupby("win", observed=True)))
        late = set(map(tuple, v[v.second >= 120][["match", "tank"]].drop_duplicates().values))
        same = v[[t in late for t in zip(v.match, v.tank)]]
        print(f"   the {len(late)} tanks still armed with an empty field after 120 s: " + "  ".join(
            f"{window(k)}: {rate(f)}" for k, f in same.groupby("win", observed=True)))
        since = pd.cut(v.since.fillna(1e6), [0, 1, 3, 10, 1e5, 1e7], right=False,
                       labels=["< 1 s", "1-3 s", "3-10 s", "> 10 s", "never yet"])
        print("   by time since the gun was last within 6 m of an enemy: " + "  ".join(
            f"{k}: {rate(f)} {int(f.fired.sum())} shells" for k, f in v.groupby(since, observed=True)))
        near = pd.cut(v.nearest_distance, [0, 100, 150, 250, 1e5], right=False)
        print("   by distance of the nearest enemy, m: " + "  ".join(f"{k}: {rate(f)}" for k, f in v.groupby(near, observed=True)))
        if v.turn.isna().all():
            continue
        moving = pd.cut(v.turn.fillna(0), [0, 0.02, 0.1, 10], right=False, labels=["still", "slow", "turning"])
        print("   by turret motion over 0.3 s: " + "  ".join(f"{k}: {rate(f)}" for k, f in v.groupby(moving, observed=True)))


if __name__ == "__main__":
    main()
