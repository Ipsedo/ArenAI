"""Where the shells leave from and where the armed time goes, in game matches.

Usage: match_gun_reading.py <name>=<match export prefix> [...]   (first = reference)
Reads <prefix>_tanks.csv (one row per living-or-dead enemy tank and decision). Mean +- sd over matches.

Shots: each shot is placed by the miss of the gun line at fire, miss = best_distance * best_angle
(the enemy closest to the gun axis, straight line, no line of sight), in the bands of the training bell:
top 0-1 m, shoulder 1-3 m, foot 3-6 m, well 6-32 m, far >= 32 m. A hit registered within 2 s after a shot
of the same tank is credited to its latest uncredited shot.
  share      : share of the shots fired from the band
  hit/shell  : hits credited per shot of the band
  misses     : share of all uncredited shots that left from the band
Armed time (living tank with a shell left), split in this order:
  on target          : gun axis < 5 deg of an enemy
  gun low            : gun elevation < -5 deg
  nobody near        : nearest enemy >= 150 m
  enemy off field    : nearest enemy beyond 22.5 deg of the gun in yaw
  in field, not laid : the rest
"""
import sys

import numpy as np
import pandas as pd

EDGES = [1.0, 3.0, 6.0, 32.0]
BANDS = ["top 0-1", "shoulder 1-3", "foot 3-6", "well 6-32", "far >= 32"]
STATES = ["on target", "gun low", "nobody near", "enemy off field", "in field, not laid"]


def credit_hits(tank):
    """Per shot of one tank-match: 1 if a later hit within 2 s is credited to it."""
    shots = tank.index[tank.fired > 0].tolist()
    got = dict.fromkeys(shots, 0)
    free = []
    seconds = tank.second.to_dict()
    hits = tank.hits.to_dict()
    for i in tank.index:
        if i in got:
            free.append(i)
        for _ in range(int(hits[i])):
            while free and seconds[i] - seconds[free[0]] > 2.0:
                free.pop(0)
            if free:
                got[free.pop()] = 1
    return pd.Series(got, dtype=float)


def load(prefix):
    d = pd.read_csv(prefix + "_tanks.csv", sep=";")
    d = d[d.alive == 1].sort_values(["match", "tank", "second"]).reset_index(drop=True)
    d["miss"] = d.best_distance * np.radians(d.best_angle)
    d["band"] = np.digitize(d.miss, EDGES)
    credited = pd.concat([credit_hits(t) for _, t in d.groupby(["match", "tank"])])
    shots = d.loc[credited.index, ["match", "second", "band", "best_distance"]].assign(hit=credited)
    armed = d[d.out_of_shells == 0].copy()
    state = np.full(len(armed), 4)
    state[(armed.nearest_yaw.abs() >= 22.5).to_numpy()] = 3
    state[(armed.nearest_distance >= 150).to_numpy()] = 2
    state[(armed.canon_elevation < -5).to_numpy()] = 1
    state[(armed.best_angle < 5).to_numpy()] = 0
    armed["state"] = state
    return shots, armed


def cell(v):
    v = v.dropna()
    return f"{v.mean():.2f} +- {v.std():.2f}" if len(v) > 1 else "-"


def main():
    data = {}
    for arg in sys.argv[1:]:
        name, prefix = arg.split("=", 1)
        data[name] = load(prefix)
    names = list(data)
    width = 18
    print(f"{'':<26}" + "".join(f"{n:>{width}}" for n in names))
    for title, pick in (("shots: share", "share"), ("shots: hit/shell", "hit"), ("shots: share of misses", "misses")):
        print(title)
        for b, band in enumerate(BANDS):
            line = f"  {band:<24}"
            for n in names:
                s = data[n][0]
                if pick == "share":
                    v = s.assign(x=(s.band == b).astype(float)).groupby("match").x.mean()
                elif pick == "hit":
                    v = s[s.band == b].groupby("match").hit.mean()
                else:
                    lost = s[s.hit == 0]
                    v = lost.assign(x=(lost.band == b).astype(float)).groupby("match").x.mean()
                line += f"{cell(v):>{width}}"
            print(line)
    print("shots: fired in the first 10 s (share), hit/shell of all shots")
    line = f"  {'':<24}"
    for n in names:
        s = data[n][0]
        first = s.assign(x=(s.second <= 10).astype(float)).groupby("match").x.mean()
        line += f"{f'{first.mean():.2f} / {s.groupby('match').hit.mean().mean():.2f}':>{width}}"
    print(line)
    print("armed time: share")
    for k, state in enumerate(STATES):
        line = f"  {state:<24}"
        for n in names:
            a = data[n][1]
            v = a.assign(x=(a.state == k).astype(float)).groupby("match").x.mean()
            line += f"{cell(v):>{width}}"
        print(line)


if __name__ == "__main__":
    main()
