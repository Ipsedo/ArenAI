"""Opening fire in game: when and at what the reserve is spent.

Usage: opening_fire.py <name>=<match export prefix> ... [--opening 10]   (reads <prefix>_tanks.csv, ~2 s per export)

Rows: living tanks holding a shell at the start of the decision. The gun's state is the miss of its
line on the enemy closest to its axis (distance x sin(angle)): on target < 3 m, foot 3-6 m, beside
6-32 m, void >= 32 m; "no enemy in the field" = none within 22.5 deg of the axis.

Each quantity is printed as « pooled (mean +- sd over matches) »: pooled over every tank-second of the export,
then read match by match. A match without a tank-second in a cell leaves that cell's mean. Quantities: time share
and shells per armed second by gun state, over the match and over its first --opening seconds; the opening's shells
by gun state; shells per armed second with no enemy in the field by time since the start; shells fired per tank in
the opening; what becomes of the tanks whose first 5 shells land a hit or not (hits credited up to 3 s after the
5th shell).
"""
import argparse

import numpy as np
import pandas as pd

BANDS = [(0, 3, "on target (<3 m)"), (3, 6, "foot (3-6 m)"), (6, 32, "beside (6-32 m)"), (32, 1e9, "void (>=32 m)")]
WINDOWS = [(0, 10), (10, 30), (30, 120), (120, 300)]
SECONDS_PER_ROW = 0.1


def load(prefix):
    d = pd.read_csv(prefix + "_tanks.csv", sep=";").sort_values(["match", "tank", "second"])
    d = d[d.alive == 1].copy()
    d["miss"] = d.best_distance * np.sin(np.radians(d.best_angle.clip(upper=90)))
    d.loc[d.best_angle >= 90, "miss"] = 1e6
    d["armed"] = d.groupby(["match", "tank"]).shells.shift(1).fillna(1 / 3) > 0
    return d


def ratio(a, b):
    return a / b if b else np.nan


def first_shells(d):
    """Share of the tanks whose first 5 shells land a hit, and the share of each group ending dry."""
    rows = []
    for _, x in d.groupby(["match", "tank"]):
        fired, hits = x.fired.cumsum().to_numpy(), x.hits.cumsum().to_numpy()
        second = x.second.to_numpy()
        if fired[-1] < 5:
            continue
        i = np.searchsorted(fired, 5)
        j = min(len(second) - 1, np.searchsorted(second, second[i] + 3))
        rows.append((bool(hits[j] > 0), bool((x.shells <= 0).any())))
    r = pd.DataFrame(rows, columns=["hit", "dry"])
    return {
        "first 5 shells with a hit, share of tanks": ratio(r.hit.sum(), len(r)),
        "  ending dry, first 5 with a hit": r[r.hit].dry.mean() if r.hit.any() else np.nan,
        "  ending dry, first 5 without a hit": r[~r.hit].dry.mean() if (~r.hit).any() else np.nan,
    }


def readings(d, opening):
    """Every quantity over the rows of `d` (one match or several), by printed name."""
    a = d[d.armed]
    early = a[a.second <= opening]
    out = {}
    for name, rows in (("match", a), (f"0-{opening:g} s", early)):
        for lo, hi, label in BANDS:
            x = rows[(rows.miss >= lo) & (rows.miss < hi)]
            out[f"{name}, {label}: time share"] = ratio(len(x), len(rows))
            out[f"{name}, {label}: shells/s"] = ratio(x.fired.sum(), len(x) * SECONDS_PER_ROW)
            out[f"{name}, {label}: share of shells"] = ratio(x.fired.sum(), rows.fired.sum())
    blind = a[a.best_angle >= 22.5]
    for lo, hi in WINDOWS:
        x = blind[(blind.second > lo) & (blind.second <= hi)]
        out[f"no enemy in the field, {lo}-{hi} s: shells/s"] = ratio(x.fired.sum(), len(x) * SECONDS_PER_ROW)
    early = d[d.second <= opening].groupby(["match", "tank"]).agg(fired=("fired", "sum"), hits=("hits", "sum"))
    out[f"0-{opening:g} s: shells per tank"] = early.fired.mean()
    out[f"0-{opening:g} s: hits per shell"] = ratio(early.hits.sum(), early.fired.sum())
    out[f"0-{opening:g} s: tanks firing 0-2 shells"] = (early.fired <= 2).mean()
    out[f"0-{opening:g} s: tanks firing 8 shells or more"] = (early.fired >= 8).mean()
    return out | first_shells(d)


def over_matches(d, opening):
    """Pooled readings, and per quantity its mean and sd over matches."""
    per = pd.DataFrame([readings(x, opening) for _, x in d.groupby("match")])
    return readings(d, opening), per.mean(), per.std(ddof=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("exports", nargs="+")
    parser.add_argument("--opening", type=float, default=10.0)
    args = parser.parse_args()
    for arg in args.exports:
        name, prefix = arg.split("=", 1)
        d = load(prefix)
        pooled, mean, sd = over_matches(d, args.opening)
        print(f"== {name}: {d.armed.sum() * SECONDS_PER_ROW:.0f} armed tank-seconds, "
              f"{int(d[d.armed].fired.sum())} shells, {d.match.nunique()} matches")
        for key, value in pooled.items():
            print(f"   {key:52s} {value:.3f} ({mean[key]:.3f} +- {sd[key]:.3f})")


if __name__ == "__main__":
    main()
