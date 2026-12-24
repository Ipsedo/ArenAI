"""Does a tank that keeps its shells earn more? Pay per tank-episode by the tank's held fire draw.

Input: a probe export played with --fire_draw_every at or above the episode's decisions (<prefix>.csv with
fire_draw, <prefix>_rewards.csv, <prefix>_shots.csv): each tank fires iff its fire probability exceeds its draw.
Output per band of the draw: tank-episodes, decisions lived, shells fired, hits scored, hit per landed shell,
the pay of its own hits and kills (3 hit + kill), the events' pay (own pay + received + death), the whole
reward, each a mean per tank-episode with its se; then the slope of the own pay on the draw.
Usage: fire_draw_pay.py <prefix> [--bands 0 0.55 0.9 0.96 1]
"""

import argparse

import numpy as np
import pandas as pd


def main(prefix, bands):
    d = pd.read_csv(prefix + ".csv", sep=";", usecols=["episode", "step", "tank", "fire_draw"])
    r = pd.read_csv(prefix + "_rewards.csv", sep=";")
    s = pd.read_csv(prefix + "_shots.csv", sep=";", usecols=["episode", "tank", "hit"])
    r["own"] = 3 * r.hit + r.kill
    r["events"] = r.own + r.received + r.death
    keys = ["episode", "tank"]
    t = d.groupby(keys).agg(draw=("fire_draw", "first"), lived=("step", "size"))
    t = t.join(r.groupby(keys).agg(fired=("fired", "sum"), hits=("hits", "sum"), own=("own", "sum"),
                                   events=("events", "sum"), reward=("reward", "sum"), died=("death", "min")))
    t = t.join(s.assign(hit=(s.hit > 0).astype(float)).groupby(keys).agg(landed=("hit", "size"), landed_hits=("hit", "sum")))
    t[["landed", "landed_hits"]] = t[["landed", "landed_hits"]].fillna(0)
    t["band"] = pd.cut(t.draw, bands, include_lowest=True)
    cell = lambda x: f"{x.mean():+.3f}+-{x.std(ddof=1) / np.sqrt(len(x)):.3f}"
    print("draw;tank-episodes;decisions lived;shells fired;hits;hit per landed shell;own pay;events' pay;reward;died")
    for band, g in t.groupby("band", observed=True):
        print(f"{band};{len(g)};{g.lived.mean():.0f};{g.fired.mean():.1f};{cell(g.hits)};"
              f"{g.landed_hits.sum() / max(g.landed.sum(), 1):.3f};{cell(g.own)};{cell(g.events)};{cell(g.reward)};"
              f"{(g.died < 0).mean():.2f}")
    x, y = t.draw - t.draw.mean(), t.own
    slope = (x * y).sum() / (x * x).sum()
    resid = y - y.mean() - slope * x
    print(f"slope of the own pay on the draw: {slope:+.3f}+-{np.sqrt((x * x * resid * resid).sum()) / (x * x).sum():.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix")
    parser.add_argument("--bands", type=float, nargs="*", default=[0, 0.55, 0.9, 0.96, 1])
    args = parser.parse_args()
    main(args.prefix, args.bands)
