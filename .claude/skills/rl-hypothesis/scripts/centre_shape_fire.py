"""Does a decor shape in the centre of the view go with a confident trigger when no enemy is in the gun's field?

Usage: centre_shape_fire.py <probe prefix> ...   (needs <prefix>.csv and <prefix>.frames of probe --frames; ~25 s)
The covered shares are cached in <prefix>_centre.csv: the frames can leave once read.

Population `nothing`: ready decisions with no enemy and no wreck within 22.5 deg of the gun, the gun not within
5 deg of an enemy over the last 3 decisions. Image proxy, per frame: share of the central window (60 x 60 px
above the own turret, about +-9 deg) covered by a saturated colour whose hue is not the ground's (ground hue =
circular mean of the bottom corners). Known answer printed first: the window of an enemy on target under 100 m
is covered, the window of `nothing` is empty at the median.
Prints, per export: the share of p_fire >= 0.5 with a tank on target, a shape in the centre and an empty centre
(sd over a bootstrap of episodes), mean p_fire and that share by covered share, and by time since the start.
Then, over every decision of the CSV: the share of the shells that leave with a shape in the centre and with
nothing in the field (frame sampling scaled back, sd over a bootstrap of episodes), and how often the reserve is
empty (tank-episodes that run dry, decisions with a tank on target spent dry).
"""
import os
import sys

import numpy as np
import pandas as pd

RECORD = np.dtype([("header", "<f4", 10), ("frame", "u1", (3, 128, 256))])
COVER = ((0, 0.02), (0.02, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 1.01))
STEPS = [0, 10, 100, 300, 600, 100000]


def hue_saturation(rgb):
    r, g, b = (rgb[..., i].astype(np.float32) / 255 for i in range(3))
    top, low = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    delta = np.where(top - low > 1e-6, top - low, 1.0)
    hue = np.where(top == r, (g - b) / delta, np.where(top == g, 2 + (b - r) / delta, 4 + (r - g) / delta)) / 6 % 1
    return hue, np.where(top > 0, (top - low) / np.maximum(top, 1e-6), 0)


def centre_cover(frame):
    """Share of the central window covered by a saturated colour other than the ground's; nan without a ground."""
    hue, sat = hue_saturation(frame.transpose(1, 2, 0))
    corners = np.concatenate([hue[100:, :70].ravel(), hue[100:, 186:].ravel()])
    coloured = np.concatenate([sat[100:, :70].ravel(), sat[100:, 186:].ravel()]) > 0.35
    if coloured.sum() < 200:
        return np.nan
    ground = np.angle(np.exp(2j * np.pi * corners[coloured]).mean()) / (2 * np.pi) % 1
    gap = np.abs((hue[30:90, 98:158] - ground + 0.5) % 1 - 0.5)
    return ((sat[30:90, 98:158] > 0.35) & (gap > 0.08)).mean()


def decisions(prefix):
    """Every decision of the export with its class: `nothing`, `on target` or `other`."""
    cols = ["episode", "step", "tank", "best_angle", "best_distance", "can_fire", "shells", "p_fire", "fire", "wreck_angle"]
    d = pd.read_csv(prefix + ".csv", sep=";", usecols=cols).sort_values(["episode", "tank", "step"]).reset_index(drop=True)
    g = d.groupby(["episode", "tank"])
    recent = sum((g.best_angle.shift(k) < 5).fillna(False) for k in (1, 2, 3)) > 0
    ready = d.can_fire > 0.5
    d["cls"] = np.select([ready & (d.best_angle >= 22.5) & (d.wreck_angle >= 22.5) & ~recent,
                          ready & (d.best_angle < 2) & (d.best_distance < 100)], ["nothing", "on target"], "other")
    return d


def covers(prefix):
    """Ready decisions of the two classes with their covered share; cached in <prefix>_centre.csv once read."""
    cache = prefix + "_centre.csv"
    if os.path.exists(cache):
        return pd.read_csv(cache, sep=";")
    d = decisions(prefix)
    records = np.memmap(prefix + ".frames", dtype=RECORD, mode="r")
    head = pd.DataFrame(np.asarray(records["header"][:, :3]).astype(int), columns=["episode", "step", "tank"])
    d = d.merge(head.assign(record=np.arange(len(head))), on=["episode", "step", "tank"])
    on_target = d[d.cls == "on target"]
    pick = pd.concat([d[d.cls == "nothing"], on_target.sample(min(3000, len(on_target)), random_state=0)])
    pick = pick.assign(cover=[centre_cover(np.asarray(records["frame"][int(r)])) for r in pick.record.values]).dropna(subset=["cover"])
    pick = pick[["episode", "step", "tank", "cls", "best_distance", "p_fire", "fire", "cover"]]
    pick.to_csv(cache, sep=";", index=False)
    return pick


def share(frame, rng):
    """Share of p_fire >= 0.5 and its sd over a bootstrap of episodes."""
    rows = {e: f.sure.values for e, f in frame.groupby("episode")}
    if not rows:
        return "n 0"
    keys = list(rows)
    boot = [np.concatenate([rows[e] for e in rng.choice(keys, len(keys))]).mean() for _ in range(500)]
    return f"{frame.sure.mean():.3f} +- {np.std(boot):.3f} (n {len(frame)}, mean p_fire {frame.p_fire.mean():.3f})"


def shells_and_reserve(prefix, pick, rng):
    """Shells by what the gun faces and how often the reserve is empty, over every decision of the export."""
    d = decisions(prefix)
    d["shell"] = d.fire * (d.can_fire > 0.5)
    nothing = pick[pick.cls == "nothing"]
    sampling = (d.cls == "nothing").sum() / len(nothing)
    per = d.groupby("episode").agg(shell=("shell", "sum"), tanks=("tank", "nunique"))
    per["nothing"] = d[d.cls == "nothing"].groupby("episode").shell.sum()
    per["shape"] = nothing[nothing.cover >= 0.10].groupby("episode").fire.sum() * sampling
    per = per.fillna(0)
    draws = [rng.choice(len(per), len(per)) for _ in range(500)]

    def of_the_shells(column):
        boot = [per[column].values[i].sum() / per.shell.values[i].sum() for i in draws]
        return f"{per[column].sum() / per.shell.sum():.3f} +- {np.std(boot):.3f}"

    dry = d.shells <= 0
    target = (d.best_angle < 2) & (d.best_distance < 100)
    ran_dry = d.groupby(["episode", "tank"]).shells.min() <= 0
    ready = (d.can_fire > 0.5).sum()
    print(f"  ready decisions: nothing in the field {(d.cls == 'nothing').sum() / ready:.3f},"
          f" of which a shape in the centre {(nothing.cover >= 0.10).sum() * sampling / ready:.3f}")
    print(f"  shells per tank-episode {per.shell.sum() / per.tanks.sum():.1f}: shape in the centre {of_the_shells('shape')}"
          f" ({per['shape'].sum() / per.tanks.sum():.2f} per tank-episode), nothing in the field {of_the_shells('nothing')},"
          f" enemy within 5 deg {d.shell[d.best_angle < 5].sum() / per.shell.sum():.3f}")
    print(f"  reserve: tank-episodes that run dry {ran_dry.mean():.3f}, tank on target under 100 m with an empty reserve"
          f" {(dry & target).sum() / max(target.sum(), 1):.3f} of those decisions")


def main():
    rng = np.random.default_rng(0)
    for prefix in sys.argv[1:]:
        pick = covers(prefix).assign(sure=lambda f: f.p_fire >= 0.5)
        n, target = pick[pick.cls == "nothing"], pick[pick.cls == "on target"]
        print(f"##### {prefix.rsplit('/', 1)[-1]}: episodes {pick.episode.nunique()}, nothing in the field {len(n)}, sure of firing {int(n.sure.sum())}")
        print(f"  known answer, covered share at the median: enemy on target under 100 m {target.cover.median():.3f},"
              f" nothing in the field {n.cover.median():.3f}")
        print(f"  sure of firing, sd over episodes: tank on target {share(target[target.cover >= 0.05], rng)}")
        print(f"                                    shape in the centre (>= 0.10) {share(n[n.cover >= 0.10], rng)}")
        print(f"                                    empty centre (< 0.02) {share(n[n.cover < 0.02], rng)}")
        for lo, hi in COVER:
            m = n[(n.cover >= lo) & (n.cover < hi)]
            print(f"  covered {lo:.2f}-{min(hi, 1):.2f}: n {len(m):>6}  mean p_fire {m.p_fire.mean():.3f}  sure {m.sure.mean():.3f}  shells {int(m.fire.sum())}")
        print(f"  window covered >= 0.10: {(n[n.sure].cover >= 0.1).mean():.2f} of the sure decisions, {(n.cover >= 0.1).mean():.2f} of all")
        band = pd.cut(n.step, STEPS, right=False)
        for covered, label in ((n.cover < 0.02, "empty window"), (n.cover >= 0.1, "covered >= 0.10")):
            t = n[covered].groupby(band[covered], observed=True).agg(n=("sure", "size"), sure=("sure", "mean"))
            print(f"  {label}, sure by step since the start: " + "  ".join(
                f"{k.left}-{k.right if k.right < 1e4 else 'end'}: {r.sure:.3f} ({int(r.n)})" for k, r in t.iterrows()))
        shells_and_reserve(prefix, pick, rng)


if __name__ == "__main__":
    main()
