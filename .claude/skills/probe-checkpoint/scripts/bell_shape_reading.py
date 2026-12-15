"""Where does the gun sit on the virtual shell's bell, does it climb it, and does the trigger follow it?

Usage: bell_shape_reading.py <name>=<export prefix> [...]   (first = reference, e.g. the untrained save)
The virtual shell pays w R(m) at every decision, R(m) = exp(-m^2 / 2 s1^2) - c (1 - exp(-m^2 / 2 s2^2)),
s1 = 2 m, c = 0.1, s2 = 15 m, w = 0.01, m the miss of a shell fired now at the best-laid enemy in sight.
m at the start of decision t is recovered from the reward of decision t - 1
(reward - hit - kill - received - death on rows where no shell lands, shots export) by inverting R.
Rows: living tanks, step >= 10, armed and dry together unless said. Per-episode mean +- se.
Bands of m (m): top 0-1, shoulder 1-3, foot 3-6, well 6-32, floor >= 32 or nobody in sight.
  share      : share of decisions in the band
  inward 1 s : band at t => a closer band at t + 1 s
  outward 1 s: band at t => a farther band at t + 1 s
  p_fire     : mean fire probability on armed decisions (can_fire, shells > 0) of the band
  p > 0.5    : share of those decisions the deterministic game agent would fire on
Peak: among decisions under 3 m, the share under 1 m and the median m.
Landed shells: mean bell pay per shot fired (the same rest on landing rows, virtual term of at most
0.01 included) and share of landing decisions paid below zero.
"""
import sys

import numpy as np
import pandas as pd

W, S1, C, S2 = 0.01, 2.0, 0.1, 15.0
EDGES = [0.0, 1.0, 3.0, 6.0, 32.0, np.inf]
NAMES = ["top 0-1", "shoulder 1-3", "foot 3-6", "well 6-32", "floor"]
GRID = np.linspace(0.0, 200.0, 200001)
R_GRID = np.exp(-GRID ** 2 / (2 * S1 ** 2)) - C * (1 - np.exp(-GRID ** 2 / (2 * S2 ** 2)))


def miss_of(virt):
    r = np.clip(virt / W, R_GRID[-1], 1.0)
    return np.interp(r, R_GRID[::-1], GRID[::-1])


def load(prefix):
    d = pd.read_csv(prefix + ".csv", sep=";", usecols=["episode", "step", "tank", "can_fire", "shells", "p_fire"])
    r = pd.read_csv(prefix + "_rewards.csv", sep=";")
    s = pd.read_csv(prefix + "_shots.csv", sep=";", usecols=["episode", "tank", "land_step"]).drop_duplicates()
    r = r.merge(s.assign(landing=True), how="left", left_on=["episode", "tank", "step"], right_on=["episode", "tank", "land_step"])
    r["landing"] = r.landing.notna()
    r["rest"] = r.reward - r.hit - r.kill - r.received - r.death
    r["virt"] = r.rest.where(~r.landing & r.rest.between(-0.00101, 0.01001))
    r = r.sort_values(["episode", "tank", "step"])
    g = r.groupby(["episode", "tank"])
    r["virt_start"] = g.virt.shift(1).where(g.step.shift(1) == r.step - 1)
    r["virt_1s"] = g.virt.shift(-9).where(g.step.shift(-9) == r.step + 9)
    d = d.merge(r[["episode", "step", "tank", "virt_start", "virt_1s"]], on=["episode", "step", "tank"])
    d = d[(d.step >= 10) & d.virt_start.notna()].copy()
    d["m"] = miss_of(d.virt_start.to_numpy())
    d["band"] = np.digitize(d.m, EDGES[1:-1])
    d["band_1s"] = np.where(d.virt_1s.notna(), np.digitize(miss_of(d.virt_1s.fillna(0).to_numpy()), EDGES[1:-1]), -1)
    d["armed"] = (d.can_fire > 0) & (d.shells > 0)
    landed = r[r.landing]
    shots = pd.DataFrame({"pay": landed.groupby("episode").rest.sum() / r.groupby("episode").fired.sum().clip(lower=1),
                          "below zero": landed.assign(x=(landed.rest < 0).astype(float)).groupby("episode").x.mean()})
    return d, shots


def ms(v):
    v = v.dropna()
    return (v.mean(), v.std() / np.sqrt(len(v))) if len(v) > 1 else (np.nan, np.nan)


def metrics(d):
    out = {}
    total = d.groupby("episode").size()
    for b, name in enumerate(NAMES):
        c = d[d.band == b]
        f = c[c.band_1s >= 0]
        a = c[c.armed]
        out[name] = {
            "share": (c.groupby("episode").size() / total).reindex(total.index).fillna(0),
            "inward 1 s": f.assign(x=(f.band_1s < b).astype(float)).groupby("episode").x.mean(),
            "outward 1 s": f.assign(x=(f.band_1s > b).astype(float)).groupby("episode").x.mean(),
            "p_fire": a.groupby("episode").p_fire.mean(),
            "p > 0.5": a.assign(x=(a.p_fire > 0.5).astype(float)).groupby("episode").x.mean(),
            "n": len(c), "n armed": len(a),
        }
    peak = d[d.m < 3]
    out["peak"] = {"under 1 m": peak.assign(x=(peak.m < 1).astype(float)).groupby("episode").x.mean(),
                   "median m": peak.groupby("episode").m.median()}
    return out


def main():
    data, shots = {}, {}
    for arg in sys.argv[1:]:
        name, prefix = arg.split("=", 1)
        d, s = load(prefix)
        data[name], shots[name] = metrics(d), s
    names = list(data)
    for metric in ("share", "inward 1 s", "outward 1 s", "p_fire", "p > 0.5"):
        print(f"\n== {metric} (per-episode mean +- se) ; z = (this - {names[0]}) / se")
        for band in NAMES:
            line, ref = f"{band:<13}", None
            for n in names:
                m, se = ms(data[n][band][metric])
                count = data[n][band]["n armed" if metric.startswith("p") else "n"]
                line += f" | {n} {m:.3f} +- {se:.3f} (n {count})"
                if ref is None:
                    ref = (m, se)
                else:
                    line += f" z {(m - ref[0]) / np.hypot(se, ref[1]):+.1f}"
            print(line)
    print("\n== peak (decisions under 3 m) and landed shells (per-episode mean +- se)")
    rows = [("under 1 m", lambda n: data[n]["peak"]["under 1 m"]), ("median m", lambda n: data[n]["peak"]["median m"]),
            ("bell pay per shot", lambda n: shots[n]["pay"]), ("landings below zero", lambda n: shots[n]["below zero"])]
    for label, get in rows:
        line, ref = f"{label:<20}", None
        for n in names:
            m, se = ms(get(n))
            line += f" | {n} {m:.3f} +- {se:.3f}"
            if ref is None:
                ref = (m, se)
            else:
                line += f" z {(m - ref[0]) / np.hypot(se, ref[1]):+.1f}"
        print(line)


if __name__ == "__main__":
    main()
