"""Does the gun turn toward the nearest enemy when the virtual shell sits on its flat floor?

Usage: off_axis_turn.py <name>=<export prefix> [...]   (first = reference)
Rows: living tanks, step >= 10, nearest enemy < 150 m, armed and dry together.
State of the virtual shell at the start of decision t = w R(m) paid at the end of decision t - 1
(reward - hit - kill - received - death on rows where no shell lands, shots export): floor when < -0.9e-3
(nobody in sight, or miss beyond ~32 m), slope otherwise.
Per cell (|yaw| band of the nearest x floor / slope; 22.5-180 = beyond the zoomed field, pooled),
per-episode mean +- se over episodes:
  toward : share of decisions whose mean turret command reduces |yaw| (0.5 = chance)
  rate   : mean commanded rotation toward the nearest, deg / decision (18 * tanh(mu)^3)
  corr   : corr(tanh mu_canon_x, sign yaw); negative = toward
Floor exit: among floor rows at t, share off the floor at t + 10, and with w R(m) > 0 at t + 30.
"""
import sys

import numpy as np
import pandas as pd

FLOOR = -0.9e-3
BANDS = [(0, 5), (5, 22.5), (22.5, 45), (45, 90), (90, 180), (22.5, 180)]


def load(prefix):
    d = pd.read_csv(prefix + ".csv", sep=";",
                    usecols=["episode", "step", "tank", "distance", "yaw", "shells", "mu_canon_x"])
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
    r["virt_3s"] = g.virt.shift(-29).where(g.step.shift(-29) == r.step + 29)
    d = d.merge(r[["episode", "step", "tank", "virt_start", "virt_1s", "virt_3s"]], on=["episode", "step", "tank"])
    d = d[(d.step >= 10) & d.virt_start.notna()].copy()
    d["floor"] = d.virt_start < FLOOR
    a = np.tanh(d.mu_canon_x)
    s = np.sign(d.yaw)
    d["a"], d["s"] = a, s
    d["toward"] = (np.sign(a) == -s).astype(float)
    d["rate"] = -s * 18.0 * a ** 3
    return d


def cell_stats(d):
    rows = {}
    near = d[d.distance < 150]
    for lo, hi in BANDS:
        for name, fl in (("floor", True), ("slope", False)):
            c = near[(near.yaw.abs() >= lo) & (near.yaw.abs() < hi) & (near.floor == fl)]
            per = c.groupby("episode").apply(
                lambda e: pd.Series({"toward": e.toward.mean(), "rate": e.rate.mean(),
                                     "corr": np.corrcoef(e.a, e.s)[0, 1] if len(e) > 20 and e.s.nunique() > 1 else np.nan,
                                     "n": len(e)}), include_groups=False)
            rows[(f"{lo:g}-{hi:g}", name)] = per
    return rows


def exit_stats(d):
    f = d[d.floor]
    one = f[f.virt_1s.notna()].assign(x=lambda e: (e.virt_1s >= FLOOR).astype(float)).groupby("episode").x.mean()
    three = f[f.virt_3s.notna()].assign(x=lambda e: (e.virt_3s > 0).astype(float)).groupby("episode").x.mean()
    share = d.groupby("episode").floor.mean()
    return {"floor share": share, "off floor at 1 s": one, "above 0 at 3 s": three}


def ms(v):
    v = v.dropna()
    return v.mean(), (v.std() / np.sqrt(len(v)) if len(v) > 1 else np.nan), len(v)


def main():
    data = {}
    for arg in sys.argv[1:]:
        name, prefix = arg.split("=", 1)
        data[name] = load(prefix)
    names = list(data)
    cells = {n: cell_stats(data[n]) for n in names}
    exits = {n: exit_stats(data[n]) for n in names}
    for metric in ("toward", "rate", "corr"):
        print(f"\n== {metric} (per-episode mean +- se) ; z = (this - {names[0]}) / se")
        for key in cells[names[0]]:
            line = f"{key[0]:>8} {key[1]:<5}"
            ref = None
            for n in names:
                per = cells[n][key]
                m, se, k = ms(per[metric]) if len(per) else (np.nan, np.nan, 0)
                rows = int(per.n.sum()) if len(per) else 0
                line += f" | {n} {m:+.3f} +- {se:.3f} (n {rows}, ep {k})"
                if ref is None:
                    ref = (m, se)
                else:
                    line += f" z {(m - ref[0]) / np.hypot(se, ref[1]):+.1f}"
            print(line)
    print("\n== floor (per-episode mean +- se)")
    for key in exits[names[0]]:
        line = f"{key:<18}"
        ref = None
        for n in names:
            m, se, k = ms(exits[n][key])
            line += f" | {n} {m:.3f} +- {se:.3f}"
            if ref is None:
                ref = (m, se)
            else:
                line += f" z {(m - ref[0]) / np.hypot(se, ref[1]):+.1f}"
        print(line)
    for n in names:
        d = data[n]
        print(f"{n}: rows {len(d)}, dry share {(d.shells == 0).mean():.2f}, nearest < 150 m {(d.distance < 150).mean():.2f}")


if __name__ == "__main__":
    main()
