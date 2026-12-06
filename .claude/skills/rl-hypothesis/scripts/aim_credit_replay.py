"""Credit the aim potential gives the yaw gesture, by distance x bearing band, from a probe export.

Usage: aim_credit_replay.py <probe prefix> [<probe prefix> ...] [--gamma 0.998] [--boot 1000]
<probe prefix> = path without the .csv suffix; the probe must have run with --sightings <prefix>.sightings.
Gesture = |bearing_t| - |bearing_t+1| (rad, > 0 closes) on the visible enemy of smallest |bearing| at t.
Credit = gamma * aim_p_t+1 - aim_p_t on armed decisions (can_fire, shells > 0, step >= 10).
"""

import argparse
import os

import numpy as np
import pandas as pd

DIST_EDGES = [0, 100, 200, 400, 1e9]
DIST_NAMES = ["<100", "100-200", "200-400", ">400"]
BEAR_EDGES = [0, 30, 90, 181]
BEAR_NAMES = ["<30", "30-90", ">90"]
PANORAMA_COLUMNS = 64


def load_sightings(prefix, n_rows):
    raw = np.fromfile(prefix + ".sightings", dtype=np.float32)
    record = raw.size // n_rows
    assert record * n_rows == raw.size, "sightings records do not match the decisions CSV"
    raw = raw.reshape(n_rows, record)
    slots = raw[:, 3 + PANORAMA_COLUMNS:].reshape(n_rows, -1, 3)
    return raw[:, :3].astype(int), slots


def target_rows(dec, slots):
    bearing, distance, visible = slots[..., 0], slots[..., 1], slots[..., 2] > 0.5
    filled = (distance >= 0).sum(axis=1)
    score = np.where(visible, np.abs(bearing), np.inf)
    best = score.argmin(axis=1)
    has_target = np.isfinite(score.min(axis=1))
    out = dec[["episode", "step", "tank", "can_fire", "shells", "aim_p"]].copy()
    out["filled"] = filled
    out["slot"] = np.where(has_target, best, -1)
    out["bearing"] = np.abs(bearing[np.arange(len(best)), best])
    out["target_distance"] = distance[np.arange(len(best)), best]
    out["row"] = np.arange(len(out))
    return out, np.abs(bearing)


def transitions(prefix, gamma):
    dec = pd.read_csv(prefix + ".csv", sep=";")
    rew = pd.read_csv(prefix + "_rewards.csv", sep=";")
    header, slots = load_sightings(prefix, len(dec))
    assert (header == dec[["episode", "step", "tank"]].to_numpy()).all(), "row order differs"
    t, abs_bearing = target_rows(dec, slots)
    nxt = t[["episode", "step", "tank", "filled", "aim_p", "row"]].copy()
    nxt["step"] -= 1
    m = t.merge(nxt, on=["episode", "step", "tank"], suffixes=("", "_next"))
    m = m.merge(rew[["episode", "step", "tank", "done", "truncated"]],
                on=["episode", "step", "tank"])
    m = m[(m["done"] == 0) & (m["truncated"] == 0) & (m["slot"] >= 0)
          & (m["filled"] == m["filled_next"])
          & (m["can_fire"] > 0.5) & (m["shells"] > 0) & (m["step"] >= 10)]
    m = m.assign(
        gesture=m["bearing"].to_numpy() - abs_bearing[m["row_next"].to_numpy(), m["slot"].to_numpy()],
        credit=gamma * m["aim_p_next"] - m["aim_p"],
        bearing_deg=np.degrees(m["bearing"]))
    m["dist_band"] = pd.cut(m["target_distance"], DIST_EDGES, labels=DIST_NAMES, right=False)
    m["bear_band"] = pd.cut(m["bearing_deg"], BEAR_EDGES, labels=BEAR_NAMES, right=False)
    m["episode"] = m["episode"].astype(str) + "@" + os.path.basename(prefix)
    return m


def corr(df):
    if len(df) < 3 or df["gesture"].std() == 0 or df["credit"].std() == 0:
        return np.nan
    return np.corrcoef(df["gesture"], df["credit"])[0, 1]


def boot_corr(df, n_boot, seed=0):
    # bootstrap over (episode, tank) clusters
    x, y = df["gesture"], df["credit"]
    stats = pd.DataFrame({"episode": df["episode"], "tank": df["tank"], "n": 1, "x": x, "y": y,
                          "xx": x * x, "yy": y * y, "xy": x * y})
    s = stats.groupby(["episode", "tank"]).sum().to_numpy()
    if len(s) < 2:
        return np.nan
    rng = np.random.default_rng(seed)
    t = s[rng.integers(0, len(s), size=(n_boot, len(s)))].sum(axis=1)
    n, sx, sy, sxx, syy, sxy = t.T
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (n * sxy - sx * sy) / np.sqrt((n * sxx - sx ** 2) * (n * syy - sy ** 2))
    return np.nanstd(r)


def slope(df):
    # credit per degree of yaw closed
    x = np.degrees(df["gesture"].to_numpy())
    if len(x) < 3 or x.std() == 0:
        return np.nan
    return np.polyfit(x, df["credit"].to_numpy(), 1)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prefixes", nargs="+")
    parser.add_argument("--gamma", type=float, default=0.998)
    parser.add_argument("--boot", type=int, default=1000)
    args = parser.parse_args()
    m = pd.concat([transitions(p, args.gamma) for p in args.prefixes])
    print(f"armed transitions with a visible target: {len(m)}, "
          f"tank-episodes {m.groupby(['episode', 'tank']).ngroups}")
    print("dist     bearing      n    rho    se   credit/deg  aim_p mean")
    for d in DIST_NAMES:
        for b in BEAR_NAMES:
            df = m[(m["dist_band"] == d) & (m["bear_band"] == b)]
            print(f"{d:8} {b:8} {len(df):6d} {corr(df):6.3f} {boot_corr(df, args.boot):5.3f} "
                  f"{slope(df):11.2e} {df['aim_p'].mean():8.4f}")


if __name__ == "__main__":
    main()
