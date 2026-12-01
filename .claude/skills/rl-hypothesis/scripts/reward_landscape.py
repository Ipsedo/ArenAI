"""What the reward says per state, read from a probe export (decisions, rewards, shots CSV).

Usage: reward_landscape.py <probe prefix> [--horizon 50] [--gamma 0.998] [--lam 0.95]
<probe prefix> = path without the .csv suffix (e.g. .../probes/save_14_side1000).
"""

import argparse

import numpy as np
import pandas as pd

DIST_EDGES = [0, 50, 100, 200, 400, 1e9]
DIST_NAMES = ["<50", "50-100", "100-200", "200-400", ">400"]
ANGLE_EDGES = [0, 3, 10, 30, 181]
ANGLE_NAMES = ["<3", "3-10", "10-30", ">30"]
MAX_SHELLS = 30


def load(prefix):
    dec = pd.read_csv(prefix + ".csv", sep=";")
    rew = pd.read_csv(prefix + "_rewards.csv", sep=";")
    shots = pd.read_csv(prefix + "_shots.csv", sep=";")
    return dec, rew, shots


def add_returns(rew, horizon, gamma):
    # life = stretch of one tank between two done/truncated flags
    rew = rew.sort_values(["episode", "tank", "step"]).reset_index(drop=True)
    end = (rew["done"] | rew["truncated"]).astype(bool).to_numpy()
    r = rew["reward"].to_numpy()
    new_cluster = (rew["episode"].diff().fillna(1) != 0) | (rew["tank"].diff().fillna(1) != 0)
    new_cluster = new_cluster.to_numpy()
    n = len(r)
    g_disc = np.zeros(n)
    g_pos = np.zeros(n)
    g_neg = np.zeros(n)
    steps_left = np.zeros(n, dtype=int)
    # backward pass, windowed sums through cumulative sums reset at life ends
    acc = 0.0
    left = 0
    for i in range(n - 1, -1, -1):
        last_of_cluster = i == n - 1 or new_cluster[i + 1]
        if end[i] or last_of_cluster:
            acc = 0.0
            left = 0
        acc = r[i] + gamma * acc
        left += 1
        g_disc[i] = acc
        steps_left[i] = left
    pos = np.clip(r, 0, None)
    neg = np.clip(r, None, 0)
    for i in range(n):
        j = min(n, i + min(horizon, steps_left[i]))
        g_pos[i] = pos[i:j].sum()
        g_neg[i] = neg[i:j].sum()
    rew["g_disc"] = g_disc
    rew["g_pos"] = g_pos
    rew["g_neg"] = g_neg
    rew["g_h"] = g_pos + g_neg
    rew["steps_left"] = steps_left
    return rew


def refills(m):
    """Truncated steps the same tank outlives: refills of binaries before the game rule (an all-dry end is the last step)."""
    last = m.groupby(["episode", "tank"])["step"].transform("max")
    return m["truncated"].astype(bool) & ~m["done"].astype(bool) & (m["step"] < last)


def cluster_stat(df, col, n_boot=300, seed=0):
    # mean of col and its bootstrap se over (episode, tank) clusters
    if len(df) == 0:
        return np.nan, np.nan
    grouped = df.groupby(["episode", "tank"])[col].agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(grouped), size=(n_boot, len(grouped)))
    sums = grouped[idx, 0].sum(axis=1)
    counts = grouped[idx, 1].sum(axis=1)
    return grouped[:, 0].sum() / grouped[:, 1].sum(), np.std(sums / counts)


def census(m):
    print("\n## A. reward census (alive tank-decisions)")
    n = len(m)
    r = m["reward"]
    terminal = m["done"].astype(bool)
    emptied = refills(m)
    plain = ~terminal & ~emptied
    rows = {
        "own hit/kill (r>0)": r[plain & (r > 0)],
        "received (r<0, alive)": r[plain & (r < 0)],
        "death step": r[terminal],
        "empty-reserve step": r[emptied],
    }
    total_var = r.var()
    print(f"decisions {n}, nonzero reward share {(r != 0).mean():.4f}, mean r {r.mean():+.5f}")
    print(f"{'term':28s} {'rate/1000':>10s} {'sum/1000':>10s} {'share of E[r^2]':>16s}")
    for name, v in rows.items():
        print(
            f"{name:28s} {1000 * len(v) / n:10.2f} {1000 * v.sum() / n:+10.3f} "
            f"{(v**2).sum() / (r**2).sum():16.3f}"
        )
    print(f"std of r {np.sqrt(total_var):.4f}")


def delays(shots, gamma, lam):
    print("\n## B. fire -> landing delay (decisions) by distance of the on-axis enemy at fire")
    s = shots.copy()
    s["delay"] = s["land_step"] - s["fire_step"]
    s = s[s["delay"] >= 0]
    s["band"] = pd.cut(s["fire_best_distance"], DIST_EDGES, labels=DIST_NAMES, right=False)
    s["aligned"] = s["fire_best_angle"] < 3
    s["credit"] = (gamma * lam) ** s["delay"]
    print(f"{'band':9s} {'shells':>7s} {'share':>6s} {'aligned':>8s} {'hit/shell':>9s} "
          f"{'hit|al':>7s} {'hit|off':>8s} {'delay p50':>9s} {'p90':>5s} {'credit':>7s}")
    for band in DIST_NAMES:
        b = s[s["band"] == band]
        if len(b) == 0:
            continue
        shells = b["group_size"].sum()
        al = b[b["aligned"]]
        off = b[~b["aligned"]]
        print(
            f"{band:9s} {shells:7d} {shells / s['group_size'].sum():6.2f} "
            f"{al['group_size'].sum() / shells:8.2f} {b['group_hits'].sum() / shells:9.3f} "
            f"{al['group_hits'].sum() / max(1, al['group_size'].sum()):7.3f} "
            f"{off['group_hits'].sum() / max(1, off['group_size'].sum()):8.3f} "
            f"{b['delay'].median():9.0f} {b['delay'].quantile(0.9):5.0f} {b['credit'].mean():7.2f}"
        )
    return s


def landscape(m, horizon):
    print(f"\n## C. return over the next {horizon} decisions, armed states "
          "(mean ± se over tank-episodes; own = positive part)")
    armed = m[m["shells"] > 0].copy()
    armed["band"] = pd.cut(armed["best_distance"], DIST_EDGES, labels=DIST_NAMES, right=False)
    armed["ang"] = pd.cut(armed["best_angle"], ANGLE_EDGES, labels=ANGLE_NAMES, right=False)
    print(f"{'band':9s} {'angle':6s} {'n':>7s} {'share':>6s} {'G':>8s} {'se':>6s} {'own':>7s} "
          f"{'suffered':>9s} {'std G':>6s} {'p_fire':>6s}")
    for band in DIST_NAMES:
        for ang in ANGLE_NAMES:
            b = armed[(armed["band"] == band) & (armed["ang"] == ang)]
            if len(b) < 50:
                continue
            g, se = cluster_stat(b, "g_h")
            print(
                f"{band:9s} {ang:6s} {len(b):7d} {len(b) / len(armed):6.3f} {g:+8.3f} {se:6.3f} "
                f"{b['g_pos'].mean():+7.3f} {b['g_neg'].mean():+9.3f} {b['g_h'].std():6.2f} "
                f"{b['p_fire'].mean():6.2f}"
            )
    flat = armed[(armed["best_distance"] >= 100) & (armed["best_angle"] >= 10)]
    close = armed[armed["best_distance"] < 100]
    g_flat, se_flat = cluster_stat(flat, "g_h")
    print(f"armed share on-axis enemy >= 100 m and >= 10 deg off: {len(flat) / len(armed):.3f} "
          f"(G {g_flat:+.3f} ± {se_flat:.3f}); on-axis enemy < 100 m: {len(close) / len(armed):.3f}; "
          f"armed share of decisions {len(armed) / len(m):.3f}")
    return armed


def fire_value(armed, horizon):
    print(f"\n## D. what the reward says of firing: own return over {horizon} decisions, "
          "fire vs hold (can_fire states)")
    can = armed[armed["can_fire"] > 0]
    print(f"{'band':9s} {'angle':6s} {'n fire':>7s} {'n hold':>7s} {'own|fire':>9s} "
          f"{'own|hold':>9s} {'gap':>7s} {'se':>6s} {'d-prime':>8s}")
    for band in DIST_NAMES:
        for ang in ANGLE_NAMES:
            b = can[(can["band"] == band) & (can["ang"] == ang)]
            f, h = b[b["fire"] > 0], b[b["fire"] == 0]
            if len(f) < 30 or len(h) < 30:
                continue
            gf, sf = cluster_stat(f, "g_pos")
            gh, sh = cluster_stat(h, "g_pos")
            pooled = np.sqrt((f["g_pos"].var() + h["g_pos"].var()) / 2)
            print(
                f"{band:9s} {ang:6s} {len(f):7d} {len(h):7d} {gf:+9.3f} {gh:+9.3f} "
                f"{gf - gh:+7.3f} {np.hypot(sf, sh):6.3f} {(gf - gh) / max(pooled, 1e-9):8.3f}"
            )


def shell_price(m, shots_with_bands):
    print("\n## E. shell shadow price and break-even hit probability")
    live = m[m["steps_left"] > 0].copy()
    live["n_shells"] = (live["shells"] * MAX_SHELLS).round().astype(int)
    print(f"{'shells':>6s} {'n':>7s} {'return-to-go':>13s} {'critic V':>9s}")
    for k in sorted(live["n_shells"].unique()):
        b = live[live["n_shells"] == k]
        if len(b) < 200:
            continue
        print(f"{k:6d} {len(b):7d} {b['g_disc'].mean():+13.3f} {b['value'].mean():+9.3f}")
    low = live[(live["n_shells"] >= 1) & (live["n_shells"] <= 12)]
    slope_g = np.polyfit(low["n_shells"], low["g_disc"], 1)[0]
    slope_v = np.polyfit(low["n_shells"], low["value"], 1)[0]
    emptied = m[refills(m)]
    hits = shots_with_bands["group_hits"].sum()
    own = m.loc[(m["reward"] > 0), "reward"].sum()
    r_hit = own / max(1, hits)
    print(f"slope per shell on 1-12 shells: return-to-go {slope_g:+.4f}, critic V {slope_v:+.4f}")
    print(f"empty-reserve steps {len(emptied)}, mean reward there {emptied['reward'].mean():+.3f}")
    print(f"own reward per landed hit (hit + kill share) {r_hit:.3f}")
    for name, price in (("return-to-go", slope_g), ("critic", slope_v)):
        if price <= 0:
            print(f"break-even p* ({name}): shell price <= 0, any shot pays")
            continue
        print(f"break-even p* ({name}): {price / (r_hit + 2 * price):.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix")
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--gamma", type=float, default=0.998)
    parser.add_argument("--lam", type=float, default=0.95)
    args = parser.parse_args()

    dec, rew, shots = load(args.prefix)
    rew = add_returns(rew, args.horizon, args.gamma)
    m = dec.merge(rew, on=["episode", "step", "tank"], how="inner")
    print(f"# {args.prefix}: {len(dec)} decisions, {len(rew)} reward rows, {len(shots)} shot rows")
    census(m)
    s = delays(shots, args.gamma, args.lam)
    armed = landscape(m, args.horizon)
    fire_value(armed, args.horizon)
    shell_price(m, s)


if __name__ == "__main__":
    main()
