"""Operating characteristic of a « frontier opens at plateau » rule on run 565's real learning curve.

Bin played alone (side 250, 565 CSV 0-232 k). Rule: open when beta <= z * se(beta), beta = least-squares
slope of hit/shell over the last m episodes. Reports when it opens, per window m, z and episode noise.
"""
import sys

import numpy as np
import pandas as pd

run = sys.argv[1] if len(sys.argv) > 1 else "outputs/train_565_ppo_liquid"
df = pd.read_csv(f"{run}/metrics.csv", sep=";")
df = df[df["index"] <= 232000]
# episode count at each row: one episode = ep seconds * 10 decisions
episodes = (df["index"].diff().fillna(df["index"].iloc[0]) / (df["ep"] * 10.0)).cumsum().to_numpy()
smooth = df["hit"].rolling(15, center=True, min_periods=1).mean().to_numpy()
# per-episode sd from the detrended CSV hit (mean of 16 episodes per row)
sigma_csv = float((df["hit"].to_numpy() - smooth).std() * 4.0)
nb_episodes = int(episodes[-1])
curve = np.interp(np.arange(nb_episodes), episodes, smooth)
index_of = lambda e: float(np.interp(e, episodes, df["index"].to_numpy())) / 1000.0
print(f"565 side 250: {nb_episodes} episodes to 232 k, per-episode sd from CSV {sigma_csv:.3f}")
for k in (20, 40, 60, 80, 100, 150, 200):
    e = int(np.searchsorted(df["index"].to_numpy(), k * 1000))
    print(f"  {k:3d} k: episode {episodes[e]:5.0f}  hit {smooth[e]:.3f}")


def first_open(x, m, z):
    t = np.arange(m) - (m - 1) / 2.0
    var_t = (t * t).sum()
    for end in range(m, len(x) + 1):
        w = x[end - m:end]
        beta = (t * (w - w.mean())).sum() / var_t
        resid = w - w.mean() - beta * t
        se = np.sqrt((resid * resid).sum() / (m - 2) / var_t)
        if beta <= z * se:
            return end
    return len(x) + 1


rng = np.random.default_rng(0)
print("\nopening index (k): median [p10-p90], share opened before 60 k (hit still rising), never by 232 k; 200 seeds")
for sigma in (sigma_csv, 0.04):
    for m in (32, 64, 128):
        for z in (0.0, 1.0, 2.0):
            opens = np.array([first_open(curve + rng.normal(0, sigma, nb_episodes), m, z) for _ in range(200)])
            never = (opens > nb_episodes).mean()
            k = np.array([index_of(min(o, nb_episodes)) for o in opens])
            print(f"  sd {sigma:.3f} m {m:3d} z {z:.0f}: {np.median(k):5.0f} [{np.percentile(k, 10):3.0f}-{np.percentile(k, 90):3.0f}]"
                  f"  before 60 k {np.mean(k < 60):.2f}  never {never:.2f}")
