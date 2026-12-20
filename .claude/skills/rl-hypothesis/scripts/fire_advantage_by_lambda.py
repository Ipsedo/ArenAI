"""What the trigger learns from, as a function of the credit window (GAE lambda).

On probe exports (train rules, stochastic policy, the save's critic values), recompute the
advantage per decision at several lambdas, as the liquid PPO trainer does (rewards / return-scaler
sd, cut at death or truncation, gamma per decision), and read, among armed decisions in an angle
bin, the fire signal E[A | fired] − E[A | held] in reward units with its se over tank-episodes.
The policy gradient on the fire logit is proportional to that gap times p(1 − p).
Limit (lambda 1): the gap is the Monte Carlo effect of firing there.

usage: fire_advantage_by_lambda.py <save_folder> <gamma> <probe.csv> [...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

save, GAMMA = Path(sys.argv[1]), float(sys.argv[2])
LAMBDAS = [0.95, 0.98, 0.99, 0.995, 1.0]
sd = float(dict(torch.jit.load(str(save / "return_scaler.pt")).named_buffers())["var"]) ** 0.5


def advantages(r, v, cut, lam):
    n = len(r)
    adv, acc = np.empty(n), 0.0
    for t in range(n - 1, -1, -1):
        v_next = 0.0 if (cut[t] or t == n - 1) else v[t + 1]
        acc = r[t] + GAMMA * v_next - v[t] + GAMMA * lam * (0.0 if cut[t] else acc)
        adv[t] = acc
    return adv


frames = []
for j, path in enumerate(sys.argv[3:]):
    path = Path(path)
    stem = path.parent / path.stem
    p = pd.read_csv(path, sep=";", usecols=["episode", "step", "tank", "shells", "can_fire",
                                            "fire", "best_angle", "value"])
    w = pd.read_csv(f"{stem}_rewards.csv", sep=";",
                    usecols=["episode", "step", "tank", "reward", "done", "truncated"])
    d = p.merge(w, on=["episode", "step", "tank"]).sort_values(["episode", "tank", "step"])
    d["episode"] += 1000 * j
    out = []
    for _, g in d.groupby(["episode", "tank"]):
        dead = g.done.to_numpy() > 0
        g = g.iloc[: (int(np.argmax(dead)) if dead.any() else len(g) - 1) + 1].copy()
        cut = (g.done.to_numpy() > 0) | (g.truncated.to_numpy() > 0)
        r, v = g.reward.to_numpy() / sd, g.value.to_numpy()
        for lam in LAMBDAS:
            g[f"A{lam}"] = advantages(r, v, cut, lam) * sd
        out.append(g)
    frames.append(pd.concat(out))
d = pd.concat(frames, ignore_index=True)
armed = d[d.can_fire > 0.5]
print(f"save {save}, files {len(sys.argv) - 3}, armed decisions {len(armed)}, sd {sd:.3f}")

for label, sel in [("enemy < 5 deg", armed.best_angle < 5),
                   ("5-20 deg", (armed.best_angle >= 5) & (armed.best_angle < 20)),
                   ("enemy >= 20 deg", armed.best_angle >= 20)]:
    x = armed[sel]
    cells = []
    for lam in LAMBDAS:
        col = f"A{lam}"
        tk = x.groupby(["episode", "tank"])
        gap_tk = tk.apply(lambda g: g[g.fire > 0.5][col].mean() - g[g.fire < 0.5][col].mean(),
                          include_groups=False).dropna()
        gap = x[x.fire > 0.5][col].mean() - x[x.fire < 0.5][col].mean()
        se = gap_tk.std(ddof=1) / np.sqrt(len(gap_tk))
        cells.append(f"lambda {lam}: gap {gap:+.3f} se {se:.3f} (sd of A {x[col].std():.2f})")
    print(f"  {label} (n {len(x)}, fire share {x.fire.mean():.2f}):\n    " + "\n    ".join(cells))
