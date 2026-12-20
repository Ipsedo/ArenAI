"""Does the critic miss the reserve in its own training targets, or do the targets miss it?

On probe exports (train rules, stochastic policy, the run's own critic values), rebuild the
critic's training target per decision exactly as the liquid PPO trainer does — rewards in return
units (reward / return-scaler sd), cuts at death or truncation, GAE(gamma, lambda) + V — and the
Monte Carlo return (lambda = 1). Residuals target − V and MC − V, in reward units, by reserve:
  - a critic that fits its targets: target − V ≈ 0 at every reserve;
  - targets that carry the shell price but the critic does not: target − V rises with the reserve;
  - targets that miss it (bootstrap on the critic's own low price): target − V flat, MC − V rising.
Known answer: the mean residual over all decisions is ≈ 0 for a fitted critic.

usage: critic_target_residuals.py <save_folder> <gamma> <gae_lambda> <probe.csv> [...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

save, GAMMA, LAM = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
sd = float(dict(torch.jit.load(str(save / "return_scaler.pt")).named_buffers())["var"]) ** 0.5
MAX_SHELLS = 30


def returns(r, v, cut, lam):
    """lambda-return target per step: GAE(gamma, lam) + V; v_next = 0 after a cut."""
    n = len(r)
    adv, acc = np.empty(n), 0.0
    for t in range(n - 1, -1, -1):
        v_next = 0.0 if (cut[t] or t == n - 1) else v[t + 1]
        delta = r[t] + GAMMA * v_next - v[t]
        acc = delta + GAMMA * lam * (0.0 if cut[t] else acc)
        adv[t] = acc
    return adv + v


frames = []
for j, path in enumerate(sys.argv[4:]):
    path = Path(path)
    stem = path.parent / path.stem
    p = pd.read_csv(path, sep=";", usecols=["episode", "step", "tank", "shells", "value"])
    w = pd.read_csv(f"{stem}_rewards.csv", sep=";",
                    usecols=["episode", "step", "tank", "reward", "done", "truncated"])
    d = p.merge(w, on=["episode", "step", "tank"]).sort_values(["episode", "tank", "step"])
    d["episode"] += 1000 * j
    out = []
    for _, g in d.groupby(["episode", "tank"]):
        dead = g.done.to_numpy() > 0
        last = int(np.argmax(dead)) if dead.any() else len(g) - 1
        g = g.iloc[: last + 1].copy()
        cut = (g.done.to_numpy() > 0) | (g.truncated.to_numpy() > 0)
        r, v = g.reward.to_numpy() / sd, g.value.to_numpy()
        g["target"] = (returns(r, v, cut, LAM) - v) * sd
        g["mc"] = (returns(r, v, cut, 1.0) - v) * sd
        out.append(g)
    frames.append(pd.concat(out))

d = pd.concat(frames, ignore_index=True)
d["n"] = (d.shells * MAX_SHELLS).round().astype(int)
d["time"] = pd.cut(d.step, [-1, 30, 100, 200, 10 ** 6], labels=["0-3 s", "3-10 s", "10-20 s", "> 20 s"])
bins = pd.cut(d.n, [-1, 0, 1, 3, 6, 10, 30], labels=["0", "1", "2-3", "4-6", "7-10", "> 10"])

print(f"save {save}, files {len(sys.argv) - 4}, decisions {len(d)}, sd {sd:.3f}, "
      f"gamma {GAMMA}, lambda {LAM}")
print(f"  KNOWN ANSWER mean residual, all decisions: target − V {d.target.mean():+.3f}, "
      f"MC − V {d.mc.mean():+.3f}")


def table(x, label):
    g = x.groupby(bins.loc[x.index], observed=True)
    cells = []
    for k, v in g:
        tk = v.groupby(["episode", "tank"])
        se_t = tk.target.mean().std(ddof=1) / np.sqrt(tk.ngroups)
        se_m = tk.mc.mean().std(ddof=1) / np.sqrt(tk.ngroups)
        cells.append(f"{k}: tgt {v.target.mean():+.3f}±{se_t:.3f} mc {v.mc.mean():+.3f}±{se_m:.3f} (n {len(v)})")
    print(f"  {label}:\n    " + "\n    ".join(cells))


table(d, "by reserve, all times")
for t in ["3-10 s", "10-20 s"]:
    table(d[d.time == t], f"by reserve, {t}")

# slope of the residual on the reserve within time bins (reward units per shell), 1-10 shells
x = d[(d.n >= 1) & (d.n <= 10)]
for col in ["target", "mc"]:
    slopes = [np.polyfit(v.n, v[col], 1)[0] for _, v in x.groupby("time", observed=True) if v.n.nunique() > 2]
    print(f"  slope of {col} − V on the reserve, 1-10 shells, within time bins: "
          + ", ".join(f"{s:+.4f}" for s in slopes) + " per shell")
