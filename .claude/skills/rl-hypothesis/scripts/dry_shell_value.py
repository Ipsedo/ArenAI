"""True value of one extra shell under train rules, from probe exports, no new episode.

Premise (checked here): the trigger ignores the reserve. Then a tank given one extra shell
plays exactly as recorded until its first dry decision T (0 shells, nothing in flight, alive);
from there it fires that shell at the first decision its (unmasked) trigger fires.
  first-shot value  F = sum_t P(first fire at t) gamma^(t-T) p_hit(geometry_t) R
  chain             lambda_dry = F / (1 - k q),  q = gamma-weighted hit chance of that shot
                    (each hit refunds k shells, each worth lambda_dry again; valid if k q < 1)
  at the start      lambda_0 = mean over tanks of 1{goes dry} gamma^T lambda_dry
p_hit(angle, distance) is the hit rate of the recorded shots in that bin.
Known answer: the same p_hit model, applied to the recorded shots, must give their hit count.

usage: dry_shell_value.py <save_folder> <k shells per hit> <probe.csv> [...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

GAMMA, MAX_SHELLS = 0.998, 30
save, k = Path(sys.argv[1]), int(sys.argv[2])
sd = float(dict(torch.jit.load(str(save / "return_scaler.pt")).named_buffers())["var"]) ** 0.5
A_BINS = [0, 2, 5, 10, 20, 45, 181]
D_BINS = [0, 50, 100, 150, 250, 2000]

P, S, Rw = [], [], []
for j, path in enumerate(sys.argv[3:]):
    path = Path(path)
    stem = path.parent / path.stem
    p = pd.read_csv(path, sep=";", usecols=["episode", "step", "tank", "shells", "can_fire",
                                            "p_fire", "best_angle", "best_distance", "value",
                                            "value_one_shell_less"])
    s = pd.read_csv(f"{stem}_shots.csv", sep=";")
    r = pd.read_csv(f"{stem}_rewards.csv", sep=";")
    for df in (p, s, r): df["episode"] += 1000 * j
    P.append(p); S.append(s); Rw.append(r)
p, s, r = pd.concat(P), pd.concat(S), pd.concat(Rw)

R = (3 * r.hit + r.kill).sum() / r.hits.sum()
s["h"] = s.group_hits / s.group_size
s["ab"] = pd.cut(s.fire_best_angle, A_BINS, right=False)
s["db"] = pd.cut(s.fire_best_distance, D_BINS, right=False)
model = s.groupby(["ab", "db"], observed=True).h.mean()
overall = s.h.mean()
s["ph"] = [model.get((a, b), overall) for a, b in zip(s.ab, s.db)]
print(f"save {save}, files {len(sys.argv) - 3}, shots {len(s)}, value of a hit R {R:.3f}, k {k}")
print(f"  KNOWN ANSWER hits recorded {s.h.sum():.1f}  vs  p_hit model {s.ph.sum():.1f}")

# pending shells per decision
pend = {}
for (e, i), g in s.groupby(["episode", "tank"]):
    c = np.zeros(int(g.land_step.max()) + 2, int)
    for f, l in zip(g.fire_step, g.land_step): c[f + 1:l + 1] += 1
    pend[(e, i)] = c
done_step = r[r.done > 0].groupby(["episode", "tank"]).step.min()

p["n"] = (p.shells * MAX_SHELLS).round().astype(int)
p["ph"] = [model.get((a, b), overall) for a, b in
           zip(pd.cut(p.best_angle, A_BINS, right=False), pd.cut(p.best_distance, D_BINS, right=False))]

rows = []
for (e, i), g in p.sort_values("step").groupby(["episode", "tank"]):
    c = pend.get((e, i))
    pending = np.array([c[t] if c is not None and t < len(c) else 0 for t in g.step])
    dead = done_step.get((e, i), 10 ** 9)
    alive = g.step.to_numpy() <= dead
    dry = (g.n.to_numpy() == 0) & (pending == 0) & alive
    v0 = (g.value.iloc[0] - g.value_one_shell_less.iloc[0]) * sd
    if not dry.any():
        rows.append({"dry": 0, "T": np.nan, "F": 0.0, "q": 0.0, "price0": v0}); continue
    t0 = int(np.argmax(dry))
    pf, ph = g.p_fire.to_numpy()[t0:], g.ph.to_numpy()[t0:]
    ok = alive[t0:]
    pf, ph = pf[ok], ph[ok]
    survive = np.concatenate([[1.0], np.cumprod(1 - pf)[:-1]])
    disc = GAMMA ** np.arange(len(pf))
    q = float((survive * pf * disc * ph).sum())
    rows.append({"dry": 1, "T": int(g.step.iloc[t0]), "F": q * R, "q": q, "price0": v0})
t = pd.DataFrame(rows)

dry = t[t.dry == 1]
kq = k * dry.q.mean()
lam_dry = dry.F.mean() / (1 - kq) if kq < 1 else np.inf
lam0 = (t.dry * GAMMA ** t["T"].fillna(0) * (t.F / (1 - kq) if kq < 1 else np.inf)).mean()
se_F = dry.F.std(ddof=1) / np.sqrt(len(dry))
print(f"  tanks {len(t)}, going dry and alive {len(dry)} ({len(dry) / len(t):.2f}), "
      f"first dry decision median {dry['T'].median():.0f}")
print(f"  extra shell at the dry moment: hit chance q {dry.q.mean():.3f}, first-shot value "
      f"{dry.F.mean():.4f} (se {se_F:.4f}), k q {kq:.2f}")
print(f"  TRUE value of one shell: at the dry moment {lam_dry:.4f}, at the episode start {lam0:.4f}")
print(f"  CRITIC price of one shell at the episode start {t.price0.mean():.4f}; "
      f"at 1 shell left {((p.value - p.value_one_shell_less) * sd)[p.n == 1].mean():.4f}")
