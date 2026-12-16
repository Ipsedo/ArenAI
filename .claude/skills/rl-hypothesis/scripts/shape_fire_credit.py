"""What credit does the decision to fire receive with a decor shape, nothing or a tank in the gun's view?

Usage: shape_fire_credit.py <save folder> <probe prefix> ... [--gamma 0.998] [--lam 0.95] [--rollout 9600]
Needs <prefix>.csv (value), <prefix>_rewards.csv and <prefix>_centre.csv (centre_shape_fire.py) of a sampled
probe; <save>/return_scaler.pt. Under 1 min for the exports of run 570. Several prefixes are also read pooled.

Cells, ready decisions only (the trigger is masked elsewhere): `shape` = nothing in the field and the centre
covered at 0.10 or more, `empty` = nothing in the field and the centre covered under 0.02 (both on the sampled
frames of <prefix>_centre.csv), `tank` = the gun within 2 deg of an enemy under 100 m (every decision).
u = fire - p_fire is the gradient of the trigger's log-probability on its logit. Per cell, the slope on u
(fire against hold), sd over a bootstrap of episodes, of:
  adv : the trainer's advantage, GAE_lam(r / sigma_R, critic) centred and divided by its sd over the export
  A10 : the same over 10 decisions only, sum_{l<10} gamma^l delta_{t+l} (rewards of 1 s and the critic 1 s later)
  G   : sum_l gamma^l r_{t+l} / sigma_R to the end of the life, critic-free, same unit
Then what a rollout of `--rollout` decisions holds: the cell's decisions and shells, the slope's t on that count,
and the push on the trigger's logit, sum of u * adv (the policy gradient of the cell before the features).
Known answers first: the shells counted are the `fired` of the rewards file; firing with a tank on target is
paid (adv slope > 0 beyond 3 sd); u shuffled inside a cell reads a slope within 2 sd of 0.

With <prefix>.features (probe --features), the step of the trigger's own layer, a linear map of the 128 inputs of
the action heads: its policy gradient at ratio 1 is mean_i adv_i u_i (phi_i, 1) over the ready decisions, and the
change it makes to the trigger's logit at a decision j is its product with (phi_j, 1). Printed: that change on
the mean decision of each cell, split by the cell the gradient comes from, sd over a bootstrap of episodes, in
units of the change the whole gradient makes with a tank on target. Known answer: the logit rebuilt from the
features and <save>/actor.pt gives the exported p_fire. Scope: the plain gradient of the last layer only.
"""
import os
import argparse

import numpy as np
import pandas as pd

from centre_shape_fire import decisions
from reward_root_batch import backward_sum

CELLS = ("shape", "empty", "tank")
TERMS = ("adv", "A10", "G")
SHORT = 10


def advantages(d, sigma, gamma, lam):
    """Adds the trainer's advantage, its 10-decision part and the critic-free return, in sd of the advantage."""
    d = d.sort_values(["episode", "tank", "step"]).reset_index(drop=True)
    nxt = d.groupby(["episode", "tank"]).shift(-1)
    cut = ((d.done > 0) | (d.truncated > 0)).values
    gap = (nxt.step.isna() | (nxt.step != d.step + 1)).values
    end = cut | gap
    r = d.reward.fillna(0).values / sigma
    delta = r + gamma * np.where(cut, 0.0, nxt.value.fillna(0).values) - d.value.values
    delta[gap & ~cut] = 0.0
    gae = backward_sum(delta, gamma * lam, end)
    life = pd.Series(delta).groupby(np.concatenate([[0], np.cumsum(end[:-1])]))
    short = sum(gamma ** k * life.shift(-k).fillna(0).values for k in range(SHORT))
    sd = gae.std()
    return d.assign(adv=(gae - gae.mean()) / sd, A10=short / sd, G=backward_sum(r, gamma, end) / sd,
                    u=d.fire - d.p_fire, open_end=gap & ~cut)


def slope(u, x):
    """Least-squares slope of x on u: the gap between firing and holding."""
    uc = u - u.mean()
    return (uc * (x - x.mean())).sum() / max((uc ** 2).sum(), 1e-12)


def bootstrap(frame, statistic, rng, draws=300):
    """sd of a statistic of the frame over a bootstrap of its episodes."""
    parts = [f for _, f in frame.groupby("episode")]
    out = [statistic(pd.concat([parts[i] for i in rng.integers(0, len(parts), len(parts))])) for _ in range(draws)]
    return float(np.nanstd(out))


def read(prefix, sigma, gamma, lam):
    """The three cells of one export; each row weighs `weight` decisions of the `total` of its export."""
    rewards = pd.read_csv(prefix + "_rewards.csv", sep=";")
    values = pd.read_csv(prefix + ".csv", sep=";", usecols=["episode", "step", "tank", "value"])
    d = decisions(prefix).merge(values, on=["episode", "step", "tank"]).merge(rewards, on=["episode", "step", "tank"])
    d = advantages(d, sigma, gamma, lam)
    name = prefix.rsplit("/", 1)[-1]
    total = len(d)
    d = d[~d.open_end & (d.can_fire > 0.5)].assign(episode=lambda f: name + "/" + f.episode.astype(str), total=total)
    fired = int(rewards.fired.sum()) if "fired" in rewards else "absent"
    print(f"  {name}: episodes {d.episode.nunique()}, decisions {total}, shells {int(d.fire.sum())} (rewards file {fired})")
    centre = pd.read_csv(prefix + "_centre.csv", sep=";", usecols=["episode", "step", "tank", "cls", "cover"])
    centre = centre[centre.cls == "nothing"].assign(episode=lambda f: name + "/" + f.episode.astype(str))
    nothing = centre.merge(d, on=["episode", "step", "tank"])
    nothing = nothing.assign(weight=(d.cls == "nothing").sum() / max(len(nothing), 1))
    return {"shape": nothing[nothing.cover >= 0.10], "empty": nothing[nothing.cover < 0.02],
            "tank": d[d.cls == "on target"].assign(weight=1.0)}, d


def report(label, cell, rollout, rng):
    print(f"##### {label}")
    for name in CELLS:
        f = cell[name]
        placebo = lambda g: slope(rng.permutation(g.u.values), g.adv.values)
        print(f"  known answer, u shuffled in `{name}`: adv slope {placebo(f):+.3f} +- {bootstrap(f, placebo, rng):.3f}")
    print(f"  {'cell':<6} {'n':>6} {'shells':>6} {'p_fire':>6} | " + " | ".join(f"{t + ' fire - hold':>26}" for t in TERMS)
          + f" | per {rollout} decisions: {'n':>6} {'shells':>6} {'t':>6} {'sum u adv':>16}")
    for name in CELLS:
        f = cell[name]
        per = rollout * f.weight / f.total
        out, t_rollout = [], 0.0
        for t in TERMS:
            b, sd = slope(f.u.values, f[t].values), bootstrap(f, lambda g, t=t: slope(g.u.values, g[t].values), rng)
            out.append(f"{b:+8.3f} +- {sd:.3f} ({b / sd:+5.1f} sd)")
            if t == "adv":
                t_rollout = b / sd * np.sqrt(per.sum() / len(f) / f.episode.str.split("/").str[0].nunique())
        exports = f.episode.str.split("/").str[0].nunique()
        push = lambda g: (g.u * g.adv * rollout * g.weight / g.total).sum() / exports
        print(f"  {name:<6} {len(f):>6} {int(f.fire.sum()):>6} {f.p_fire.mean():>6.3f} | " + " | ".join(out)
              + f" | {'':<22} {per.sum() / exports:>6.1f} {(f.fire * per).sum() / exports:>6.2f} {t_rollout:>+6.2f}"
              f" {push(f):>+8.3f} +- {bootstrap(f, push, rng):.3f}")
    both = pd.concat([cell["shape"].assign(c=1), cell["empty"].assign(c=0)])
    gap = lambda g: slope(g.u[g.c == 1].values, g.adv[g.c == 1].values) - slope(g.u[g.c == 0].values, g.adv[g.c == 0].values)
    print(f"  adv slope, shape - empty: {gap(both):+.3f} +- {bootstrap(both, gap, rng):.3f}")


def head_step(prefix, save, cell, d, rng):
    """Change of the trigger's logit on each cell's mean decision under one gradient step, by source cell."""
    import torch
    keys = pd.read_csv(prefix + ".csv", sep=";", usecols=["episode", "step", "tank"])
    phi = np.fromfile(prefix + ".features", dtype=np.float32).reshape(len(keys), -1)[:, 3:131].astype(np.float64)
    name = prefix.rsplit("/", 1)[-1]
    keys = keys.assign(row=np.arange(len(keys)), episode=name + "/" + keys.episode.astype(str))
    d = d.merge(keys, on=["episode", "step", "tank"])
    weights = dict(torch.jit.load(f"{save}/actor.pt", map_location="cpu").named_parameters())
    w, bias = weights["discrete.0.weight"].detach().numpy().astype(np.float64), weights["discrete.0.bias"].detach().numpy()
    rebuilt = 1 / (1 + np.exp(-(phi[d.row.values] @ w.T + bias)))
    error = np.abs(rebuilt - d.p_fire.values[:, None]).max(0)
    print(f"  known answer, p_fire rebuilt from the features: largest gap {error.min():.5f} (output {error.argmin()})")
    source = pd.Series("other", index=pd.MultiIndex.from_frame(d[["episode", "step", "tank"]]))
    for label in CELLS:
        source.loc[pd.MultiIndex.from_frame(cell[label][["episode", "step", "tank"]])] = label
    d = d.assign(source=source.values, g=d.adv * d.u)
    centre = {label: phi[d.row[d.source == label].values].mean(0) for label in CELLS}
    sources = CELLS + ("other",)
    for label in CELLS:
        d["k_" + label] = phi[d.row.values] @ centre[label] + 1.0
    unit = abs((d.g * d.k_tank).sum())
    print(f"  logit change on the mean decision of a cell (rows) by the cell the gradient comes from (columns),"
          f" unit = the whole change with a tank on target; ready decisions {len(d)}")
    print(f"  {'on':<6} | " + " | ".join(f"{'from ' + s:>18}" for s in sources) + f" | {'whole':>18}")
    for label in CELLS:
        out = []
        for s in sources + (None,):
            stat = lambda f, s=s: (f.g * f["k_" + label])[(f.source == s) if s else slice(None)].sum() / unit
            out.append(f"{stat(d):+7.3f} +- {bootstrap(d, stat, rng, 200):.3f}")
        print(f"  {label:<6} | " + " | ".join(f"{o:>18}" for o in out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("save")
    ap.add_argument("prefixes", nargs="+")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--rollout", type=int, default=9600)
    args = ap.parse_args()
    import torch
    sigma = float(dict(torch.jit.load(f"{args.save}/return_scaler.pt").named_buffers())["var"]) ** 0.5
    rng = np.random.default_rng(0)
    print(f"sigma_R {sigma:.3f}")
    cells, ready = zip(*(read(prefix, sigma, args.gamma, args.lam) for prefix in args.prefixes))
    for prefix, cell, d in zip(args.prefixes, cells, ready):
        report(prefix.rsplit("/", 1)[-1], cell, args.rollout, rng)
        if os.path.exists(prefix + ".features"):
            head_step(prefix, args.save, cell, d, rng)
    if len(cells) > 1:
        report("pooled", {name: pd.concat([cell[name] for cell in cells]) for name in CELLS}, args.rollout, rng)


if __name__ == "__main__":
    main()
