"""Removal test of a cost on the missed shell: the push on the fire logit by aim angle under r' = r - m per miss.

Input: a probe export with exact shot pairing (<prefix>.csv decisions, <prefix>_rewards.csv,
<prefix>_shots.csv with land_step and hit) and the save it was played from (return_scaler.pt).
A miss is a shell of the tank reported landed without a hit; its cost m, in reward units, is charged on the
decision where it lands. The trainer's advantage is rebuilt as in fire_bias_gradient.py and is linear in the
reward: A_m = normalise(raw - m M), M the GAE-discounted count of the tank's misses / return sd. The limit
m = inf is normalise(-M). The critic is the exported one, trained without the cost.
Output: the known answer (m = 0 is fire_bias_gradient's whole push), the mean pay of a hit, then per angle bin
of armed decisions: n, hit per landed shell, the share of the fired shells never reported landed (no cost
charged), and for each m the push per armed decision x1000 with its se clustered by tank life.
With <prefix>.features (the cell's output h, 128): the fire head's exact plain-gradient step under each m, the
move x1000 per unit step of the mean logit on axis (< 5 deg), off axis (>= 20 deg) and of their gap.
Usage: miss_cost_removal.py <save_folder> <prefix> [--m 0.05 0.1 ...] [--max_rows N] [--gamma 0.998] [--lam 0.95]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fire_bias_gradient import discounted, mean_se

H = 128
BINS = [("< 2", 0, 2), ("2-5", 2, 5), ("< 5", 0, 5), ("5-20", 5, 20), (">= 20", 20, 181), ("all armed", 0, 181)]


def raw_parts(d, sd, gamma, lam):
    """Live rows of d with the unnormalised advantage raw and the discounted miss count M, per tank life."""
    lives = []
    for key, g in d.sort_values(["episode", "tank", "step"]).groupby(["episode", "tank"], sort=False):
        dead = g.done.to_numpy() > 0
        g = g.iloc[: (int(np.argmax(dead)) if dead.any() else len(g) - 1) + 1].copy()
        cut = (g.done.to_numpy() > 0) | (g.truncated.to_numpy() > 0)
        cut[-1] = True
        v = g.value.to_numpy()
        v_next = np.where(cut, 0.0, np.append(v[1:], 0.0))
        g["raw"] = discounted(g.reward.to_numpy() / sd + gamma * v_next - v, cut, gamma * lam)
        g["M"] = discounted(g.missed.to_numpy() / sd, cut, gamma * lam)
        g["life"] = f"{key[0]}_{key[1]}"
        lives.append(g)
    return pd.concat(lives, ignore_index=True)


def main(save, prefix, costs, max_rows, gamma, lam):
    sd = float(dict(torch.jit.load(str(Path(save) / "return_scaler.pt")).named_buffers())["var"]) ** 0.5
    p = pd.read_csv(prefix + ".csv", sep=";", nrows=max_rows,
                    usecols=["episode", "step", "tank", "shells", "can_fire", "fire", "p_fire", "best_angle", "value"])
    p["row"] = np.arange(len(p))
    if max_rows:
        p = p[p.episode < p.episode.max()]
    r = pd.read_csv(prefix + "_rewards.csv", sep=";")
    s = pd.read_csv(prefix + "_shots.csv", sep=";")
    s = s[s.episode <= p.episode.max()]
    missed = s[s.hit == 0].groupby(["episode", "tank", "land_step"]).size().rename("missed").reset_index()
    landed = s.groupby(["episode", "tank", "fire_step"]).size().rename("landed").reset_index()
    d = p.merge(r, on=["episode", "step", "tank"])
    d = d.merge(missed.rename(columns={"land_step": "step"}), on=["episode", "step", "tank"], how="left")
    d = d.merge(landed.rename(columns={"fire_step": "step"}), on=["episode", "step", "tank"], how="left")
    d[["missed", "landed"]] = d[["missed", "landed"]].fillna(0)
    d = raw_parts(d, sd, gamma, lam)

    def normalise(x):
        return (x - x.mean()) / x.std(ddof=0)

    advantages = {f"m={m:g}": normalise(d.raw - m * d.M) for m in [0.0] + costs}
    advantages["m=inf"] = normalise(-d.M)
    armed = d[(d.can_fire > 0.5) & (d.shells > 0)].copy()
    armed["noise"] = armed.fire - armed.p_fire
    shots = s.assign(hit=(s.hit > 0).astype(float))
    print(f"{Path(prefix).name}: live rows {len(d)}, armed {len(armed)}, return sd {sd:.3f}, "
          f"pay of a hit {3 * d.hit.sum() / max(d.hits.sum(), 1):.3f}, misses charged {int(d.missed.sum())} "
          f"of {int((s.hit == 0).sum())} reported")
    print("angle;n;hit_per_landed;never_landed;" + ";".join(advantages))
    for label, low, high in BINS:
        x = armed[(armed.best_angle >= low) & (armed.best_angle < high)]
        k = shots[(shots.fire_best_angle >= low) & (shots.fire_best_angle < high)]
        fired = x[x.fire > 0.5]
        cells = ["{:+.2f}+-{:.2f}".format(*(1e3 * v for v in mean_se(x.life, a.loc[x.index] * x.noise)))
                 for a in advantages.values()]
        print(f"{label};{len(x)};{k.hit.mean():.3f};{1 - fired.landed.clip(upper=1).mean():.3f};" + ";".join(cells))
    if max_rows or not Path(prefix + ".features").exists():
        return
    a = np.fromfile(prefix + ".features", dtype=np.float32)
    h = a.reshape(-1, a.size // (int(d.row.max()) + 1))[armed.row.to_numpy(), 3:3 + H].astype(np.float64)
    on, off = (armed.best_angle < 5).to_numpy(), (armed.best_angle >= 20).to_numpy()
    reach_on, reach_off = h @ h[on].mean(0) + 1, h @ h[off].mean(0) + 1
    print("head's step, move x1000 of the mean logit: m;on axis;off axis;gap on - off")
    for name, a_m in advantages.items():
        push = (a_m.loc[armed.index] * armed.noise).to_numpy()
        cells = ["{:+.1f}+-{:.1f}".format(*(1e3 * v for v in mean_se(armed.life, pd.Series(push * reach, index=armed.index))))
                 for reach in (reach_on, reach_off, reach_on - reach_off)]
        print(f"{name};" + ";".join(cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("save")
    parser.add_argument("prefix")
    parser.add_argument("--m", type=float, nargs="*", default=[0.05, 0.1, 0.2, 0.44, 1.0])
    parser.add_argument("--max_rows", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=0.998)
    parser.add_argument("--lam", type=float, default=0.95)
    args = parser.parse_args()
    main(args.save, args.prefix, args.m, args.max_rows, args.gamma, args.lam)
