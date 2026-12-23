"""Which armed decisions push the fire logit, and which part of the advantage does it?

Input: a probe export (<prefix>.csv decisions with value / p_fire / fire, <prefix>_rewards.csv) and the
save it was played from (return_scaler.pt). The trainer's advantage is rebuilt per tank life:
delta = reward / sd + gamma * V' * (1 - cut) - V, GAE(gamma * lambda), cut at death or truncation,
normalised (mean, std) over the export's live rows. The next value at a truncation is 0 here, the
closing state's value in the trainer.
At ratio 1 the surrogate's derivative on the fire logit z of a row is A * (fire - p_fire); the entropy
bonus's is alpha_fire * (-z) * p_fire * (1 - p_fire). A is linear in delta, hence split into event
rewards (3 hit + kill + received + death), aim help (reward - events) and critic (gamma * V' - V).
Output per angle bin of armed decisions (can_fire, shells > 0): n, mean p_fire, the push per decision
x1000 whole and per part with its se clustered by tank life, the entropy bonus's push, the se of the
whole push with A shuffled inside the bin, the bin's share of the summed push.
Usage: fire_bias_gradient.py <save_folder> <prefix> [--gamma 0.998] [--lam 0.95] [--alpha_fire 0]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PARTS = ["A", "A_ev", "A_aim", "A_critic"]
BINS = [("< 5", 0, 5), ("5-10", 5, 10), ("10-20", 10, 20), (">= 20", 20, 181), ("all armed", 0, 181)]


def discounted(delta, cut, discount):
    out, acc = np.empty(len(delta)), 0.0
    for t in range(len(delta) - 1, -1, -1):
        acc = delta[t] + discount * (0.0 if cut[t] else acc)
        out[t] = acc
    return out


def advantage_parts(d, sd, gamma, lam):
    """Live rows of d with the normalised advantage A and its three parts, on the same scale."""
    lives = []
    for key, g in d.sort_values(["episode", "tank", "step"]).groupby(["episode", "tank"], sort=False):
        dead = g.done.to_numpy() > 0
        g = g.iloc[: (int(np.argmax(dead)) if dead.any() else len(g) - 1) + 1].copy()
        cut = (g.done.to_numpy() > 0) | (g.truncated.to_numpy() > 0)
        cut[-1] = True
        v = g.value.to_numpy()
        v_next = np.where(cut, 0.0, np.append(v[1:], 0.0))
        g["A_ev"] = discounted(g.ev.to_numpy() / sd, cut, gamma * lam)
        g["A_aim"] = discounted((g.reward.to_numpy() - g.ev.to_numpy()) / sd, cut, gamma * lam)
        g["A_critic"] = discounted(gamma * v_next - v, cut, gamma * lam)
        g["life"] = f"{key[0]}_{key[1]}"
        lives.append(g)
    d = pd.concat(lives, ignore_index=True)
    raw = d.A_ev + d.A_aim + d.A_critic
    std = raw.std(ddof=0)
    for part in PARTS[1:]:
        d[part] /= std
    d["A"] = (raw - raw.mean()) / std
    return d


def mean_se(lives, q):
    """Mean of q over rows, se from the sums per tank life."""
    mean = q.mean()
    sums = (q - mean).groupby(lives).sum()
    return mean, np.sqrt((sums**2).sum()) / len(q)


def main(save, prefix, gamma, lam, alpha):
    sd = float(dict(torch.jit.load(str(Path(save) / "return_scaler.pt")).named_buffers())["var"]) ** 0.5
    p = pd.read_csv(prefix + ".csv", sep=";", usecols=["episode", "step", "tank", "shells", "can_fire", "fire",
                                                       "p_fire", "best_angle", "value"])
    r = pd.read_csv(prefix + "_rewards.csv", sep=";")
    r["ev"] = 3 * r.hit + r.kill + r.received + r.death
    d = advantage_parts(p.merge(r, on=["episode", "step", "tank"]), sd, gamma, lam)
    armed = d[(d.can_fire > 0.5) & (d.shells > 0)].copy()
    p_fire = armed.p_fire.clip(1e-6, 1 - 1e-6)
    armed["noise"] = armed.fire - armed.p_fire
    armed["H"] = alpha * -np.log(p_fire / (1 - p_fire)) * p_fire * (1 - p_fire)
    rng = np.random.default_rng(0)
    total = (armed.A * armed.noise).sum()
    print(f"{Path(prefix).name}: live rows {len(d)}, armed {len(armed)}, return sd {sd:.3f}, alpha_fire {alpha:g}")
    print("angle;n;p_fire;whole;events;aim_help;critic;entropy;shuffled_se;share")
    for label, low, high in BINS:
        x = armed[(armed.best_angle >= low) & (armed.best_angle < high)]
        cells = ["{:+.2f}+-{:.2f}".format(*(1e3 * v for v in mean_se(x.life, x[part] * x.noise))) for part in PARTS]
        shuffled = pd.Series(rng.permutation(x.A.to_numpy()), index=x.index) * x.noise
        print(f"{label};{len(x)};{x.p_fire.mean():.3f};" + ";".join(cells)
              + f";{1e3 * x.H.mean():+.3f};{1e3 * mean_se(x.life, shuffled)[1]:.2f};"
              + f"{(x.A * x.noise).sum() / total:+.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("save")
    parser.add_argument("prefix")
    parser.add_argument("--gamma", type=float, default=0.998)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--alpha_fire", type=float, default=0.0)
    args = parser.parse_args()
    main(args.save, args.prefix, args.gamma, args.lam, args.alpha_fire)
