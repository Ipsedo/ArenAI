"""The turret head's own step: which decisions turn the gun toward the nearest enemy, in view and off view.

The turret-yaw mean of the liquid actor is linear on the cell's output h (128): mu = w . h + b before tanh, the
command tanh(mu + sigma * eps). At ratio 1 the surrogate's derivative on mu of a row is A * eps / sigma, so one
plain-gradient step of the head moves mu of row j by the mean over rows i of A_i * eps_i / sigma_i * (h_i . h_j + 1).
Input: pairs <save_folder>=<probe prefix>, exports with --features (rows: episode, step, tank, h, camera
encoding) and <prefix>_rewards.csv. Rows with a living nearest enemy (distance > 0), binned by the gun's yaw off
it: near axis < 5 deg, in view 5-30, off view >= 30. s = -sign(yaw) is the command's sign toward the enemy.
Target of a bin: its side gap, the mean of mu over its rows with s = +1 minus the mean over those with s = -1,
what the command follows of the enemy's side. The mean of s * mu is not the target: with more enemies on one
side it moves with the part of h common to every row.
Output per pair:
- known answers: max |w . h + b - mu_canon_x|; sd of eps; corr of s * eps with the yaw error's drop two decisions
  later; the step under an advantage that pays the noise toward the enemy (s * eps standardised), which must widen
  both gaps; the step under the trainer's advantage shuffled over the rows, 20 draws, as z scores;
- the step under the trainer's advantage (fire_bias_gradient.py) and its three parts: move x1000 of each target per
  unit step, split by the bin of the rows whose push it is, se clustered by tank life;
- the side gap of h per bin (norm, the same with the sides shuffled, cosine with the near-axis gap);
- the entropy bonus's step (d entropy / d mu = -2 tanh(u), the alpha of continuous_alphas.pt).
Then the same, the sides of one save pooled (mean of the pairs, se in quadrature).
Usage: turret_head_step.py <save_folder>=<prefix> [<save_folder>=<prefix> ...]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fire_bias_gradient import advantage_parts, mean_se

H = 128
GAMMA, LAM = 0.998, 0.95
SOURCES = [("near axis < 5", 0, 5), ("in view 5-30", 5, 30), ("off view >= 30", 30, 181), ("all rows", -1, 181)]
TARGETS = [("in view", 5, 30), ("off view", 30, 181)]
ADVANTAGES = [("as trained", "A"), ("own and taken hits, kills, death", "A_ev"), ("aim help", "A_aim"),
              ("critic", "A_critic")]
NB_SHUFFLES = 20


def turret_head(save, h, mu):
    """The row of the mu head that rebuilds the exported turret-yaw mean, and its error."""
    params = dict(torch.jit.load(str(Path(save) / "actor.pt"), map_location="cpu").named_parameters())
    w, b = params["mu.weight"].detach().numpy().astype(np.float64), params["mu.bias"].detach().numpy()
    errors = [np.abs(h @ w[k] + b[k] - mu).max() for k in range(len(b))]
    return int(np.argmin(errors)), float(min(errors))


def turret_alpha(save):
    """Entropy coefficient of the turret-yaw action, None when the save does not show one per action."""
    tensors = torch.jit.load(str(Path(save) / "continuous_alphas.pt"), map_location="cpu")
    values = [t.detach().flatten() for _, t in list(tensors.named_parameters()) + list(tensors.named_buffers())]
    values = [v for v in values if v.numel() == 4]
    return float(values[0].exp()[2]) if len(values) == 1 else None


def rows_with_advantage(save, prefix):
    sd = float(dict(torch.jit.load(str(Path(save) / "return_scaler.pt")).named_buffers())["var"]) ** 0.5
    p = pd.read_csv(prefix + ".csv", sep=";", usecols=["episode", "step", "tank", "value", "yaw", "distance",
                                                       "mu_canon_x", "sigma_canon_x", "act_canon_x"])
    a = np.fromfile(prefix + ".features", dtype=np.float32)
    a = a.reshape(len(p), a.size // len(p))
    assert (a[:, 0] == p.episode.values).all() and (a[:, 1] == p.step.values).all() and (a[:, 2] == p.tank.values).all()
    p["row"] = np.arange(len(p))
    r = pd.read_csv(prefix + "_rewards.csv", sep=";")
    r["ev"] = 3 * r.hit + r.kill + r.received + r.death
    d = advantage_parts(p.merge(r, on=["episode", "step", "tank"]), sd, GAMMA, LAM)
    return d, a[d.row.to_numpy(), 3:3 + H].astype(np.float64)


def yaw_drop_corr(d, toward):
    """corr of the noise toward the enemy with the yaw error now minus two decisions later, inside a tank life."""
    later = d.groupby("life").yaw.shift(-2).abs()
    keep = later.notna() & (d.distance > 0)
    return float(np.corrcoef(toward[keep], (d.yaw.abs() - later)[keep])[0, 1])


def step_moves(d, h, weight, targets):
    """Per source bin and target: (mean, se) x1000 of the target's move under the per-row derivative `weight`."""
    out = {}
    for label, low, high in SOURCES:
        sel = ((d.ay >= low) & (d.ay < high) & ((d.distance > 0) | (low < 0))).to_numpy()
        for name, (direction, offset) in targets.items():
            q = pd.Series(np.where(sel, weight * (h @ direction + offset), 0.0), index=d.index)
            out[label, name] = tuple(1e3 * v for v in mean_se(d.life, q))
    return out


def read_pair(save, prefix):
    d, h = rows_with_advantage(save, prefix)
    mu, sigma = d.mu_canon_x.to_numpy(), d.sigma_canon_x.to_numpy()
    head, error = turret_head(save, h, mu)
    u = np.arctanh(np.clip(d.act_canon_x.to_numpy(), -0.999999, 0.999999))
    eps = (u - mu) / sigma
    seen = (d.distance > 0).to_numpy()
    s = np.where(seen, -np.sign(d.yaw.to_numpy()), 0.0)
    d["ay"] = d.yaw.abs()
    targets, sizes = {}, {}
    for name, low, high in TARGETS:
        sel = seen & (d.ay >= low).to_numpy() & (d.ay < high).to_numpy()
        targets[name] = (h[sel & (s > 0)].mean(0) - h[sel & (s < 0)].mean(0), 0.0)
        sizes[name] = (int(sel.sum()), float(s[sel].mean()), float(mu[sel & (s > 0)].mean() - mu[sel & (s < 0)].mean()))
    toward = s * eps
    paying = (toward - toward.mean()) / toward.std()
    rng = np.random.default_rng(0)
    shuffled = []
    for _ in range(NB_SHUFFLES):
        moves = step_moves(d, h, rng.permutation(d.A.to_numpy()) * eps / sigma, targets)
        shuffled.append([moves["all rows", name][0] / moves["all rows", name][1] for name in targets])
    result = {"paying": step_moves(d, h, paying * eps / sigma, targets)}
    for label, column in ADVANTAGES:
        result[label] = step_moves(d, h, d[column].to_numpy() * eps / sigma, targets)
    alpha = turret_alpha(save)
    if alpha is not None:
        result["entropy bonus"] = step_moves(d, h, alpha * -2 * np.tanh(u), targets)
    print(f"\n{Path(save).name} {Path(prefix).name}: live rows {len(d)}; " + "; ".join(
        f"{name}: n {n}, mean s {side:+.3f}, side gap of mu {gap:+.4f}" for name, (n, side, gap) in sizes.items()))
    print(f"  known answers: mu head row {head}, max |w . h + b - mu| {error:.1e}; sd of eps {eps.std():.3f}; "
          f"corr(noise toward, yaw error's drop 2 decisions later) {yaw_drop_corr(d, toward):+.3f}; "
          f"alpha {alpha if alpha is None else format(alpha, '.2e')}")
    near = seen & (d.ay < 5).to_numpy()
    gap_near = h[near & (s > 0)].mean(0) - h[near & (s < 0)].mean(0)
    cells = [f"near axis |gap| {np.linalg.norm(gap_near):.3f}"]
    for name, low, high in TARGETS:
        sel = seen & (d.ay >= low).to_numpy() & (d.ay < high).to_numpy()
        mixed = rng.permutation(s[sel])
        floor = np.linalg.norm(h[sel][mixed > 0].mean(0) - h[sel][mixed < 0].mean(0))
        gap = targets[name][0]
        cells.append(f"{name} |gap| {np.linalg.norm(gap):.3f} (sides shuffled {floor:.3f}), cos with the near-axis "
                     f"gap {gap @ gap_near / np.linalg.norm(gap) / np.linalg.norm(gap_near):+.3f}")
    print("  side gap of h: " + "; ".join(cells))
    z = np.abs(np.array(shuffled))
    print(f"  shuffled advantage, {NB_SHUFFLES} draws, all rows: |z| beyond 2 on the in-view target "
          f"{int((z[:, 0] > 2).sum())}, on the off-view target {int((z[:, 1] > 2).sum())}, max |z| {z.max():.2f}")
    return result


def show(result):
    for label, moves in result.items():
        print(f"  {label}: rows that push;in-view target;off-view target")
        for source, _, _ in SOURCES:
            digits = 4 if label == "entropy bonus" else 1
            print(f"    {source};" + ";".join("{:+.{n}f}+-{:.{n}f}".format(*moves[source, name], n=digits) for name, _, _ in TARGETS))


def pooled(results):
    out = {}
    for label in results[0]:
        out[label] = {}
        for key in results[0][label]:
            means, ses = zip(*(r[label][key] for r in results))
            out[label][key] = (float(np.mean(means)), float(np.sqrt(np.sum(np.square(ses))) / len(ses)))
    return out


def main(pairs):
    by_save = {}
    for pair in pairs:
        save, prefix = pair.split("=", 1)
        result = read_pair(save, prefix)
        show(result)
        by_save.setdefault(Path(save).name, []).append(result)
    for save, results in by_save.items():
        if len(results) > 1:
            print(f"\n{save}, {len(results)} exports pooled")
            show(pooled(results))


if __name__ == "__main__":
    main(sys.argv[1:])
