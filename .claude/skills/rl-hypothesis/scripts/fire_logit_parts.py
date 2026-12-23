"""What the fire logit is made of, and what its head's own step can separate.

The fire head of the liquid actor is linear on the cell's output h (128): z = w . h + b.
Input: pairs <save_folder>=<probe prefix> of one run, exports with --features (rows: episode, step, tank,
h, camera encoding), in training order. Armed decisions (can_fire, shells > 0), binned by the angle to the
best target: on axis < 5 deg, off axis >= 20 deg.
Output per pair: the known answer (max |sigmoid(w . h + b) - p_fire|), the mean logit per bin split into the
bias, the head's weights on the mean h of all armed rows, and on the bin's own offset from that mean; the share
of h that is the same on every armed row (|mean h|^2 / mean |h|^2); the head's own step: a plain gradient push
on the on-axis rows moves the off-axis mean logit by (mean h_on . mean h_off + 1) / (|mean h_on|^2 + 1) of
what it moves the on-axis one. Between the first and each later pair: the rise of the mean armed logit split
into the bias, the cell's output moved under the first head, the head's weights moved on the later output.
With <prefix>_rewards.csv: the head's exact plain-gradient step under the trainer's advantage
(fire_bias_gradient.py), the move x1000 of the on-axis and off-axis mean logits per unit step, split by the
angle bin of the rows whose push it is, se clustered by tank life.
Then the fire bias and |w| of every save of the run folder.
Usage: fire_logit_parts.py <save_folder>=<prefix> [<save_folder>=<prefix> ...]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fire_bias_gradient import advantage_parts, mean_se

H = 128
GAMMA, LAM = 0.998, 0.95
SOURCES = [("< 5", 0, 5), ("5-20", 5, 20), (">= 20", 20, 181), ("all armed", 0, 181)]


def fire_head(save):
    params = dict(torch.jit.load(str(Path(save) / "actor.pt"), map_location="cpu").named_parameters())
    return params["discrete.0.weight"][0].detach().numpy().astype(np.float64), float(params["discrete.0.bias"][0].detach())


def armed_rows(prefix):
    """Armed decisions, their cell output, and the cell output of every row of the export."""
    d = pd.read_csv(prefix + ".csv", sep=";", usecols=["episode", "step", "tank", "can_fire", "shells", "p_fire",
                                                       "best_angle"])
    a = np.fromfile(prefix + ".features", dtype=np.float32)
    a = a.reshape(len(d), a.size // len(d))
    assert (a[:, 0] == d.episode.values).all() and (a[:, 1] == d.step.values).all() and (a[:, 2] == d.tank.values).all()
    armed = ((d.can_fire > 0.5) & (d.shells > 0)).to_numpy()
    h = a[:, 3:3 + H].astype(np.float64)
    return d[armed].reset_index(drop=True), h[armed], h


def head_step(save, prefix, h_all, h_on, h_off):
    """Move of the two mean logits under one plain-gradient step of the head, by the rows that push."""
    sd = float(dict(torch.jit.load(str(Path(save) / "return_scaler.pt")).named_buffers())["var"]) ** 0.5
    p = pd.read_csv(prefix + ".csv", sep=";", usecols=["episode", "step", "tank", "shells", "can_fire", "fire",
                                                       "p_fire", "best_angle", "value"])
    p["row"] = np.arange(len(p))
    r = pd.read_csv(prefix + "_rewards.csv", sep=";")
    r["ev"] = 3 * r.hit + r.kill + r.received + r.death
    d = advantage_parts(p.merge(r, on=["episode", "step", "tank"]), sd, GAMMA, LAM)
    x = d[(d.can_fire > 0.5) & (d.shells > 0)].reset_index(drop=True)
    h = h_all[x.row.to_numpy()]
    push = (x.A * (x.fire - x.p_fire)).to_numpy()
    print("  head's own step, move x1000 of the mean logit: rows that push;n;on-axis logit;off-axis logit")
    for label, low, high in SOURCES:
        sel = ((x.best_angle >= low) & (x.best_angle < high)).to_numpy()
        cells = []
        for target in (h_on, h_off):
            q = pd.Series(np.where(sel, push * (h @ target + 1), 0.0))
            cells.append("{:+.2f}+-{:.2f}".format(*(1e3 * v for v in mean_se(x.life, q))))
        print(f"  {label};{int(sel.sum())};" + ";".join(cells))


def main(pairs):
    first = None
    for pair in pairs:
        save, prefix = pair.split("=", 1)
        w, b = fire_head(save)
        d, h, h_all = armed_rows(prefix)
        z = h @ w + b
        check = np.abs(1 / (1 + np.exp(-z)) - d.p_fire.to_numpy()).max()
        mean = h.mean(0)
        on, off = (d.best_angle < 5).to_numpy(), (d.best_angle >= 20).to_numpy()
        h_on, h_off = h[on].mean(0), h[off].mean(0)
        print(f"\n{Path(save).name} {Path(prefix).name}: armed {len(d)}, known answer max |p - p_fire| {check:.1e}")
        print(f"  bias {b:+.3f}, |w| {np.linalg.norm(w):.3f}, weights on the mean h {w @ mean:+.3f}, "
              f"constant share of h {mean @ mean / (h * h).sum(1).mean():.3f}")
        for label, sel, h_bin in [("on axis < 5", on, h_on), ("off axis >= 20", off, h_off)]:
            print(f"  {label}: n {int(sel.sum())}, mean logit {z[sel].mean():+.3f} = bias {b:+.3f} + mean h "
                  f"{w @ mean:+.3f} + own offset {w @ (h_bin - mean):+.3f}; p_fire {d.p_fire[sel].mean():.3f}")
        print(f"  head's own step, off-axis move per on-axis move: {(h_on @ h_off + 1) / (h_on @ h_on + 1):.3f} "
              f"(cos of the two mean h {h_on @ h_off / np.linalg.norm(h_on) / np.linalg.norm(h_off):.3f})")
        if Path(prefix + "_rewards.csv").exists():
            head_step(save, prefix, h_all, h_on, h_off)
        if first is None:
            first = (w, b, mean, z.mean())
            continue
        w0, b0, mean0, z0 = first
        print(f"  rise of the mean armed logit since the first pair {z.mean() - z0:+.3f} = bias {b - b0:+.3f} + cell "
              f"output under the first head {w0 @ (mean - mean0):+.3f} + head weights on this output "
              f"{(w - w0) @ mean:+.3f}")
    run = Path(pairs[0].split("=", 1)[0]).parent
    print(f"\n{run.name}: save, fire bias, |w|")
    for save in sorted(run.glob("save_*"), key=lambda p: int(p.name.split("_")[1])):
        w, b = fire_head(save)
        print(f"  {save.name};{b:+.3f};{np.linalg.norm(w):.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
