"""Bench C: can the panorama mask encoder detect far enemies better? Supervised, labelled panoramas of 2026-11-25.

Usage: bench_panorama_far.py <checkpoint actor.pt> [epochs]
AUC per distance of the nearest visible enemy in a column vs empty columns, test resets never seen.
"""

import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

D = "outputs/comparisons/2026-11-25_exploration/panorama/pano"
NT, NV, NCAP, PER_RESET, CELLS = 32, 4, 600, 30, 16
ORDER = [1, 0, 3, 2]
BUCKETS = [(0, 60), (60, 100), (100, 200), (200, 400)]
dev = "cuda"

lab = pd.read_csv(D + "_labels.csv", sep=";")
N = NCAP * NT * NV
P = N // NV
lab["idx"] = (lab.capture * NT + lab.tank) * NV + lab.view
lab["half"] = np.degrees(np.arctan(4.0 / lab.distance.clip(lower=4.0)))
near = np.full((N, CELLS), np.inf)
anyone = np.zeros((N, CELLS), bool)
ok = (lab.los == 1) & (lab.elevation.abs() < 13) & (lab.distance < 400)
close = lab.distance < 400
w = 90 / CELLS
for c in range(CELLS):
    lo, hi = -45 + c * w, -45 + (c + 1) * w
    anyone[lab.idx.values[(lab.bearing + lab.half > lo) & (lab.bearing - lab.half < hi) & close], c] = True
    v = ok & (lab.bearing >= lo) & (lab.bearing < hi)
    np.minimum.at(near[:, c], lab.idx.values[v], lab.distance.values[v])
base = (lab.capture * NT + lab.tank) * NV
anyone[(base + (lab.view + 1) % NV).values[close & (lab.bearing > 45 - lab.half)], 0] = True
anyone[(base + (lab.view - 1) % NV).values[close & (lab.bearing < -45 + lab.half)], CELLS - 1] = True
near, anyone = near[:, ::-1].copy(), anyone[:, ::-1].copy()
near = near.reshape(P, NV, CELLS)[:, ORDER].reshape(P, NV * CELLS)
anyone = anyone.reshape(P, NV, CELLS)[:, ORDER].reshape(P, NV * CELLS)
y = np.isfinite(near)
mask = y | ~anyone
x = np.fromfile(D + "_128x32.bin", dtype=np.uint8).reshape(P, NV, 3, 32, 128)[:, ORDER]
x = torch.from_numpy(np.concatenate([x[:, k] for k in range(NV)], axis=3))
train = (np.arange(P) // NT) // PER_RESET < 16
test = ~train


class Encoder(nn.Module):
    def __init__(self, channels, strides):
        super().__init__()
        self.strides = strides
        self.c = nn.ModuleList([nn.Conv2d(a, b, 3, s, bias=False) for (a, b), s in zip(channels, strides)])
        self.n = nn.ModuleList([nn.GroupNorm(max(2, b // 8), b) for _, b in channels])
        self.to_columns = nn.Conv2d(channels[-1][1], 4, 1)
        self.to_logits = nn.Conv1d(4, 1, 1)

    def forward(self, o):
        for c, n in zip(self.c, self.n):
            o = F.silu(n(c(F.pad(F.pad(o, (1, 1, 0, 0), mode="circular"), (0, 0, 1, 1)))))
        return self.to_logits(self.to_columns(o).mean(2)).squeeze(1)


def from_checkpoint(path):
    sd = {n: p.detach() for n, p in torch.jit.load(path, map_location="cpu").named_parameters()}
    net = Encoder([(3, 16), (16, 32), (32, 64)], [2, 2, 2])
    net.n = nn.ModuleList([nn.GroupNorm(g, c) for g, c in ((2, 16), (4, 32), (8, 64))])
    for k in range(3):
        net.c[k].weight.data = sd[f"panorama_encoder.convolutions.{k}.weight"]
        net.n[k].weight.data = sd[f"panorama_encoder.norms.{k}.weight"]
        net.n[k].bias.data = sd[f"panorama_encoder.norms.{k}.bias"]
    net.to_columns.weight.data = sd["panorama_encoder.to_columns.weight"]
    net.to_columns.bias.data = sd["panorama_encoder.to_columns.bias"]
    net.to_logits.weight.data = sd["panorama_encoder.to_logits.weight"]
    net.to_logits.bias.data = sd["panorama_encoder.to_logits.bias"]
    return net.to(dev)


def evaluate(net):
    net.eval()
    ti = np.where(test)[0]
    out = []
    with torch.no_grad():
        for i in range(0, len(ti), 256):
            out.append(net(x[ti[i : i + 256]].to(dev).float() * (2 / 255) - 1).cpu().numpy())
    net.train()
    s = np.concatenate(out)
    yy, mm, nn_ = y[test], mask[test], near[test]
    neg = s[mm & ~yy]
    neg = neg[:: max(1, len(neg) // 20000)]
    res = []
    for lo, hi in BUCKETS:
        pos = s[yy & (nn_ >= lo) & (nn_ < hi)]
        res.append((pos[:, None] > neg[None, :]).mean())
    return res


def fit(net, epochs, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    yt, mt = torch.from_numpy(y).float().to(dev), torch.from_numpy(mask).float().to(dev)
    idx = np.where(train)[0]
    steps = epochs * (len(idx) // 256 + 1)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for _ in range(epochs):
        rng.shuffle(idx)
        for i in range(0, len(idx), 256):
            k = idx[i : i + 256]
            logit = net(x[k].to(dev).float() * (2 / 255) - 1)
            loss = (F.binary_cross_entropy_with_logits(logit, yt[k], reduction="none") * mt[k]).sum() / mt[k].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return evaluate(net)


if __name__ == "__main__":
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 14
    n_pos = [int((y[test] & (near[test] >= lo) & (near[test] < hi)).sum()) for lo, hi in BUCKETS]
    print(f"panoramas {P}, test positives per bucket {n_pos}")
    print(f"{'encoder':52s} " + "  ".join(f"{lo}-{hi}" for lo, hi in BUCKETS), flush=True)
    print(f"{'run checkpoint (as trained)':52s} " + "  ".join(f"{a:.3f}" for a in evaluate(from_checkpoint(sys.argv[1]))), flush=True)
    variants = {
        "agent arch 16/32/64, strides 2,2,2": ([(3, 16), (16, 32), (32, 64)], [2, 2, 2]),
        "first block stride 1 (4 blocks 16/32/64/64)": ([(3, 16), (16, 32), (32, 64), (64, 64)], [1, 2, 2, 2]),
        "wide 32/64/128, strides 2,2,2": ([(3, 32), (32, 64), (64, 128)], [2, 2, 2]),
        "wide + first stride 1 (32/64/128/128)": ([(3, 32), (32, 64), (64, 128), (128, 128)], [1, 2, 2, 2]),
    }
    for name, (ch, st) in variants.items():
        for seed in (0, 1):
            res = fit(Encoder(ch, st).to(dev), epochs, seed)
            print(f"{name + f' seed {seed}':52s} " + "  ".join(f"{a:.3f}" for a in res), flush=True)
