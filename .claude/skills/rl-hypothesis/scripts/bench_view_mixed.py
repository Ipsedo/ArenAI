"""Bench A'': the PG CNN (7 blocks) trained from scratch by policy gradient on its flat output AND by the aim mask on block 4.

Usage: bench_view_mixed.py [epochs]
Data, labels (projected footprint, 8x16 after block 4), task (side of the nearest visible enemy) as benches A / A'.
Variants: mixed (mask coefficient 1 or 0.1), mask only (blocks 1-4 + head, = A' trained here), PG only (no mask).
Reads: mask AUC per distance (footprint cells vs empty cells), side accuracy of the flat PG head, and side accuracy of a
fresh REINFORCE head on the detached spatial softmax of the mask logit, CNN frozen, rho 0.05 / 0.02.
"""

import importlib.util
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

spec = importlib.util.spec_from_file_location("b", ".claude/skills/rl-hypothesis/scripts/bench_view_spatial_softmax.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
a = b.a
dev, idx, H, W, BUCKETS, SIGMA, GH, GW = a.dev, a.idx, a.H, a.W, a.BUCKETS, a.SIGMA, b.GH, b.GW
RHO = 0.05

# footprint labels on the 8x16 grid (same geometry as banc_carte.py, FOOT=1, DEPTH=4)
TH = np.tan(np.radians(22.5))
TV = TH / 2
u, v, dist, vis = a.u, a.v, a.dist, a.vis
hx, hy = 3.5 / np.maximum(dist, 1) / TH, 1.5 / np.maximum(dist, 1) / TV
c0 = np.clip(((u - hx + 1) / 2 * GW).astype(int), 0, GW - 1)
c1 = np.clip(((u + hx + 1) / 2 * GW).astype(int), 0, GW - 1)
r0 = np.clip(((1 - v - hy) / 2 * GH).astype(int), 0, GH - 1)
r1 = np.clip(((1 - v + hy) / 2 * GH).astype(int), 0, GH - 1)
labels = np.zeros((len(idx), GH, GW), np.float32)
near = np.full((len(idx), GH, GW), np.inf, np.float32)
for n, j in enumerate(idx):
    for e in np.where(vis[j])[0]:
        labels[n, r0[j, e] : r1[j, e] + 1, c0[j, e] : c1[j, e] + 1] = 1
        near[n, r0[j, e] : r1[j, e] + 1, c0[j, e] : c1[j, e] + 1] = np.minimum(
            near[n, r0[j, e] : r1[j, e] + 1, c0[j, e] : c1[j, e] + 1], dist[j, e])

print("preloading frames", flush=True)
frames = torch.from_numpy(np.ascontiguousarray(a.fr[idx, 40:])).view(-1, 3, H, W)
Y = torch.from_numpy(labels)
tr, te = ~a.test[idx], a.test[idx]
s_np = np.sign(a.t_u[idx]).astype(np.float32)
S = torch.from_numpy(s_np)
dd = a.t_dist[idx]


def block(i, o, g):
    return [nn.Conv2d(i, o, 3, 2, 1, bias=False), nn.GroupNorm(g, o), nn.SiLU()]


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.low = nn.Sequential(*block(3, 16, 2), *block(16, 32, 4), *block(32, 64, 8), *block(64, 128, 16))
        self.high = nn.Sequential(*block(128, 128, 16), *block(128, 128, 16), *block(128, 128, 16), nn.Flatten())
        self.mask = nn.Conv2d(128, 1, 1)
        self.mu = nn.Linear(256, 1)

    def forward(self, x):
        f = self.low(x * (2 / 255.0) - 1)
        return self.mask(f)[:, 0], self.mu(self.high(f))[:, 0]


def train(mask_coef, pg, epochs, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), 3e-4)
    noise = SIGMA * np.sqrt(1 / RHO**2 - 1)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(20.0, device=dev))
    tri = np.where(tr)[0]
    for _ in range(epochs):
        for i in range(0, len(tri), 128):
            k = rng.choice(tri, 128, replace=False)
            x = frames[k].to(dev).float()
            logit, mu = net(x)
            loss = torch.zeros((), device=dev)
            if mask_coef:
                loss = loss + mask_coef * bce(logit, Y[k].to(dev))
            if pg:
                act = (mu + SIGMA * torch.randn_like(mu)).detach()
                sk = S[k].to(dev)
                adv = -0.5 * (act - sk) ** 2 + noise * torch.randn_like(act)
                adv = (adv - adv.mean()) / (adv.std() + 1e-6)
                loss = loss + (adv * (act - mu) ** 2 / (2 * SIGMA**2)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def read(net):
    logits, mus = [], []
    with torch.no_grad():
        for i in range(0, len(idx), 512):
            lg, mu = net(frames[i : i + 512].to(dev).float())
            logits.append(lg[:, None])
            mus.append(mu)
    return torch.cat(logits), torch.cat(mus).cpu().numpy()


def mask_auc(logits):
    lg = logits[:, 0].cpu().numpy()[te]
    lab, nr = labels[te], near[te]
    neg = lg[lab == 0]
    neg = neg[:: max(1, len(neg) // 20000)]
    out = []
    for lo, hi in BUCKETS:
        pos = lg[(lab == 1) & (nr >= lo) & (nr < hi)]
        out.append(float((pos[:, None] > neg[None, :]).mean()) if len(pos) else np.nan)
    return out


def bucket(good):
    return [float(good[te & (dd >= lo) & (dd < hi)].mean()) for lo, hi in BUCKETS]


if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    variants = {"mixed, mask coef 1": (1.0, True), "mixed, mask coef 0.1": (0.1, True),
                "mask only (A' trained here)": (1.0, False), "PG only (no mask)": (0.0, True)}
    rows = []
    for name, (coef, pg) in variants.items():
        net = train(coef, pg, epochs)
        logits, mus = read(net)
        row = dict(variant=name, mask_auc=mask_auc(logits) if coef else None,
                   flat_pg_side=bucket(np.sign(mus) == s_np) if pg else None)
        if coef:
            ss = b.spatial_softmax(logits)
            for rho in (0.05, 0.02):
                row[f"softmax_head_rho{rho}"] = b.evaluate(ss, lambda: b.Head(3), tr, te, s_np, rho, True)
        rows.append(row)
        print({k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in row.items()}, flush=True)
    pd.DataFrame(rows).to_csv("outputs/train_557_ppo_liquid/probes/seen_vs_stop/bench_view_mixed.csv", index=False)
