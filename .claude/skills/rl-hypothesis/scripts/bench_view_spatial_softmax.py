"""Bench A': 4-block CNN trained by the supervised presence mask, read by a spatial softmax for the policy-gradient head.

Usage: bench_view_spatial_softmax.py <run actor.pt>
Same data, task and REINFORCE head as bench_view_map_injection.py (side of the nearest visible enemy).
The CNN (blocks 1-4, 8x16x128) and its 1x1 mask head are frozen (trained on the mask, 2026-11-23); what the PG
head reads is varied. Spatial softmax of a channel c: p = softmax over the 8x16 cells, read (E[x], E[y], max logit).
"""

import importlib.util
import sys

import numpy as np
import torch
import torch.nn as nn

spec = importlib.util.spec_from_file_location("a", ".claude/skills/rl-hypothesis/scripts/bench_view_map_injection.py")
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
dev, idx, fr, H, W, BUCKETS, SIGMA = a.dev, a.idx, a.fr, a.H, a.W, a.BUCKETS, a.SIGMA
GH, GW = 8, 16
XS = torch.linspace(-1, 1, GW, device=dev).repeat(GH)
YS = torch.linspace(-1, 1, GH, device=dev).repeat_interleave(GW)


def spatial_softmax(logits):  # [B, C, GH, GW] -> [B, 3C]
    flat = logits.flatten(2)
    p = flat.softmax(2)
    return torch.cat([(p * XS).sum(2), (p * YS).sum(2), flat.amax(2)], 1)


def features():
    net, _, pre = a.map_net()
    trunk, mask = net[:12], net[12]
    feats, logits = [], []
    with torch.no_grad():
        for s in range(0, len(idx), 512):
            k = idx[s : s + 512]
            X = torch.from_numpy(np.ascontiguousarray(fr[k, 40:])).to(dev).view(-1, 3, H, W).float()
            f = trunk(pre(X))
            feats.append(f.half())
            logits.append(mask(f))
    return torch.cat(feats), torch.cat(logits), mask


class Head(nn.Module):  # PG head; with k, learns a 1x1 projection to k channels before the spatial softmax
    def __init__(self, size, k=0, mask=None):
        super().__init__()
        self.proj = nn.Conv2d(128, k, 1) if k else None
        if mask is not None:
            self.proj = nn.Conv2d(128, k, 1)
            self.proj.weight.data[0] = mask.weight.data[0].clone()
            self.proj.bias.data[0] = mask.bias.data[0].clone()
        self.lin = nn.Linear(3 * k if k else size, 1)

    def forward(self, z):
        return self.lin(spatial_softmax(self.proj(z.float())) if self.proj is not None else z)


def evaluate(z, make_head, tr, te, s_np, rho, standardise, epochs=40, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if standardise:
        z = (z - z[tr].mean(0)) / (z[tr].std(0) + 1e-6)
    s = torch.from_numpy(s_np).to(dev)
    head = make_head().to(dev)
    opt = torch.optim.Adam(head.parameters(), 2e-3)
    noise = SIGMA * np.sqrt(1 / rho**2 - 1)
    tri = np.where(tr)[0]
    for _ in range(epochs):
        p = rng.permutation(tri)
        for i in range(0, len(p), 256):
            k = p[i : i + 256]
            mu = head(z[k])[:, 0]
            act = (mu + SIGMA * torch.randn_like(mu)).detach()
            adv = -0.5 * (act - s[k]) ** 2 + noise * torch.randn_like(act)
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            loss = (adv * (act - mu) ** 2 / (2 * SIGMA**2)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        good = torch.cat([head(z[i : i + 2048])[:, 0] for i in range(0, len(z), 2048)]).sign().cpu().numpy() == s_np
    dd = a.t_dist[idx]
    return [float(good[te & (dd >= lo) & (dd < hi)].mean()) for lo, hi in BUCKETS]


if __name__ == "__main__":
    tr, te = ~a.test[idx], a.test[idx]
    s_np = np.sign(a.t_u[idx]).astype(np.float32)
    f, logits, mask = features()
    mask = mask.cpu()
    inputs = {
        "mask probabilities 8x16 (128), ref. A": (torch.sigmoid(logits).flatten(1), lambda: Head(128), True),
        "spatial softmax of the mask logit (3)": (spatial_softmax(logits), lambda: Head(3), True),
        "spatial softmax of 128 frozen channels (384)": (
            torch.cat([spatial_softmax(f[i : i + 2048].float()) for i in range(0, len(f), 2048)]), lambda: Head(384), True),
        "spatial softmax of 8 PG-learned 1x1 channels": (f, lambda: Head(0, 8), False),
        "same, channel 0 initialised at the mask head": (f, lambda: Head(0, 8, mask), False),
    }
    for name, (z, make_head, standardise) in inputs.items():
        for rho in (0.9999, 0.05, 0.02):
            for seed in (0, 1):
                r = evaluate(z, make_head, tr, te, s_np, rho, standardise, seed=seed)
                print(f"{name:46s} rho {rho:<6} seed {seed}  side accuracy " + "  ".join(f"{x:.3f}" for x in r), flush=True)
