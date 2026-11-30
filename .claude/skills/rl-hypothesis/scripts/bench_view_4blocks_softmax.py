"""Bench A''': 4-block vision CNN + 1x1 mask head, the RL head reads only the spatial softmax s of the mask logit.

Usage: bench_view_4blocks_softmax.py [epochs]
Trained from scratch, jointly: mask BCE x coef + REINFORCE (side task, rho) on a linear head over s = (x, y, max).
Variants: s detached (the CNN learns from the mask only) vs RL gradient through s into the logits and blocks 1-4;
RL only (no mask loss) as the unsupervised spatial-softmax reference. Reads the concurrently trained head (no refit)
and the mask AUC per distance (does the RL gradient bend the mask?).
"""

import importlib.util
import os
import sys

import numpy as np
import torch
import torch.nn as nn

spec = importlib.util.spec_from_file_location("m", ".claude/skills/rl-hypothesis/scripts/bench_view_mixed.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
b, dev, SIGMA = m.b, m.dev, m.SIGMA
BOUNDED = os.environ.get("BOUNDED", "0") == "1"


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        blk = m.block
        self.low = nn.Sequential(*blk(3, 16, 2), *blk(16, 32, 4), *blk(32, 64, 8), *blk(64, 128, 16))
        self.mask = nn.Conv2d(128, 1, 1)
        self.mu = nn.Linear(3, 1)

    def forward(self, x, detach):
        logit = self.mask(self.low(x * (2 / 255.0) - 1))
        s = b.spatial_softmax(logit.detach() if detach else logit)
        if BOUNDED:  # max logit squashed to [-1, 1] like the coordinates
            s = torch.cat([s[:, :2], torch.tanh(s[:, 2:] / 4)], 1)
        return logit[:, 0], self.mu(s)[:, 0]


def train(coef, detach, rho, epochs, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), 3e-4)
    noise = SIGMA * np.sqrt(1 / rho**2 - 1)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(20.0, device=dev))
    tri = np.where(m.tr)[0]
    for _ in range(epochs):
        for _ in range(0, len(tri), 128):
            k = rng.choice(tri, 128, replace=False)
            logit, mu = net(m.frames[k].to(dev).float(), detach)
            act = (mu + SIGMA * torch.randn_like(mu)).detach()
            adv = -0.5 * (act - m.S[k].to(dev)) ** 2 + noise * torch.randn_like(act)
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            loss = (adv * (act - mu) ** 2 / (2 * SIGMA**2)).mean()
            if coef:
                loss = loss + coef * bce(logit, m.Y[k].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    logits, mus = [], []
    with torch.no_grad():
        for i in range(0, len(m.idx), 512):
            lg, mu = net(m.frames[i : i + 512].to(dev).float(), True)
            logits.append(lg[:, None])
            mus.append(mu)
    return torch.cat(logits), torch.cat(mus).cpu().numpy()


if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    variants = {"s detached": (1.0, True), "RL gradient through s": (1.0, False), "RL only, no mask": (0.0, False)}
    for rho in (0.05, 0.02):
        for name, (coef, detach) in variants.items():
            for seed in (0, 1):
                logits, mus = train(coef, detach, rho, epochs, seed)
                side = m.bucket(np.sign(mus) == m.s_np)
                auc = m.mask_auc(logits)
                print(f"{name:24s} rho {rho:<5} seed {seed}  side {np.round(side, 3).tolist()}  mask AUC {np.round(auc, 3).tolist()}", flush=True)
