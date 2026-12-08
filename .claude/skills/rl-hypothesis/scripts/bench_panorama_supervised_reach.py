"""Is the nearest enemy's side in the panorama pixels at range? Supervised fresh encoder vs the run's encoder.

Usage: bench_panorama_supervised_reach.py <probe prefix> [epochs] [seed]
Needs <prefix>.pano (--panoramas), <prefix>.csv, <prefix>.panorama (--panorama_features).
Task: side (left / right) of the nearest living enemy, |yaw| in [30, 150] (gun frame), per distance band.
Split by episode: last quarter of episodes held out. Fresh encoder = the run's PanoramaEncoder architecture
(4 circular stride-2 blocks, group norm, SiLU, height fold) + linear head, trained by BCE on the labels.
Control: logistic regression on the run's actor panorama encoding of the same rows.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from panorama_export import C, H, W, record_type  # noqa: E402

BANDS = ((0, 60), (60, 100), (100, 200), (200, 400))
CHANNELS = ((3, 16), (16, 32), (32, 64), (64, 64))
GROUPS = (2, 4, 8, 8)
dev = "cuda"


def auc(score, label):
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    pos = label.sum()
    neg = len(label) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    return (ranks[label].sum() - pos * (pos + 1) / 2) / (pos * neg)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv2d(i, o, 3, stride=2, bias=False) for i, o in CHANNELS)
        self.norms = nn.ModuleList(nn.GroupNorm(g, o) for g, (_, o) in zip(GROUPS, CHANNELS))
        rows = H
        for _ in CHANNELS:
            rows = (rows - 1) // 2 + 1
        self.fold = nn.Conv2d(CHANNELS[-1][1], 4, (rows, 1))
        self.head = nn.Linear(4 * 64, 1)

    def forward(self, x):
        x = x.float() * (2 / 255) - 1
        for conv, norm in zip(self.convs, self.norms):
            x = F.pad(F.pad(x, (1, 1, 0, 0), mode="circular"), (0, 0, 1, 1))
            x = F.silu(norm(conv(x)))
        return self.head(F.silu(self.fold(x)).flatten(1)).squeeze(1)


def main(prefix, epochs=6, seed=0):
    torch.manual_seed(seed)
    rec, _ = record_type(prefix + ".pano")
    data = np.memmap(prefix + ".pano", dtype=rec, mode="r")
    head = np.asarray(data["h"])
    episode, step, tank, near, yaw = (head[:, k] for k in range(5))
    keep = (near > 0) & (near < 400) & (np.abs(yaw) >= 30) & (np.abs(yaw) <= 150)
    idx = np.nonzero(keep)[0]
    label = yaw[idx] > 0
    eps = np.unique(episode)
    test_eps = eps[-max(1, len(eps) // 4):]
    test = np.isin(episode[idx], test_eps)
    tr, te = idx[~test], idx[test]
    print(f"records {len(head)}, kept {len(idx)}, train {len(tr)}, test {len(te)}, test episodes {test_eps}")

    def batch(rows):
        x = torch.from_numpy(np.asarray(data["p"][np.sort(rows)]).reshape(-1, C, H, W)).to(dev)
        return x, np.sort(rows)

    model = Encoder().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lab_tr = dict(zip(tr, label[~test]))
    for e in range(epochs):
        t0 = time.time()
        perm = np.random.default_rng(seed + e).permutation(tr)
        model.train()
        for b in range(0, len(perm), 256):
            x, rows = batch(perm[b:b + 256])
            y = torch.tensor([lab_tr[r] for r in rows], dtype=torch.float32, device=dev)
            loss = F.binary_cross_entropy_with_logits(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"epoch {e} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)

    model.eval()
    score = np.empty(len(te))
    with torch.no_grad():
        for b in range(0, len(te), 512):
            x, _ = batch(te[b:b + 512])
            score[b:b + 512] = model(x).cpu().numpy()

    # control: run's actor panorama encoding, same rows, logistic regression, same split
    d = pd.read_csv(prefix + ".csv", sep=";", usecols=["episode", "step", "tank"])
    enc = np.fromfile(prefix + ".panorama", dtype=np.float32).reshape(len(d), -1)
    key = {(int(a), int(b), int(c)): i for i, (a, b, c) in enumerate(enc[:, :3])}
    feat = np.stack([enc[key[(int(episode[r]), int(step[r]), int(tank[r]))], 3:] for r in idx])
    mu, sd = feat[~test].mean(0), feat[~test].std(0) + 1e-6
    xf = torch.tensor((feat - mu) / sd, dtype=torch.float32, device=dev)
    lin = nn.Linear(xf.shape[1], 1).to(dev)
    lopt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-3)
    ytr = torch.tensor(label[~test], dtype=torch.float32, device=dev)
    for _ in range(500):
        lloss = F.binary_cross_entropy_with_logits(lin(xf[~test]).squeeze(1), ytr)
        lopt.zero_grad()
        lloss.backward()
        lopt.step()
    with torch.no_grad():
        lscore = lin(xf[test]).squeeze(1).cpu().numpy()

    dist = near[te]
    lab_te = label[test]
    print("band n_test supervised_fresh run_encoder_linear")
    for lo, hi in BANDS:
        m = (dist >= lo) & (dist < hi)
        print(f"{lo}-{hi} {m.sum()} {auc(score[m], lab_te[m]):.3f} {auc(lscore[m], lab_te[m]):.3f}")


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:]))
