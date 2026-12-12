"""Does the actor's height fold discard what its panorama convolutions carry?

Usage: panorama_fold_decoding.py <actor.pt> <probe prefix> [--limit N] [--steps 2000] [--known a b c]
Needs <prefix>.csv, <prefix>.pano (--panoramas, header v2) and <prefix>.panorama (--panorama_features) of the
same probe run. Known answers first, the run stops when one is not met: (1) the linear reader on every exported
feature row returns the recorded AUC per band (--known, default 570 s36: save_36_far.md) within 0.03; (2) the
actor's panorama encoder rebuilt from the checkpoint returns the exported features on the exported panoramas.
--limit N: both known answers, (2) on the first N panoramas, then exit.
Task: side (left / right) of the nearest living enemy off the main field (|yaw| in [30, 150], step >= 10),
by distance band, leave-one-episode-out, same optimiser and step budget for every reader, on the rows that
have a panorama:
  actor fold   : linear reader of the 256 values after the actor's fold
  refit fold k : a fold refitted for the task on the actor's map before the fold (64 channels x 4 rows per
                 column -> k channels, SiLU, shared by the 64 columns), then a linear reader
Reading: refit fold 4 above actor fold by >= 0.05 AUC => the map carries the side and the actor's fold drops it;
within 0.02 => the loss is upstream of the fold (convolutions).
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from bench_panorama_columns import roc_auc
from bench_panorama_frame import PanoramaEncoder
from panorama_export import C, H, W, load

BANDS = ((0, 60), (60, 100), (100, 200))
COLUMNS = 64
dev = "cuda"


def actor_encoder(path):
    sd = {n: p.detach() for n, p in torch.jit.load(path, map_location="cpu").named_parameters()}
    enc = PanoramaEncoder()
    for k in range(len(enc.convs)):
        enc.convs[k].weight.data = sd[f"panorama_encoder.convolutions.{k}.weight"]
        enc.norms[k].weight.data = sd[f"panorama_encoder.norms.{k}.weight"]
        enc.norms[k].bias.data = sd[f"panorama_encoder.norms.{k}.bias"]
    enc.fold.weight.data = sd["panorama_encoder.fold.weight"]
    enc.fold.bias.data = sd["panorama_encoder.fold.bias"]
    return enc.to(dev).eval()


@torch.no_grad()
def encode(enc, pano):
    """[B, 64 columns, 256] map before the fold (channel x row per column, float16) and [B, 256] after it."""
    x = pano.float() * (2 / 255) - 1
    for conv, norm in zip(enc.convs, enc.norms):
        x = F.pad(x, (1, 1, 0, 0), mode="circular")
        x = F.pad(x, (0, 0, 1, 1))
        x = F.silu(norm(conv(x)))
    after = F.silu(enc.fold(x)).flatten(1)
    before = x.permute(0, 3, 1, 2).flatten(2)
    return before.half().cpu(), after.cpu()


class Reader(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.fold = nn.Linear(256, k) if k else None
        self.out = nn.Linear(COLUMNS * k if k else 256, 1)

    def forward(self, x):
        if self.fold is not None:
            x = F.silu(self.fold(x)).flatten(1)
        return self.out(x)[:, 0]


def loo_auc(x, label, episode, k, steps, seed=0):
    """Pooled out-of-fold AUC and its per-episode range; x [N, 256] (k = 0) or [N, 64, 256]."""
    score = np.zeros(len(label), np.float32)
    per_episode = []
    for held in np.unique(episode):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        tr, te = np.flatnonzero(episode != held), np.flatnonzero(episode == held)
        xt = x[tr].to(dev).float()
        m, sd = xt.mean(0, keepdim=True), xt.std(0, keepdim=True) + 1e-6
        if k:
            m, sd = xt.mean((0, 1), keepdim=True), xt.std((0, 1), keepdim=True) + 1e-6
        xt = (xt - m) / sd
        yt = torch.from_numpy(label[tr]).float().to(dev)
        net = Reader(k).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-3)
        pos_weight = (1 - yt.mean()) / yt.mean()
        for _ in range(steps):
            idx = torch.from_numpy(rng.integers(0, len(tr), 512)).to(dev)
            loss = F.binary_cross_entropy_with_logits(net(xt[idx]), yt[idx], pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            xe = (x[te].to(dev).float() - m) / sd
            score[te] = torch.cat([net(xe[i:i + 2048]) for i in range(0, len(te), 2048)]).cpu().numpy()
        if label[te].min() != label[te].max():
            per_episode.append(roc_auc(score[te][label[te] == 1], score[te][label[te] == 0]))
        del xt, xe
    return roc_auc(score[label == 1], score[label == 0]), min(per_episode), max(per_episode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("actor")
    ap.add_argument("prefix")
    ap.add_argument("--limit", type=int, default=0, help="first N panoramas only (known-answer check, timing)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--known", type=float, nargs=3, default=[0.782, 0.692, 0.656])
    args = ap.parse_args()

    # known answer 1: the linear reader on every exported feature row
    d = pd.read_csv(args.prefix + ".csv", sep=";", usecols=["episode", "step", "tank", "distance", "yaw"])
    feat = np.fromfile(args.prefix + ".panorama", dtype=np.float32).reshape(len(d), 259)
    assert (feat[:, 0] == d.episode.values).all() and (feat[:, 1] == d.step.values).all()
    off = (d.step.values >= 10) & (d.yaw.abs().values >= 30) & (d.yaw.abs().values <= 150)
    for (lo, hi), known in zip(BANDS, args.known):
        use = np.flatnonzero(off & (d.distance.values >= lo) & (d.distance.values < hi))
        t0 = time.time()
        a, low, high = loo_auc(torch.from_numpy(feat[use, 3:]), (d.yaw.values[use] > 0).astype(np.int64),
                               d.episode.values[use], 0, args.steps)
        print(f"known answer 1, {lo}-{hi} m: n {len(use)}, actor fold {a:.3f} ({low:.2f}-{high:.2f}), "
              f"recorded {known:.3f}  [{time.time() - t0:.0f} s]", flush=True)
        assert abs(a - known) <= 0.03, "the reader does not return the recorded AUC"

    data, n = load(args.prefix + ".pano")
    assert n > 0, "header v1: re-export with the current probe"
    count = min(args.limit, len(data)) if args.limit else len(data)
    enc = actor_encoder(args.actor)
    t0 = time.time()
    before, after, head = [], [], []
    for i in range(0, count, 128):
        chunk = data[i:min(i + 128, count)]
        b, a = encode(enc, torch.from_numpy(np.array(chunk["p"]).reshape(-1, C, H, W)).to(dev))
        before.append(b)
        after.append(a)
        head.append(np.array(chunk["h"][:, :5]))
    before, after, head = torch.cat(before), torch.cat(after), np.concatenate(head)
    print(f"encoded {count} panoramas in {time.time() - t0:.1f} s")

    # known answer 2: the rebuilt encoder returns the exported features
    key = pd.DataFrame(feat[:, :3], columns=["episode", "step", "tank"]).assign(row=np.arange(len(feat)))
    rows = pd.DataFrame(head[:, :3], columns=["episode", "step", "tank"]).merge(key, how="left").row.values
    assert not np.isnan(rows).any(), "a panorama has no exported feature row"
    exported = feat[rows.astype(int), 3:]
    gap = np.abs(after.numpy() - exported).max()
    corr = np.corrcoef(after.numpy().ravel(), exported.ravel())[0, 1]
    print(f"known answer 2: rebuilt vs exported panorama features, max gap {gap:.3f}, correlation {corr:.5f}")
    assert gap < 0.05 and corr > 0.9999, "the rebuilt encoder is not the actor's"
    if args.limit:
        return

    episode, step, dist, yaw = head[:, 0], head[:, 1], head[:, 3], head[:, 4]
    off = (step >= 10) & (np.abs(yaw) >= 30) & (np.abs(yaw) <= 150)
    out = []
    for lo, hi in BANDS:
        use = np.flatnonzero(off & (dist >= lo) & (dist < hi))
        label = (yaw[use] > 0).astype(np.int64)
        row = {"band": f"{lo}-{hi} m", "n": len(use)}
        for name, x, k in (("actor fold", after[use], 0), ("refit fold 4", before[use], 4),
                           ("refit fold 32", before[use], 32)):
            t0 = time.time()
            a, low, high = loo_auc(x, label, episode[use], k, args.steps)
            row[name] = f"{a:.3f} ({low:.2f}-{high:.2f})"
            print(f"{row['band']} {name}: {row[name]}  [{time.time() - t0:.0f} s]", flush=True)
        out.append(row)
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
