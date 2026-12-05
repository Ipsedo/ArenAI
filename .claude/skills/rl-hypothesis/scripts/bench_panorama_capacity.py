"""Capacity bench: can the agent's PanoramaEncoder represent the side of an off-field enemy under a strong signal?

Usage: bench_panorama_capacity.py <panoramas.bin> <out.csv> [--epochs 30] [--seeds 3] [--time_slice]
Data: probe `--panoramas` export (format in bench_panorama_frame.py), canon frame as the agent sees it.
Task: s = side of the nearest enemy (sign of its yaw in the gun frame), off field (|yaw| >= 40 deg), < 200 m;
split by episode (last two held out). Supervised logistic loss on a linear readout of the 256 encoder values.
Conditions: `trained` = encoder learned from scratch with the readout; `frozen` = encoder at its random init,
readout only (floor of an untrained encoder, as save_0). Metric: accuracy by distance band on held-out episodes,
and on 2 000 training panoramas.
Reading: trained >= 0.85 below 100 m => pixels + architecture carry the side, the bottleneck is the learning
signal; trained <= 0.65 => perception (resolution, encoder) blocks before any credit question.
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from bench_panorama_frame import BANDS, REC, C, H, W, PanoramaEncoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("panoramas")
    ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--time_slice", action="store_true", help="time one epoch and exit")
    args = ap.parse_args()
    dev = "cuda"

    data = np.memmap(args.panoramas, dtype=REC, mode="r")
    hdr = pd.DataFrame(np.asarray(data["h"]), columns=["episode", "step", "tank", "distance", "yaw", "psi"])
    use = (hdr.distance > 0) & (hdr.distance < 200) & (hdr.yaw.abs() >= 40)
    test_ep = hdr.episode >= hdr.episode.max() - 1
    train_i, test_i = np.flatnonzero(use & ~test_ep), np.flatnonzero(use & test_ep)
    pano = torch.from_numpy(np.array(data["p"]).reshape(-1, C, H, W))
    label = torch.tensor((hdr.yaw.values > 0).astype(np.float32))
    dist = hdr.distance.values[test_i]
    print(f"train {len(train_i)} (right {label[train_i].mean():.3f}), test {len(test_i)} (right {label[test_i].mean():.3f})")

    rows = []
    for cond in ("trained", "frozen"):
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            enc, readout = PanoramaEncoder().to(dev), nn.Linear(256, 1).to(dev)
            params = list(readout.parameters()) + (list(enc.parameters()) if cond == "trained" else [])
            opt = torch.optim.Adam(params, lr=args.lr)
            train_eval = rng.choice(train_i, min(2000, len(train_i)), replace=False)
            t0 = time.time()

            def predict(idx):
                with torch.no_grad():
                    return torch.cat([readout(enc(pano[idx[k:k + 256]].to(dev)))[:, 0].cpu()
                                      for k in range(0, len(idx), 256)])

            for epoch in range(1, (1 if args.time_slice else args.epochs) + 1):
                enc.train(cond == "trained")
                for idx in np.array_split(rng.permutation(train_i), max(1, len(train_i) // args.batch)):
                    logit = readout(enc(pano[idx].to(dev)))[:, 0]
                    loss = F.binary_cross_entropy_with_logits(logit, label[idx].to(dev))
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                if args.time_slice:
                    dt = time.time() - t0
                    print(f"{cond}: one epoch {dt:.1f} s => {args.epochs} epochs x {args.seeds} seeds x 2 conditions "
                          f"{dt * args.epochs * args.seeds * 2 / 60:.1f} min")
                    return
                if epoch % 5 == 0:
                    right = ((predict(test_i) > 0).float() == label[test_i]).numpy()
                    train_acc = ((predict(train_eval) > 0).float() == label[train_eval]).float().mean().item()
                    row = dict(cond=cond, seed=seed, epoch=epoch, loss=loss.item(), train_acc=train_acc,
                               minutes=(time.time() - t0) / 60)
                    for lo, hi in BANDS:
                        m = (dist >= lo) & (dist < hi)
                        row[f"acc_{lo}_{hi}"] = right[m].mean()
                    print(row, flush=True)
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(args.out, sep=";", index=False)


if __name__ == "__main__":
    main()
