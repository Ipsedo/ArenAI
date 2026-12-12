"""Capacity bench, dense labels: can the agent's PanoramaEncoder locate enemies by bearing column?

Usage: bench_panorama_columns.py <panoramas.bin (header v2)> <out.csv> [--epochs 20] [--seeds 3] [--time_slice]
       [--pool 1 2 4] [--conditions trained frozen]
Labels: for each of the 64 encoder columns (5.6 deg), 1 when a living enemy within --label_range m has its bearing
there (line of sight not checked), from the positions in the export header; bearing sign checked against the
exported nearest-enemy yaw. Readout shared by every column (1x1 over the 4 fold channels), so one detector is
learned for all bearings. Conditions: `trained` (encoder from scratch) and `frozen` (random encoder).
--pool k: the panorama averaged over k x k blocks and repeated back to its size (same framing, 1/k of the
pixels per side), one run per k. Resolution reading: AUC at k = 2 lower than at k = 1 by >= 0.05 in a band
under 200 m => resolution still counts there; by < 0.02 in every band => plateau.
Split by episode (last quarter held out). Metric: AUC, positive columns by distance band of their enemy against
columns with no living enemy at any distance.
Reading: trained AUC >= 0.9 below 100 m => pixels + architecture locate enemies (bottleneck = learning signal);
<= 0.7 => perception blocks first. Reference: 2026-11-26 bench, 512x32, AUC 0.95 below 100 m.
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from bench_panorama_frame import PanoramaEncoder
from panorama_export import C, H, W, bearing_sign, column_of, enemy_bearings, load

COLUMNS = 64
BANDS = [(0, 60), (60, 100), (100, 200), (200, 400)]


def roc_auc(positive, negative):
    """Mann-Whitney AUC, ties counted half."""
    if len(positive) == 0 or len(negative) == 0:
        return float("nan")
    ranks = pd.Series(np.r_[positive, negative]).rank().values
    return (ranks[: len(positive)].sum() - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("panoramas")
    ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--label_range", type=float, default=200.0)
    ap.add_argument("--time_slice", action="store_true", help="time one epoch and exit")
    ap.add_argument("--pool", type=int, nargs="+", default=[1])
    ap.add_argument("--conditions", nargs="+", default=["trained", "frozen"], choices=["trained", "frozen"])
    args = ap.parse_args()
    dev = "cuda"

    data, n = load(args.panoramas)
    assert n > 0, "header v1: no positions, re-export with the current probe"
    h = np.asarray(data["h"])
    sign, err = bearing_sign(h, n)
    print(f"records {len(h)}, tanks {n}, bearing sign {sign:+d}, median |error| vs nearest yaw {err:.2f} deg")
    assert err < 3, "bearings from positions disagree with the exported nearest yaw"

    yaw, dist = enemy_bearings(h, n, sign)
    col = column_of(np.nan_to_num(yaw), COLUMNS)
    rows = np.repeat(np.arange(len(h))[:, None], n, 1)
    live = ~np.isnan(dist)
    target = np.zeros((len(h), COLUMNS), np.float32)
    near = live & (dist < args.label_range)
    target[rows[near], col[near]] = 1
    # distance of the nearest living enemy per column, inf when empty
    col_dist = np.full((len(h), COLUMNS), np.inf)
    np.minimum.at(col_dist, (rows[live], col[live]), dist[live])

    episodes = h[:, 0]
    test = episodes >= np.quantile(np.unique(episodes), 0.75)
    train_i, test_i = np.flatnonzero(~test), np.flatnonzero(test)
    print(f"train {len(train_i)}, test {len(test_i)}, positive columns {target.mean():.4f}")
    pano = torch.from_numpy(np.array(data["p"]).reshape(-1, C, H, W))
    target_t = torch.from_numpy(target)
    td = col_dist[test_i]

    rows_out = []
    for cond, pool in [(c, k) for c in args.conditions for k in args.pool]:
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            enc, readout = PanoramaEncoder().to(dev), nn.Conv1d(4, 1, 1).to(dev)
            params = list(readout.parameters()) + (list(enc.parameters()) if cond == "trained" else [])
            opt = torch.optim.Adam(params, lr=args.lr)
            pos_weight = torch.tensor((1 - target.mean()) / target.mean(), device=dev)
            t0 = time.time()

            def logits(idx):
                x = pano[idx].to(dev).float()
                if pool > 1:
                    x = F.interpolate(F.avg_pool2d(x, pool), scale_factor=pool, mode="nearest")
                return readout(enc(x).view(len(idx), 4, COLUMNS))[:, 0]

            for epoch in range(1, (1 if args.time_slice else args.epochs) + 1):
                for idx in np.array_split(rng.permutation(train_i), max(1, len(train_i) // args.batch)):
                    loss = F.binary_cross_entropy_with_logits(
                        logits(idx), target_t[idx].to(dev), pos_weight=pos_weight)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                if args.time_slice:
                    dt = time.time() - t0
                    print(f"one epoch {dt:.1f} s => {args.epochs} epochs x {args.seeds} seeds x 2 conditions "
                          f"{dt * args.epochs * args.seeds * 2 / 60:.1f} min")
                    return
                if epoch % 5 == 0:
                    with torch.no_grad():
                        score = torch.cat([logits(test_i[k:k + 256]).cpu()
                                           for k in range(0, len(test_i), 256)]).numpy()
                    row = dict(cond=cond, pool=pool, seed=seed, epoch=epoch, loss=loss.item(),
                               minutes=(time.time() - t0) / 60)
                    empty = np.isinf(td)
                    for lo, hi in BANDS:
                        pos = (td >= lo) & (td < hi)
                        row[f"auc_{lo}_{hi}"] = roc_auc(score[pos], score[empty])
                        row[f"n_{lo}_{hi}"] = int(pos.sum())
                    print(row, flush=True)
                    rows_out.append(row)
                    pd.DataFrame(rows_out).to_csv(args.out, sep=";", index=False)


if __name__ == "__main__":
    main()
