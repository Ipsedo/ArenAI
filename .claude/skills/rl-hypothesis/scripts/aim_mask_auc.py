"""Aim mask stage 1: does the supervised mask find the enemy in the main view, per distance?

Input: probe export `--aim_mask <file>` (rows: episode, step, tank, nearest enemy in the main
field in m or -1, then logits, labels, weights over the rows x columns grid).
Positive score: max logit over the labelled cells of a frame, bucketed by the nearest in-field
enemy distance (the labelled cells may belong to a farther enemy too). Negatives: logits of the
cells labelled 0 with weight 1, pooled over all frames.
Usage: aim_mask_auc.py <aim_mask.bin> [rows] [columns]
"""

import sys

import numpy as np
import pandas as pd

BUCKETS = [(0, 60), (60, 100), (100, 200), (200, 400), (400, 800)]


def auc(score, target):
    r = pd.Series(score).rank().values
    n1 = target.sum()
    n0 = len(target) - n1
    return (r[target].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main(path, rows=8, columns=16):
    cells = rows * columns
    data = np.fromfile(path, dtype=np.float32).reshape(-1, 4 + 3 * cells)
    distance = data[:, 3]
    logits, labels, weights = (data[:, 4 + k * cells : 4 + (k + 1) * cells] for k in range(3))

    labelled = labels > 0.5
    negatives = logits[(~labelled) & (weights > 0.5)]
    negatives = np.random.default_rng(0).choice(negatives, min(200000, len(negatives)), replace=False)
    thresholds = {fp: np.quantile(negatives, 1 - fp) for fp in (0.01, 0.001)}

    has = labelled.any(1)
    peak = np.where(labelled, logits, -np.inf).max(1)
    print(f"{len(data)} frames, {has.mean():.3f} with a labelled cell, {len(negatives)} negative cells")
    print("bucket m   n+     AUC    hit@1%FP  hit@0.1%FP")
    for lo, hi in BUCKETS:
        sel = has & (distance >= lo) & (distance < hi)
        p = peak[sel]
        if len(p) == 0:
            print(f"{lo:3d}-{hi:<4d} {0:6d}")
            continue
        a = auc(np.r_[p, negatives], np.r_[np.ones(len(p), bool), np.zeros(len(negatives), bool)])
        print(
            f"{lo:3d}-{hi:<4d} {len(p):6d}  {a:.3f}  {(p > thresholds[0.01]).mean():.2f}"
            f"      {(p > thresholds[0.001]).mean():.2f}"
        )


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:]))
