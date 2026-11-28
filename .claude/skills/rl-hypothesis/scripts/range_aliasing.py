"""Does the liquid cell know the target range? Linear decoding of near (< 100 m) vs far (>= 200 m).

Usage: range_aliasing.py <prefix> [<prefix> ...]   (prefix = probe --output without .csv;
       needs <prefix>.features and <prefix>.aim_mask from --features / --aim_mask, aim-mask agents)
Population: rows whose best target is within 5° of the gun axis (all, then armed only).
Inputs: cell output h, spatial softmax s (the cell's view input), mask logits, mask mass sum(sigmoid).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from seen_vs_stop import auc, cv_auc  # noqa: E402

CELLS = 8 * 16


def load(prefix):
    d = pd.read_csv(prefix + ".csv", sep=";")
    feat = np.fromfile(prefix + ".features", dtype=np.float32)
    feat = feat.reshape(len(d), feat.size // len(d))
    mask = np.fromfile(prefix + ".aim_mask", dtype=np.float32).reshape(len(d), 4 + 3 * CELLS)
    for a in (feat, mask):
        assert (a[:, 0] == d.episode.values).all() and (a[:, 1] == d.step.values).all()
        assert (a[:, 2] == d.tank.values).all()
    spatial = feat[:, -3:]
    h = feat[:, 3:-3]
    logits = mask[:, 4:4 + CELLS]
    return d, h, spatial, logits


def report(prefix):
    d, h, spatial, logits = load(prefix)
    mass = (1 / (1 + np.exp(-logits))).sum(1, keepdims=True)
    groups = (d.episode.values * 1000 + d.tank.values).astype(int)
    aligned = d.best_angle.values < 5.0
    near = d.best_distance.values < 100.0
    far = d.best_distance.values >= 200.0
    inputs = {"h (cell output)": h, "s (spatial softmax)": spatial, "mask logits": logits,
              "mask mass": mass, "h shuffled label": h}
    print(f"# {prefix}  rows {len(d)}  h dim {h.shape[1]}")
    for name, pop in (("aligned", aligned), ("aligned & armed", aligned & (d.can_fire.values > 0))):
        pos, neg = pop & far, pop & near
        print(f"{name}: far {pos.sum()}  near {neg.sum()}")
        for label, x in inputs.items():
            if label.endswith("shuffled label"):
                rng = np.random.default_rng(1)
                sel = np.where(pos | neg)[0]
                perm = rng.permutation(sel)
                p2, n2 = np.zeros_like(pos), np.zeros_like(neg)
                p2[perm[:pos.sum()]] = True
                n2[perm[pos.sum():]] = True
                a, n = cv_auc(x, p2, n2, groups)
            else:
                a, n = cv_auc(x, pos, neg, groups)
            print(f"  {label:22s} AUC {a:.3f}")
        sel = pos | neg
        print(f"  {'mask mass (raw)':22s} AUC {auc(-mass[sel, 0], far[sel]):.3f}")


if __name__ == "__main__":
    for prefix in sys.argv[1:]:
        report(prefix)
