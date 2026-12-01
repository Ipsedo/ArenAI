"""Is the bearing of the nearest enemy linearly decodable from the actor's encodings?

Usage: panorama_bearing_decoding.py <probe prefix>...
Needs <prefix>.csv, <prefix>.features (--features: head inputs then main-view encoding) and
<prefix>.panorama (--panorama_features: actor panorama encoding). Cross-validated by tank-episode.
Tasks, on the nearest living enemy (yaw deg in the gun frame, the frame of the panorama):
  side  : left vs right, |yaw| in [30, 150] — off the main field
  rear  : |yaw| > 120 vs |yaw| < 60
Controls: main-view encoding (blind to the off-field), shuffled labels (chance).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from seen_vs_stop import cv_auc  # noqa: E402

BANDS = ((0, 60), (60, 100), (100, 200), (200, 400))
# rows per class kept by the decoder
CAP = 6000


def rows(path, d):
    a = np.fromfile(path, dtype=np.float32)
    a = a.reshape(len(d), a.size // len(d))
    assert (a[:, 0] == d.episode.values).all() and (a[:, 1] == d.step.values).all()
    assert (a[:, 2] == d.tank.values).all()
    return a[:, 3:]


def report(prefix, neurons=128):
    d = pd.read_csv(prefix + ".csv", sep=";")
    feat = rows(prefix + ".features", d)
    inputs = {
        "panorama encoding": rows(prefix + ".panorama", d),
        "head inputs": feat[:, :neurons],
        "main-view encoding": feat[:, neurons:],
    }
    groups = (d.episode.values * 1000 + d.tank.values).astype(int)
    yaw, dist = d.yaw.values, d.distance.values
    off = (np.abs(yaw) >= 30) & (np.abs(yaw) <= 150)
    rng = np.random.default_rng(0)
    shuffled = rng.permutation(yaw > 0)

    print("#####", Path(prefix).name, {k: v.shape[1] for k, v in inputs.items()})
    print("task band_m n " + " | ".join(inputs) + " | shuffled labels (panorama encoding)")
    for lo, hi in BANDS:
        band = (dist >= lo) & (dist < hi)
        tasks = {
            "side": (band & off & (yaw > 0), band & off & (yaw < 0)),
            "rear": (band & (np.abs(yaw) > 120), band & (np.abs(yaw) < 60)),
        }
        for name, (pos, neg) in tasks.items():
            cells = [cv_auc(x, pos, neg, groups, cap=CAP)[0] for x in inputs.values()]
            chance = cv_auc(
                inputs["panorama encoding"],
                band & off & shuffled,
                band & off & ~shuffled,
                groups,
                cap=CAP,
            )[0]
            print(
                f"{name} {lo}-{hi} {int(pos.sum() + neg.sum())} "
                + " | ".join(f"{c:.3f}" for c in cells)
                + f" | {chance:.3f}"
            )


if __name__ == "__main__":
    for p in sys.argv[1:]:
        report(p)
