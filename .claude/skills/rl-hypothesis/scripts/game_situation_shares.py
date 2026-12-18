"""How often idea A's situations occur: training rules (probe CSV) against game rules (match tanks CSV).

Per living-tank decision: flank-only (nearest enemy 45-135 deg off the gun, no enemy within 22.5 deg of the axis)
under 60 / 100 m, and the nearest enemy beyond 100 / 150 m. Probe rows from step 10.
Usage: game_situation_shares.py <run_dir> <save> <probe_tag> <match_tag> [<match_tag> ...]
e.g. outputs/train_570_ppo_liquid 36 side500 n32_side320 side500 side1000
"""
import sys

import pandas as pd


def shares(nearest, abs_yaw, best_angle, label):
    flank = abs_yaw.between(45, 135) & (best_angle > 22.5)
    print(f"{label:28s} n={len(nearest):7d}  flank-only <60 m {((nearest < 60) & flank).mean():.3f}"
          f"  <100 m {((nearest < 100) & flank).mean():.3f}  nearest >100 m {(nearest > 100).mean():.3f}"
          f"  >150 m {(nearest > 150).mean():.3f}  median nearest {nearest.median():.0f} m")


run, save, probe_tag, *match_tags = sys.argv[1:]
p = pd.read_csv(f"{run}/probes/save_{save}_{probe_tag}.csv", sep=None, engine="python")
p = p[p.step >= 10]
shares(p.distance, p.yaw.abs(), p.best_angle, f"probe {probe_tag}")
for tag in match_tags:
    d = pd.read_csv(f"{run}/matches/save_{save}_{tag}_tanks.csv", sep=";")
    d = d[d.alive == 1]
    shares(d.nearest_distance, d.nearest_yaw.abs(), d.best_angle, f"match {tag}")
