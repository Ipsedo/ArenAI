"""Read arenai_agent_panorama_gradients JSON (--projected groups): does the run's whole actor step turn the gun toward
the nearest enemy, per parameter group and target bucket?

Usage: step_projection.py <file.json> [<file.json> ...]
Per rollout, the Adam first-order change of the target (canon yaw mu toward the nearest, row mean) along:
  canon yaw @oracle / @shuffled : control (oracle > 5 se, shuffled within 2 se)
  canon yaw @run                : the turn credit alone
  canon yaw @run by row bucket  : which rows push it (off-field buckets, in-field)
  other heads @run, entropy     : the rest of the same step
  total                         : sum of every head @run + entropy = the trainer's actor step (first order, epoch 1)
Cell: mean (t = mean / se over rollouts).
"""

import json
import sys

import numpy as np

TARGETS = ("off_0_60", "off_60_100", "off_100_200", "in_0_100")
HEADS = ("canon_x", "canon_y", "drive", "fire", "zoom")
ROW_BUCKETS = ("off_0_60", "off_60_100", "off_100_200", "off_200_inf", "in_0_100")


def rollouts(cell, term):
    return np.array(cell[term]["adam_dz_rollouts"])


def lines(cell):
    out = [(f"canon_x @{a}", rollouts(cell, f"pg_canon_x@{a}")) for a in ("oracle", "shuffled", "run")]
    out += [(f"  rows {b}", rollouts(cell, f"pg_canon_x_{b}@run")) for b in ROW_BUCKETS]
    others = sum(rollouts(cell, f"pg_{h}@run") for h in HEADS[1:])
    out += [("other heads @run", others), ("entropy", rollouts(cell, "entropy"))]
    out.append(("total", rollouts(cell, "pg_canon_x@run") + others + rollouts(cell, "entropy")))
    return out


def fmt(x):
    se = x.std(ddof=1) / np.sqrt(len(x))
    return f"{x.mean():+10.2f} ({x.mean() / se:+5.1f})"


def main(paths):
    for path in paths:
        data = json.load(open(path))
        print(f"##### {path.split('/')[-1]}  rows {data['rows']:.0f}, rollouts {len(data['rollout_rows'])}")
        for group, out in data["groups"].items():
            targets = [t for t in TARGETS if t in out]
            print(f"\n## group {group} ({out['values']} values)   target rows: "
                  + "  ".join(f"{t} {data['target_rows'][t]:.0f}" for t in targets))
            print("term".ljust(22) + "".join(t.rjust(22) for t in targets))
            for k, (name, _) in enumerate(lines(out[targets[0]])):
                print(name.ljust(22) + "".join(fmt(lines(out[t])[k][1]).rjust(22) for t in targets))


if __name__ == "__main__":
    main(sys.argv[1:])
