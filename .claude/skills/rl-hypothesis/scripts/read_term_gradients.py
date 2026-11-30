"""Read arenai_agent_trigger_gradients JSON: per target, each term's Adam projection as mean ± se over rollouts.

Usage: read_term_gradients.py <target>[,<target>...] <file.json> [<file.json> ...]
Columns: one per file; cell = mean (t = mean / se, positive rollouts / rollouts). Counterfactual terms (@c) skipped.
"""

import json
import sys

import numpy as np


def main(targets, paths):
    data = [json.load(open(p)) for p in paths]
    labels = [p.split("outputs/")[-1].replace("_ppo_liquid/probes", "").replace(".json", "") for p in paths]
    for target in targets.split(","):
        print(f"\n## {target}   rows / mean: " + "  ".join(
            f"{d['target_rows'][target]:.0f} / {d['target_mean'][target]:+.3f}" for d in data))
        print("term".ljust(24) + "".join(label[-34:].rjust(36) for label in labels))
        for term in data[0][target]:
            if "@" in term:
                continue
            line = term.ljust(24)
            for d in data:
                a = np.array(d[target][term]["adam_dz_rollouts"])
                se = a.std(ddof=1) / np.sqrt(len(a))
                line += f"{a.mean():+11.1f} ({a.mean() / se:+5.1f}, {int((a > 0).sum()):2d}/{len(a)})".rjust(36)
            print(line)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
