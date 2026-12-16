"""Positive control of the start evaluator: can an oracle aim reward pass its turn and lay cells? (no launch)

Usage: start_positive_control.py --nodecor <prefix> --decor <prefix>
Exports and advantage of `start_evaluator_validation.py`: run 576 save_0 (untrained actor and critic), side 500, one
export per arena; GAE(gamma, lambda) on r / sigma_R with the exported untrained critic; the corrected lay one step on
the TD error. Oracle reward, paid at every decision, from the exported bearing of the nearest enemy `yaw` (deg):
  income   r_t = -|yaw_{t+1}| / 180      the error the decision leaves
Decision rule written before (plan 2026-12-16_start-evaluator-retest, E3): a turn or lay cell is kept for the re-test
iff the income passes it on both exports (all episodes > +2 se, both halves > 0; a turn / lay cell passes on itself
or its held version). A cell it fails is dropped: the evaluator cannot credit it at the start whatever the reward.
"""

import argparse
import sys

import numpy as np

from dense_candidates_replay import cells, credits, frame, load, passes
from hit_pay_redistribution_replay import one
from judge_validation import corrected_lay
from potential_placement_critic_replay import sigma_r
from replacement_reward_replay import backward_sum

CELLS = ("turn 0-60", "turn 60-100", "lay 0-60", "lay 60-100")
LAY = ("lay* 0-60", "lay* 60-100")


def read(name, prefix, g, decay):
    d = load(prefix)
    cut, end, lives, parities = frame(d)
    err = d.yaw.abs().values / 180.0
    r = -np.where(end, err, np.r_[err[1:], 0.0])
    v = d.value.values.astype(float)
    v_next = np.where(cut, 0.0, np.where(end, v, np.r_[v[1:], 0.0]))
    delta = r / sigma_r(r, g, end) + g * v_next - v
    cs = {k: x for k, x in cells(d, end).items() if k.startswith(("turn", "lay"))}
    o = credits(backward_sum(delta, decay, end), cs, lives, parities)
    o.update(credits(delta, corrected_lay(d, end)[0], lives, parities))
    print(f"##### {name}: {d.episode.nunique()} episodes, {len(d)} rows")
    verdict = {}
    for c in CELLS:
        held = c.replace(" ", " held ", 1)
        verdict[c] = passes(o, c, +1)
        print(f"  {c:<12} {'/'.join(f'{x:+.1f}' for x in o[c])}   held {'/'.join(f'{x:+.1f}' for x in o[held])}"
              f"   {'passes' if verdict[c] else 'fails'}")
    for c in LAY:
        verdict[c] = one(o[c])
        print(f"  {c:<12} {'/'.join(f'{x:+.1f}' for x in o[c])}   {'passes' if verdict[c] else 'fails'}")
    return verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodecor", required=True)
    ap.add_argument("--decor", required=True)
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    args = ap.parse_args()
    g, decay = args.gamma, args.gamma * args.lam
    res = {n: read(n, p, g, decay) for n, p in (("nodecor", args.nodecor), ("decor", args.decor))}
    print("##### kept for the re-test (income passes on both exports)")
    for c in CELLS + LAY:
        print(f"  {c:<12} {'kept' if all(r[c] for r in res.values()) else 'dropped'}")


if __name__ == "__main__":
    sys.exit(main())
