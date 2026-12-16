"""Positive control of the removal test (T1): can any reward make its turn and fine-lay cells pass? (no launch)

Usage: judge_positive_control.py [--probes outputs/train_570_ppo_liquid/probes]
Same exports, cells, credit (slope of the gun noise on the critic-free return, se robust inside a tank life, episodes
all / even / odd) and rule as `dense_candidates_replay.py`. Oracle rewards, built from the exported bearing of the
nearest enemy `yaw` (deg, one frame late), paid at every decision:
  income   r_t = -|yaw_{t+1}| / 180          the error the decision leaves, the most direct aim reward possible
  potential r_t = (|yaw_t| - |yaw_{t+1}|) / 180  the same closure paid as a difference (gamma 1)
Each is read on the lambda-return of the run (gamma 0.998, lambda 0.95) and on the one-step return (decay 0).
If the income fails the lay cells on the lambda-return while passing them one step, the test cannot credit a fine lay
whatever the reward: its verdict on those cells says nothing about the candidate.
"""

import argparse

import numpy as np

from dense_candidates_replay import EXPORTS, cells, credits, frame, load, passes
from replacement_reward_replay import backward_sum

CELLS = ("turn 0-60", "turn 60-100", "lay 0-60", "lay 60-100", "lay 100-150", "lay 150-250")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", default="outputs/train_570_ppo_liquid/probes")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    args = ap.parse_args()
    for name, prefix in EXPORTS:
        d = load(f"{args.probes}/{prefix}")
        _, end, lives, parities = frame(d)
        err = d.yaw.abs().values / 180.0
        nxt = np.where(end, err, np.r_[err[1:], 0.0])
        rewards = {"income": -nxt, "potential": err - nxt}
        cs = cells(d, end)
        sigma = d.sigma_canon_x[(d.shells > 0).values & (d.yaw.abs() < 5).values].median()
        print(f"##### {name}  {prefix}  median sigma canon_x within 5 deg {sigma:.3f}")
        print(f"  {'cell':<14}" + "".join(f"{r + ' ' + h:>22}" for r in rewards for h in ("lambda", "one-step")))
        res = {}
        for r, v in rewards.items():
            for h, decay in (("lambda", args.gamma * args.lam), ("one-step", 0.0)):
                res[(r, h)] = credits(backward_sum(v.astype(float), decay, end), cs, lives, parities)
        for cell in CELLS:
            row = []
            for key in res:
                c = res[key]
                sign = "y" if passes(c, cell, +1) else "."
                row.append(f"{'/'.join(f'{x:+.1f}' for x in c[cell])} {sign}")
            print(f"  {cell:<14}" + "".join(f"{x:>22}" for x in row))


if __name__ == "__main__":
    main()
