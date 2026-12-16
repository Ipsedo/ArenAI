"""Is the income B, the potential, or both needed for the flank turn? (developer, 2026-12-16), on 570 (no launch).

Usage: flank_turn_income_vs_potential_replay.py [--probes outputs/train_570_ppo_liquid/probes]
Rewards replayed, added to the run's reward: b I + c F on a grid of (b, c),
  Phi = -eps / pi toward the nearest enemy on the real trajectory (`flank_turn_potential_replay.potentials`)
  I   = Phi_{t+1} (income B on the real trajectory, paid at every decision, 0 after the end)
  F   = gamma Phi_{t+1} (1 - end) - Phi_t (potential)
and B in its archived form, I = -|y_{t+1}| / 180 on the exported yaw error to the nearest (flat), alone.
Credit, cells and rule of `hit_pay_redistribution_replay.py`; `fire 20 off` read too (a bias would show there).
Verdict per reward: turn (S3), corrected lay one step (S2), aligned shot kept.
Exposes `start_rewards(d, s, ground, event, gamma)` for `start_retest.py`: the whole grid and flat B, on the event reward.
"""

import argparse

import numpy as np

from dense_candidates_replay import EXPORTS, KNOWN, cells, credits, frame, known_answer, load, velocities
from flank_turn_potential_replay import SAVES, potentials
from hit_pay_redistribution_replay import LAY, TURN, one
from judge_validation import corrected_lay
from replacement_reward_replay import backward_sum
from weighted_potential_replay import Ground

INCOME = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
POTENTIAL = (0.0, 3.0, 5.0, 7.0, 10.0)
SHOWN = ("turn 0-60", "turn held 0-60", "turn 60-100", "turn held 60-100", "fire al <100", "fire 20 off")


def rewards(d, ground, base, gamma, end):
    """{(b, c): base + b I + c F, ("flat", b): base + b I_flat} per row."""
    phi = potentials(d, ground)["nearest"]
    nxt = np.where(end, 0.0, np.r_[phi[1:], 0.0])
    income, shaping = nxt, gamma * nxt - phi
    err = d.yaw.abs().values / 180.0
    flat = -np.where(end, 0.0, np.r_[err[1:], 0.0])
    out = {(b, c): base + b * income + c * shaping for b in INCOME for c in POTENTIAL}
    out.update({("flat", b): base + b * flat for b in INCOME[1:]})
    return out


def label(k):
    return f"flat B b {k[1]:g}" if k[0] == "flat" else f"b {k[0]:g} c {k[1]:g}"


def start_rewards(d, s, ground, event, gamma):
    _, end, _, _ = frame(d)
    return {label(k): v for k, v in rewards(d, ground, np.asarray(event, float), gamma, end).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", default="outputs/train_570_ppo_liquid/probes")
    ap.add_argument("--heightmap", default="resources/heightmap/heightmap6.png")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    args = ap.parse_args()
    decay = args.gamma * args.lam
    if not known_answer(f"{args.probes}/{KNOWN}", decay):
        return
    ground = Ground(args.heightmap)
    res = {}
    for name, prefix in EXPORTS:
        if name not in SAVES:
            continue
        d = load(f"{args.probes}/{prefix}")
        velocities(d)
        _, end, lives, parities = frame(d)
        cs = {k: v for k, v in cells(d, end).items() if k in SHOWN}
        lay, _ = corrected_lay(d, end)
        out = {}
        for k, rew in rewards(d, ground, d.reward.values.astype(float), args.gamma, end).items():
            o = credits(backward_sum(rew, decay, end), cs, lives, parities)
            o.update(credits(backward_sum(rew, 0.0, end), lay, lives, parities))
            out[k] = o
        res[name] = out
        print(f"##### {name}: all-episode se, rows = income weight b, columns = potential weight c")
        for cell in SHOWN + LAY:
            print(f"  {cell:<18}" + "".join(f"{'c ' + format(c, 'g'):>8}" for c in POTENTIAL))
            for b in INCOME:
                print(f"  {'  b ' + format(b, 'g'):<18}" + "".join(f"{out[(b, c)][cell][0]:>+8.1f}" for c in POTENTIAL))
            print(f"  {'  flat B':<18}" + "".join(f"{out[('flat', b)][cell][0]:>+8.1f}" for b in INCOME[1:])
                  + "   (b = " + ", ".join(f"{b:g}" for b in INCOME[1:]) + ")")
    turn = lambda c, k: one(c[k]) or one(c[k.replace("turn", "turn held")])
    print("##### T1 verdict: turn / lay one step / aligned shot kept (y passes, . fails)")
    for k in res["save_36"]:
        a = {s: res[s][k] for s in SAVES}
        v = (all(turn(a["save_36"], t) and (turn(a["save_9"], t) or turn(a["save_19"], t)) for t in TURN),
             all(one(a[s][t]) for s in ("save_9", "save_19") for t in LAY),
             one(a["save_36"]["fire al <100"]) and (one(a["save_9"]["fire al <100"]) or one(a["save_19"]["fire al <100"])))
        print(f"  {label(k):<16} " + "".join("y" if x else "." for x in v))


if __name__ == "__main__":
    main()
