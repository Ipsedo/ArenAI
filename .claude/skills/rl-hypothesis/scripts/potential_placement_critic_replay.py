"""The real-trajectory aim potential in the reward or in the advantage, read on PPO's advantage with 570's critic.

Usage: potential_placement_critic_replay.py [--probes outputs/train_570_ppo_liquid/probes]
Asked by the developer (2026-12-16): « rejoue les deux placements avec le critique de 570 » and the weight c.
Advantage as `LiquidPpoTrainer::compute_gae` (no launch): rewards / sigma_R (`ReturnScaler`: sigma_R = sd of the
discounted return accumulated from the life's start, estimated on the export), delta = r' + gamma V' (1 - cut) - V
with V the exported critic value (a truncation bootstraps on V_t, the closing value not exported), GAE(gamma lambda).
F = gamma Phi' (1 - end) - Phi, Phi the nearest-enemy real-trajectory potential (`flank_turn_potential_replay`).
  run         GAE(r / sigma_R)
  reward c    GAE((r + c F) / sigma_R) with the run's critic: start of a training, the critic has not learned Phi
              (a critic that has learned it gives back `run` exactly: V - c Phi / sigma_R cancels F, Ng 1999)
  advantage c GAE(r / sigma_R) + c F / sigma_R (the 2026-12-05 form, critic on the event return)
Credit = slope of the gesture's noise on the advantage, se robust inside a tank life; turn and fire on the advantage,
corrected lay on delta (one step). Rule of `hit_pay_redistribution_replay.py`. Share = var of the part c F adds to the
advantage / var of the advantage. Known answer: the run's advantage slope on the critic-free return (value fit).
Exposes `start_rewards(d, s, ground, event, gamma)` for `start_retest.py`: `reward c` on the event reward only (`advantage c`
adds to the advantage, not to the reward).
"""

import argparse

import numpy as np

from dense_candidates_replay import EXPORTS, KNOWN, cells, credits, frame, known_answer, load, velocities
from flank_turn_potential_replay import SAVES, potentials
from hit_pay_redistribution_replay import LAY, TURN, one
from judge_validation import corrected_lay
from replacement_reward_replay import backward_sum
from weighted_potential_replay import Ground

WEIGHTS = (1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0)
SHOWN = ("turn 0-60", "turn held 0-60", "turn 60-100", "turn held 60-100", "fire al <100", "fire 20 off")


def sigma_r(r, gamma, end):
    acc, out = 0.0, np.zeros(len(r))
    for i in range(len(r)):
        acc = gamma * acc + r[i]
        out[i] = acc
        if end[i]:
            acc = 0.0
    return out.std()


def shaping(d, ground, gamma, end):
    """F = gamma Phi' (1 - end) - Phi per row, Phi the nearest-enemy real-trajectory potential."""
    phi = potentials(d, ground)["nearest"]
    return gamma * np.where(end, 0.0, np.r_[phi[1:], 0.0]) - phi


def in_reward(r, F, c):
    return r + c * F


def start_rewards(d, s, ground, event, gamma):
    _, end, _, _ = frame(d)
    F = shaping(d, ground, gamma, end)
    return {f"reward {c:g}": in_reward(np.asarray(event, float), F, c) for c in WEIGHTS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", default="outputs/train_570_ppo_liquid/probes")
    ap.add_argument("--heightmap", default="resources/heightmap/heightmap6.png")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    args = ap.parse_args()
    g, decay = args.gamma, args.gamma * args.lam
    if not known_answer(f"{args.probes}/{KNOWN}", decay):
        return
    ground = Ground(args.heightmap)
    res = {}
    for name, prefix in EXPORTS:
        if name not in SAVES:
            continue
        d = load(f"{args.probes}/{prefix}")
        velocities(d)
        cut, end, lives, parities = frame(d)
        F = shaping(d, ground, g, end)
        r = d.reward.values.astype(float)
        s = sigma_r(r, g, end)
        v = d.value.values.astype(float)
        v_next = np.where(cut, 0.0, np.where(end, v, np.r_[v[1:], 0.0]))

        def gae(rew):
            delta = rew / s + g * v_next - v
            return backward_sum(delta, decay, end), delta

        a_run, d_run = gae(r)
        fit = np.polyfit(backward_sum(r / s, g, end) - backward_sum(r / s, g, end).mean(), v - v.mean(), 1)[0]
        print(f"##### {name}: sigma_R {s:.3f}, critic slope on the scaled return {fit:.2f},"
              f" corr {np.corrcoef(backward_sum(r / s, g, end), v)[0, 1]:.2f}")
        advs = {"run": (a_run, d_run)}
        share = {}
        for c in WEIGHTS:
            a, dl = gae(in_reward(r, F, c))
            advs[f"reward {c:g}"] = (a, dl)
            share[f"reward {c:g}"] = np.var(a - a_run) / np.var(a)
            a2 = a_run + c * F / s
            advs[f"advantage {c:g}"] = (a2, d_run + c * F / s)
            share[f"advantage {c:g}"] = np.var(c * F / s) / np.var(a2)
        cs = {k: v_ for k, v_ in cells(d, end).items() if k in SHOWN}
        lay, _ = corrected_lay(d, end)
        out = {}
        for k, (a, dl) in advs.items():
            o = credits(a, cs, lives, parities)
            o.update(credits(dl, lay, lives, parities))
            out[k] = o
        res[name] = out
        print(f"  {'reading':<15}{'share':>7}" + "".join(f"{c:>18}" for c in SHOWN + LAY))
        for k in advs:
            print(f"  {k:<15}{share.get(k, 0):>7.3f}" + "".join(
                f"{'/'.join(f'{x:+.1f}' for x in out[k][c]):>18}" for c in SHOWN + LAY))
    turn = lambda c, k: one(c[k]) or one(c[k.replace("turn", "turn held")])
    print("##### T1 verdict: turn / lay one step / aligned shot kept (y passes, . fails)")
    for k in res["save_36"]:
        a = {s_: res[s_][k] for s_ in SAVES}
        v_ = (all(turn(a["save_36"], t) and (turn(a["save_9"], t) or turn(a["save_19"], t)) for t in TURN),
              all(one(a[s_][t]) for s_ in ("save_9", "save_19") for t in LAY),
              one(a["save_36"]["fire al <100"]) and (one(a["save_9"]["fire al <100"]) or one(a["save_19"]["fire al <100"])))
        print(f"  {k:<15} " + "".join("y" if x else "." for x in v_))


if __name__ == "__main__":
    main()
