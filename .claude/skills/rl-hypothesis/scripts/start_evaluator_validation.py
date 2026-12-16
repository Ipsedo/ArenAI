"""The removal test read on an untrained policy: does it tell 570's reward (learned to hit) from 576's (did not)?

Usage: start_evaluator_validation.py --nodecor <prefix> --decor <prefix> [--heightmap ...]
Asked by the developer (2026-12-16): « valide-le sur 570 et 576 au départ », the two changes of 576 told apart.
Exports: run 576 save_0 (untrained actor and critic), side 500, train rules, one per arena:
  nodecor  probe built at e6564a71^ (base = 570's reward less its aim potential, decor as in 570)
  decor    probe built at fd9f338e (576's code: decor in the tanks' square, reward with the coded potential)
Rewards replayed on each export:
  event    base event reward, from the exported components (coefficients fitted on the nodecor export, whose reward
           is the event reward alone)
  576      event + 7 F, F = gamma Phi' (1 - end) - Phi, Phi the nearest-enemy real-trajectory potential replayed by
           `flank_turn_potential_replay.potentials` (terrain only, no decor or wreck clearance)
  576 code event + the export's own shaping (reward - event), decor export only: the coded potential, decor included
Advantage as `potential_placement_critic_replay` (GAE on r / sigma_R, the exported untrained critic), cells of
`dense_candidates_replay.cells` and the corrected lay one step; rule `hit_pay_redistribution_replay.one`.
Decision rule written before: valid iff, on an export, `event` passes the aligned shot (fire < 2 deg, < 100 m) and
`576` does not. Event fails ⟹ no power at the start; both pass ⟹ the evaluator does not separate them.
Arena effect: `event` nodecor vs `event` decor.
"""

import argparse
import sys

import numpy as np

from dense_candidates_replay import cells, credits, frame, load, velocities
from flank_turn_potential_replay import potentials
from hit_pay_redistribution_replay import LAY, TURN, one
from judge_validation import corrected_lay
from potential_placement_critic_replay import sigma_r
from replacement_reward_replay import backward_sum
from weighted_potential_replay import Ground

C = 7.0
COMPONENTS = ("hit", "kill", "received", "death")
SHOWN = ("fire al <100", "fire 20 off") + TURN + ("turn held 0-60", "turn held 60-100")


def event_coefficients(d):
    x = np.stack([d[c].values.astype(float) for c in COMPONENTS], 1)
    coef, *_ = np.linalg.lstsq(x, d.reward.values.astype(float), rcond=None)
    resid = d.reward.values - x @ coef
    print(f"  event fit on nodecor: {dict(zip(COMPONENTS, np.round(coef, 3)))}, max |residual| {np.abs(resid).max():.2e}")
    return coef


def read(name, prefix, coef, ground, g, decay):
    d = load(prefix)
    velocities(d)
    cut, end, lives, parities = frame(d)
    event = np.stack([d[c].values.astype(float) for c in COMPONENTS], 1) @ coef
    phi = potentials(d, ground)["nearest"]
    F = g * np.where(end, 0.0, np.r_[phi[1:], 0.0]) - phi
    rewards = {"event": event, "576": event + C * F}
    own = d.reward.values.astype(float) - event
    if np.abs(own).max() > 1e-4:
        rewards["576 code"] = event + own
        ok = np.isfinite(F) & (np.abs(own) > 0)
        print(f"  coded shaping vs replayed 7F: corr {np.corrcoef(own[ok], C * F[ok])[0, 1]:.2f}")
    v = d.value.values.astype(float)
    v_next = np.where(cut, 0.0, np.where(end, v, np.r_[v[1:], 0.0]))
    cs = {k: x for k, x in cells(d, end).items() if k in SHOWN}
    lay, _ = corrected_lay(d, end)
    print(f"##### {name}: {d.episode.nunique()} episodes, {int((d.hit > 0).sum())} hit rows,"
          f" n aligned < 100 m {int(cs['fire al <100'][1].sum())}")
    out = {}
    for k, r in rewards.items():
        s = sigma_r(r, g, end)
        delta = r / s + g * v_next - v
        a = backward_sum(delta, decay, end)
        o = credits(a, cs, lives, parities)
        o.update(credits(delta, lay, lives, parities))
        share = np.var(r - event) / np.var(r) if k != "event" else 0.0
        out[k] = o
        print(f"  {k:<9} share {share:.2f}  " + "  ".join(
            f"{c} {'/'.join(f'{x:+.1f}' for x in o[c])}" for c in SHOWN + LAY))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodecor", required=True)
    ap.add_argument("--decor", required=True)
    ap.add_argument("--heightmap", default="resources/heightmap/heightmap6.png")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    args = ap.parse_args()
    g, decay = args.gamma, args.gamma * args.lam
    ground = Ground(args.heightmap)
    coef = event_coefficients(load(args.nodecor))
    res = {n: read(n, p, coef, ground, g, decay) for n, p in (("nodecor", args.nodecor), ("decor", args.decor))}
    print("##### verdict, aligned shot (all episodes > +2 se, both halves > 0)")
    for n, o in res.items():
        ev, pot = one(o["event"]["fire al <100"]), one(o["576"]["fire al <100"])
        verdict = "valid" if ev and not pot else ("no power" if not ev else "does not separate")
        print(f"  {n:<8} event {'passes' if ev else 'fails'}, 576 {'passes' if pot else 'fails'} -> {verdict}")


if __name__ == "__main__":
    sys.exit(main())
