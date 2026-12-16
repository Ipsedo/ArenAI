"""The reward ideas of 2026-12-15 / 16 judged by the removal test read at the start of a training (no launch).

Usage: start_retest.py --nodecor <prefix> --decor <prefix> [--only 1 4 ...] [--heightmap ...]
Exports of `start_evaluator_validation.py`: run 576 save_0 (untrained actor and critic), side 500, one per arena
(<prefix>.csv, _rewards.csv, _shots.csv). Each idea's script exposes `start_rewards(d, s, ground, event, gamma)` ->
{candidate: reward per row of d}; d the decisions sorted by tank life with velocities, s the shells, event the
event reward (3 hit + kill + received + death, coefficients fitted on the nodecor export).
Advantage: GAE(gamma, lambda) on r / sigma_R with the exported untrained critic. Cells kept by the positive control
(`start_positive_control.py`): aligned shot (fire < 2 deg, < 100 m), flank turn 0-60 and 60-100 m (or held).
Decision rule written before (plan 2026-12-16_start-evaluator-retest): a candidate passes iff, on both exports, the
aligned shot and its idea's target cells are above +2 se on all episodes with both halves > 0.
"""

import argparse
import importlib
import sys

import numpy as np
import pandas as pd

from dense_candidates_replay import KEY, cells, credits, frame, load, passes, velocities
from muzzle_shot_removal import table_q
from potential_placement_critic_replay import sigma_r
from replacement_reward_replay import backward_sum
from weighted_potential_replay import Ground

COMPONENTS = ("hit", "kill", "received", "death")
SHOT = "fire al <100"
TURN = ("turn 0-60", "turn 60-100")
KEPT = (SHOT,) + TURN + tuple(c.replace(" ", " held ", 1) for c in TURN)
# enemy health removed per landed hit, as in 570's `save_36_reward_ideas.md`
HIT_HEALTH = 0.17


def idea_1(d, s, ground, event, gamma):
    """Rebuilt from 570's `save_36_reward_ideas.md`: each replaces the whole reward."""
    q = table_q(d.copy(), s.copy())[0].q.values
    dealt = HIT_HEALTH * d.groupby(KEY).hits.cumsum().values
    return {"f(2q-1)": d.fired.values * (2 * q - 1), "aD": (d.shells > 0).values * dealt}


# idea: (title, module exposing start_rewards or None for idea_1, target cells)
IDEAS = {
    1: ("muzzle-judged shot / armed rent, whole rewards", None, (SHOT,)),
    2: ("muzzle-judged shot added to the event reward", "muzzle_shot_removal", (SHOT,)),
    3: ("dense simulated-shot note + shell cost at landing", "dense_shot_shell_cost_replay", (SHOT,)),
    4: ("three whole dense rewards, round 1", "dense_candidates_replay", TURN),
    5: ("five whole dense rewards, round 2", "dense_round2_replay", TURN),
    6: ("hit pay handed back to the angle-closing decisions", "hit_pay_redistribution_replay", TURN),
    7: ("half / half + real-trajectory potential", "flank_turn_potential_replay", TURN),
    8: ("income vs potential vs both", "flank_turn_income_vs_potential_replay", TURN),
    9: ("potential in the reward vs in the advantage", "potential_placement_critic_replay", TURN),
    10: ("fire-cell label check, 561 / 574 / 575 rewards rebuilt", "judge_validation", (SHOT,)),
}


def load_start(prefix):
    """Decisions (sorted by tank life, velocities, components) and shells of a start export."""
    d = load(prefix)
    d[["fired", "hits"]] = d[["fired", "hits"]].fillna(0)
    velocities(d)
    s = pd.read_csv(prefix + "_shots.csv", sep=";")
    s["hit"] = s.group_hits / s.group_size
    return d, s


def event_coefficients(d):
    x = np.stack([d[c].values.astype(float) for c in COMPONENTS], 1)
    coef, *_ = np.linalg.lstsq(x, d.reward.values.astype(float), rcond=None)
    print(f"  event fit on nodecor: {dict(zip(COMPONENTS, np.round(coef, 3)))},"
          f" max |residual| {np.abs(d.reward.values - x @ coef).max():.2e}")
    return coef


class Judge:
    """Credit of the kept cells under a reward, on one start export."""

    def __init__(self, d, g, decay):
        self.g, self.decay = g, decay
        cut, self.end, self.lives, self.parities = frame(d)
        v = d.value.values.astype(float)
        self.v = v
        self.v_next = np.where(cut, 0.0, np.where(self.end, v, np.r_[v[1:], 0.0]))
        self.cells = {k: x for k, x in cells(d, self.end).items() if k in KEPT}

    def __call__(self, r):
        delta = r / sigma_r(r, self.g, self.end) + self.g * self.v_next - self.v
        return credits(backward_sum(delta, self.decay, self.end), self.cells, self.lives, self.parities)


def fmt(c):
    return "/".join(f"{x:+.1f}" for x in c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodecor", required=True)
    ap.add_argument("--decor", required=True)
    ap.add_argument("--only", nargs="*", type=int)
    ap.add_argument("--heightmap", default="resources/heightmap/heightmap6.png")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    args = ap.parse_args()
    g, decay = args.gamma, args.gamma * args.lam
    ground = Ground(args.heightmap)
    ideas = {k: v for k, v in IDEAS.items() if not args.only or k in args.only}
    exports = {n: load_start(p) for n, p in (("nodecor", args.nodecor), ("decor", args.decor))}
    coef = event_coefficients(exports["nodecor"][0])
    verdicts = {}
    for name, (d, s) in exports.items():
        judge = Judge(d, g, decay)
        event = np.stack([d[c].values.astype(float) for c in COMPONENTS], 1) @ coef
        print(f"##### {name}: {d.episode.nunique()} episodes, {len(d)} decisions, {len(s)} shells")
        print(f"  {'candidate':<34}" + "".join(f"{c:>22}" for c in (SHOT,) + TURN))
        ref = judge(event)
        print(f"  {'(known answer) event':<34}" + "".join(
            f"{fmt(ref[c]):>22}" for c in (SHOT,) + TURN))
        for k, (title, module, targets) in ideas.items():
            build = idea_1 if module is None else importlib.import_module(module).start_rewards
            print(f"  -- idea {k}: {title}")
            for cand, r in build(d, s, ground, event, g).items():
                o = judge(np.asarray(r, float))
                ok = all(passes(o, c, +1) for c in dict.fromkeys((SHOT,) + targets))
                verdicts.setdefault((k, cand), []).append(ok)
                print(f"  {cand:<34}" + "".join(f"{fmt(o[c]):>22}" for c in (SHOT,) + TURN)
                      + f"   {'passes' if ok else 'fails'}")
    print("##### verdict (passes on both exports)")
    for (k, cand), v in verdicts.items():
        print(f"  idea {k:<3} {cand:<34} {'PASSES' if all(v) else 'fails'}")


if __name__ == "__main__":
    sys.exit(main())
