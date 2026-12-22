"""Removal test T1 of correction A of the flank turn (developer, 2026-12-16), replayed on 570's exports (no launch).

Usage: hit_pay_redistribution_replay.py [--probes outputs/train_570_ppo_liquid/probes] [--window 30]
A: the hit pay 3 delta_k of a shell k that lands on an enemy leaves its landing decision and goes to the decisions
s in W_k (the `window` decisions of the tank life before its firing decision f) in proportion to
max(0, e_s - e_{s+1}), e_s the 3D angle between the gun axis at s (turret and gun, rebuilt from the chassis attitude)
and the gun axis at f, the axis of the real trajectory that hit (relief, gravity and lead included); e_f = 0. With no
closing in W_k the pay stays at the landing. delta_k = the landing decision's hit pay split equally between the
hitting shells landing there. Every other term of the run's reward is kept.
Credit and cells of `dense_candidates_replay.py` (turn, fire) and `judge_validation.py` (corrected lay).
Rule (plan `2026-12-16_dense-reward` T1, stated before reading), a cell passes at a save when all episodes are beyond
2 se in its direction and both parities have its sign:
  S3     turn 0-60, 60-100 (instant or held), lambda-return            > +2 at save_36 and at save_9 or save_19
  S2     corrected lay 0-60, 60-100, one step                          > +2 at save_9 and save_19, where the oracle is
  kept   fire aligned < 100 m, lambda-return                           > +2 at save_36 and at save_9 or save_19
Known answers first (stop if not met): the run's reward on the known export (`dense_candidates_replay.known_answer`);
the oracle income -|y_{t+1}| / 180 passes the turn cells and the corrected lay one step at save_19.
Exposes `start_rewards(d, s, ground, event, gamma)` for `start_retest.py`: A (3D) and its first form (flat) on the event reward.
"""

import argparse

import numpy as np

from dense_candidates_replay import EXPORTS, KNOWN, cells, credits, frame, known_answer, load
from judge_validation import corrected_lay
from muzzle_shot_removal import KEY, gun_axis
from probe_shots import read_shots
from replacement_reward_replay import backward_sum

import pandas as pd

TURN = ("turn 0-60", "turn 60-100")
LAY = ("lay* 0-60", "lay* 60-100")
WINDOW = 30


def redistributed(d, shots, base, window, flat=False, share=1.0):
    """`base` with A per row, and diagnostics; `shots` the `_shots.csv` frame; `share` the fraction of the pay moved, the
    rest stays at the landing. `flat`: the first form, W_k the `window` decisions up to the landing,
    e_s the flat angle between the gun's heading and the bearing of the enemy hit (the living enemy whose bearing at f
    is nearest the gun's heading)."""
    axis = gun_axis(d)
    heading = np.degrees(np.arctan2(axis[:, 0], axis[:, 2]))
    by_step = {k: v for k, v in d.groupby(["episode", "step"]).indices.items()}
    _, end, _, _ = frame(d)
    life = np.concatenate([[0], np.cumsum(end[:-1].astype(int))])
    row = pd.Series(np.arange(len(d)), index=pd.MultiIndex.from_frame(d[KEY + ["step"]]))
    s = shots[shots.hit > 0]
    f_rows = row.reindex(pd.MultiIndex.from_frame(s[KEY + ["fire_step"]])).values
    l_rows = row.reindex(pd.MultiIndex.from_frame(s[KEY + ["land_step"]])).values
    ok = ~np.isnan(f_rows) & ~np.isnan(l_rows)
    f_rows, l_rows = f_rows[ok].astype(int), l_rows[ok].astype(int)
    hit = d.hit.values.astype(float)
    n_at_land = np.bincount(l_rows, minlength=len(d))
    pay = 3.0 * hit[l_rows] / n_at_land[l_rows]
    r = np.asarray(base, float).copy()
    kept, moved, yaw_share, first_e = 0, [], [], []
    for f, land, p in zip(f_rows, l_rows, pay):
        top = land if flat else f
        lo = top
        while lo > top - window and lo > 0 and life[lo - 1] == life[top]:
            lo -= 1
        rows = np.arange(lo, top + 1)
        if flat:
            ep, tk = d.episode.values[f], d.tank.values[f]
            mates = by_step[(ep, d.step.values[f])]
            mates = mates[d.tank.values[mates] != tk]
            if len(mates) == 0:
                kept += 1
                continue
            bear = np.degrees(np.arctan2(d.position_x.values[mates] - d.position_x.values[f],
                                         d.position_z.values[mates] - d.position_z.values[f]))
            target = d.tank.values[mates[np.argmin(np.abs((bear - heading[f] + 180) % 360 - 180))]]
            e = np.full(len(rows), np.nan)
            for i, r_ in enumerate(rows):
                m = by_step.get((ep, d.step.values[r_]))
                m = m[d.tank.values[m] == target] if m is not None else []
                if len(m):
                    b_ = np.degrees(np.arctan2(d.position_x.values[m[0]] - d.position_x.values[r_],
                                               d.position_z.values[m[0]] - d.position_z.values[r_]))
                    e[i] = abs((heading[r_] - b_ + 180) % 360 - 180)
            e = np.nan_to_num(e, nan=0.0)
        else:
            e = np.degrees(np.arccos(np.clip(axis[rows] @ axis[f], -1, 1)))
        close = np.maximum(0.0, e[:-1] - e[1:])
        if close.sum() <= 0:
            kept += 1
            continue
        r[land] -= share * p
        r[rows[:-1]] += share * p * close / close.sum()
        moved.append(p)
        first_e.append(e[0])
        yaw_e = np.abs((heading[rows] - heading[rows[-1]] + 180) % 360 - 180)
        yaw_share.append(np.maximum(0, yaw_e[:-1] - yaw_e[1:]).sum() / close.sum())
    diag = (len(pay), kept, float(np.sum(moved)), float(np.median(first_e)) if first_e else np.nan,
            float(np.median(yaw_share)) if yaw_share else np.nan, int((~ok).sum()))
    return r, diag


def start_rewards(d, s, ground, event, gamma):
    """{A, A flat: the event reward with the whole hit pay moved}."""
    return {"A": redistributed(d, s, event, WINDOW)[0], "A flat": redistributed(d, s, event, WINDOW, flat=True)[0]}


def one(v, sign=1):
    return np.isfinite(v[0]) and sign * v[0] > 2 and sign * v[1] > 0 and sign * v[2] > 0


def fmt(c):
    return "/".join(f"{v:+.1f}" for v in c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", default="outputs/train_570_ppo_liquid/probes")
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--flat", action="store_true", help="first form: flat heading toward the enemy hit, up to landing")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    args = ap.parse_args()
    decay = args.gamma * args.lam
    if not known_answer(f"{args.probes}/{KNOWN}", decay):
        return
    res = {}
    for name, prefix in EXPORTS:
        if "1000" in name:
            continue
        path = f"{args.probes}/{prefix}"
        d = load(path)
        _, end, lives, parities = frame(d)
        r_a, (n, kept, moved, e0, ys, lost) = redistributed(d, read_shots(path + "_shots.csv"), d.reward.values, args.window,
                                                            args.flat)
        err = d.yaw.abs().values / 180.0
        oracle = -np.where(end, err, np.r_[err[1:], 0.0])
        cs = cells(d, end)
        cs = {k: v for k, v in cs.items() if k.startswith(("turn", "fire al <100"))}
        lay, _ = corrected_lay(d, end)
        run = d.reward.values.astype(float)
        out = {}
        for lab, rew in (("oracle", oracle), ("run", run), ("A", r_a)):
            c = credits(backward_sum(rew, decay, end), cs, lives, parities)
            c.update({k: v for k, v in credits(backward_sum(rew, 0.0, end), lay, lives, parities).items()})
            out[lab] = c
        res[name] = out
        print(f"##### {name}  hitting shells {n} (unmatched {lost}), pay kept at landing {kept}, pay moved {moved:.1f},"
              f" median angle at window start {e0:.1f} deg, median turret share of the closing {ys:.2f}")
        print(f"  {'cell':<20}{'oracle':>17}{'run':>17}{'A':>17}{'n':>8}")
        for k, (_, m) in {**cs, **lay}.items():
            print(f"  {k + (' (1 step)' if k.startswith('lay') else ''):<20}"
                  + "".join(f"{fmt(out[lab][k]):>17}" for lab in ("oracle", "run", "A")) + f"{int(m.sum()):>8}")
    o19 = res["save_19"]["oracle"]
    t0 = all(one(o19[k]) or one(o19[k.replace('turn', 'turn held')]) for k in TURN) and all(one(o19[k]) for k in LAY)
    print(f"##### T0 oracle at save_19 (turn, lay one step) -> {'met' if t0 else 'NOT MET'}")
    if not t0:
        return
    a = {s: res[s]["A"] for s in ("save_36", "save_9", "save_19")}
    turn = lambda c, k: one(c[k]) or one(c[k.replace("turn", "turn held")])
    verdict = {
        "S3 turn": all(turn(a["save_36"], k) and (turn(a["save_9"], k) or turn(a["save_19"], k)) for k in TURN),
        "S2 lay": all(one(a[s][k]) for s in ("save_9", "save_19") for k in LAY
                      if one(res[s]["oracle"][k])),
        "trigger kept": one(a["save_36"]["fire al <100"])
        and (one(a["save_9"]["fire al <100"]) or one(a["save_19"]["fire al <100"])),
    }
    print("##### T1 verdict of A: " + "  ".join(f"{k}: {'passes' if v else 'fails'}" for k, v in verdict.items()))


if __name__ == "__main__":
    main()
