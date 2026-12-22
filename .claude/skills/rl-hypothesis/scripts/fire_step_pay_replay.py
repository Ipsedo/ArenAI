"""Hit and kill pay credited to the decision that fired the shell, judged by the start evaluator (no launch).

Usage: fire_step_pay_replay.py [--gamma G] [--lam L] <name>=<prefix>:<lo>:<hi> [...]
Exports of an untrained save (<prefix>.csv, _rewards.csv with components, _shots.csv); <lo>-<hi> the range band (m)
of the aligned-shot cell read on that export (fire noise, gun within 2 deg and 5 deg of the nearest enemy, ready).
Rewards compared:
  event      3 hit + kill + received + death, each paid at the decision where it happens
  fire-step  the hit and kill pay of a landing decision moved to the fire decisions of the shells that hit there
             (`_shots.csv`: `hit`, `land_step`, `fire_step`), split equally between them
Advantage and rule of `start_retest.Judge`: GAE(gamma, lambda) on r / sigma_R with the exported critic, credit =
slope of the fire noise, se robust within a tank life; passes above +2 se with both halves > 0.
Also printed: E[A | fired] - E[A | held] in the cell, (gamma lambda)^k over the hit shells, k their flight, and
`moved`, the credit of the advantage difference fire-step - event: the two rewards share the decisions, so their
difference is read on itself, not as the gap between two credits.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from dense_candidates_replay import KEY, credits, frame
from potential_placement_critic_replay import sigma_r
from probe_shots import read_shots
from replacement_reward_replay import backward_sum

COMPONENTS = ("hit", "kill", "received", "death")
# as the code pays them (train_environment.cpp, jolt_enemy_tank.cpp); received and death are exported negative
COEF = np.array([3.0, 1.0, 1.0, 1.0])
COLS = KEY + ["step", "distance", "yaw", "can_fire", "shells", "p_fire", "fire", "value"]


def load(prefix):
    d = pd.read_csv(prefix + ".csv", sep=";", usecols=COLS)
    d = d.merge(pd.read_csv(prefix + "_rewards.csv", sep=";"), on=KEY + ["step"], how="left")
    cols = ["done", "truncated"] + list(COMPONENTS)
    d[cols] = d[cols].fillna(0)
    return d.sort_values(KEY + ["step"]).reset_index(drop=True), read_shots(prefix + "_shots.csv")


def hit_shells(d, s):
    """Per hit shell of `s` with both rows in d: its landing row, its fire row, the hit shells landing on that row."""
    row = pd.Series(np.arange(len(d)), index=pd.MultiIndex.from_frame(d[KEY + ["step"]]))
    s = s[s.hit > 0]
    land = row.reindex(pd.MultiIndex.from_frame(s[KEY + ["land_step"]])).values
    fire = row.reindex(pd.MultiIndex.from_frame(s[KEY + ["fire_step"]])).values
    ok = ~np.isnan(land) & ~np.isnan(fire)
    land, fire = land[ok].astype(int), fire[ok].astype(int)
    return land, fire, np.bincount(land, minlength=len(d))[land]


def moved(n, pay, land, fire, share):
    shift = np.zeros(n)
    np.add.at(shift, fire, pay[land] * share)
    np.add.at(shift, land, -pay[land] * share)
    return shift


def fmt(c):
    return "/".join(f"{x:+.1f}" for x in c)


def read(name, prefix, lo, hi, g, decay):
    d, s = load(prefix)
    event = np.stack([d[c].values.astype(float) for c in COMPONENTS], 1) @ COEF
    pay = COEF[0] * d.hit.values + COEF[1] * d.kill.values
    land, shot, sharing = hit_shells(d, s)
    paid = np.flatnonzero(pay > 0)
    flight = d.step.values[land] - d.step.values[shot]
    print(f"##### {name}: {d.episode.nunique()} episodes, {len(d)} decisions, hit shells {len(land)},"
          f" paid landings {len(paid)}, with their hit shell in the export {np.isin(paid, land).mean():.2f}")
    print(f"  flight of the hit shells: median {np.median(flight):.0f} decisions, p90 {np.percentile(flight, 90):.0f},"
          f" 8 and more {np.mean(flight >= 8):.2f}; mean (gamma lambda)^k {np.mean(decay ** flight):.3f}")
    rewards = {"event": event, "fire-step": event + moved(len(d), pay, land, shot, 1.0 / sharing)}
    cut, end, lives, parities = frame(d)
    v = d.value.values.astype(float)
    v_next = np.where(cut, 0.0, np.where(end, v, np.r_[v[1:], 0.0]))
    u, fire = (d.fire - d.p_fire).values, (d.fire > 0.5).values
    ready = ((d.shells > 0) & (d.step >= 10) & (d.can_fire > 0.5)).values & ~end
    advantage = {k: backward_sum(r / sigma_r(r, g, end) + g * v_next - v, decay, end) for k, r in rewards.items()}
    for width in (2, 5):
        m = ready & (d.yaw.abs() < width).values & (d.distance >= lo).values & (d.distance < hi).values
        print(f"  fire < {width} deg, {lo:.0f}-{hi:.0f} m: n {int(m.sum())}, fired {int((m & fire).sum())}")
        for k, a in (advantage | {"moved": advantage["fire-step"] - advantage["event"]}).items():
            c = credits(a, {"cell": (u, m)}, lives, parities)["cell"]
            gap = a[m & fire].mean() - a[m & ~fire].mean()
            print(f"    {k:<10} credit {fmt(c)} se   fired - held {gap:+.3f}   sd of A in the cell {a[m].std():.3f},"
                  f" over all decisions {a.std():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exports", nargs="+")
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--lam", type=float, default=0.95)
    args = ap.parse_args()
    for export in args.exports:
        name, rest = export.split("=", 1)
        prefix, lo, hi = rest.rsplit(":", 2)
        read(name, prefix, float(lo), float(hi), args.gamma, args.gamma * args.lam)


if __name__ == "__main__":
    sys.exit(main())
