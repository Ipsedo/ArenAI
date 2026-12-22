"""Hit and kill pay credited to the decision that fired the shell, judged by the start evaluator (no launch).

Usage: fire_step_pay_replay.py [--gamma G] [--lam L] <name>=<prefix>:<lo>:<hi> [...]
Exports of an untrained save (<prefix>.csv, _rewards.csv with components, _shots.csv); <lo>-<hi> the range band (m)
of the aligned-shot cell read on that export (fire noise, gun within 2 deg and 5 deg of the nearest enemy, ready).
Rewards compared:
  event             3 hit + kill + received + death, each paid at the decision where it happens
  fire-step (fifo)  the hit and kill pay of a landing moved to the shot `_shots.csv` gives it. The probe pops a
                    tank's pending shots first in, first out, so a hit landing before an older miss is given to
                    the older shot; shells of one tank landing on the same decision share the pay equally
  fire-step         the pay of a hit landing at decision L moved to the tank's shot fired at t < L whose flight
                    L - t matches the range of the enemy the gun was laid on at t (`rematch`); no match: unmoved
Advantage and rule of `start_retest.Judge`: GAE(gamma, lambda) on r / sigma_R with the exported critic, credit =
slope of the fire noise, se robust within a tank life; passes above +2 se with both halves > 0.
Also printed: E[A | fired] - E[A | held] in the cell, and (gamma lambda)^k over the paid shells, k their flight.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from dense_candidates_replay import KEY, credits, frame
from potential_placement_critic_replay import sigma_r
from replacement_reward_replay import backward_sum

COMPONENTS = ("hit", "kill", "received", "death")
# as the code pays them (train_environment.cpp, jolt_enemy_tank.cpp); received and death are exported negative
COEF = np.array([3.0, 1.0, 1.0, 1.0])
COLS = KEY + ["step", "distance", "yaw", "best_angle", "best_distance", "can_fire", "shells", "p_fire", "fire",
              "value"]
# metres a shell covers per decision (250 m/s, 0.1 s) and the flight window, in decisions, of a matching shot
PER_DECISION = 25.0
MATCH = (-1.5, 0.5)
LOOK_BACK = 60


def load(prefix):
    d = pd.read_csv(prefix + ".csv", sep=";", usecols=COLS)
    d = d.merge(pd.read_csv(prefix + "_rewards.csv", sep=";"), on=KEY + ["step"], how="left")
    cols = ["reward", "done", "truncated", "fired", "hits"] + list(COMPONENTS)
    d[cols] = d[cols].fillna(0)
    return d.sort_values(KEY + ["step"]).reset_index(drop=True), pd.read_csv(prefix + "_shots.csv", sep=";")


def rematch(d):
    """Rows of the hit landings, and per landing the row of the shot it is given to (-1: none matches)."""
    life = d.episode.values.astype(np.int64) * 1000 + d.tank.values
    step, fired = d.step.values, d.fired.values > 0
    angle, flight = d.best_angle.values, d.best_distance.values / PER_DECISION
    land = np.flatnonzero(d.hit.values > 0)
    shot = np.full(len(land), -1)
    for j, row in enumerate(land):
        lo = row
        while lo > 0 and life[lo - 1] == life[row] and step[row] - step[lo - 1] <= LOOK_BACK:
            lo -= 1
        c = np.arange(lo, row)
        c = c[fired[c]]
        gap = step[row] - step[c] - flight[c]
        c = c[(gap >= MATCH[0]) & (gap <= MATCH[1])]
        if len(c):
            shot[j] = c[np.argmin(angle[c])]
    return land, shot


def fifo(d, s):
    """Per shell of `_shots.csv` with both rows in d: its landing row, its fire row, the shells sharing the landing."""
    row = pd.Series(np.arange(len(d)), index=pd.MultiIndex.from_frame(d[KEY + ["step"]]))
    land = row.reindex(pd.MultiIndex.from_frame(s[KEY + ["land_step"]])).values
    fire = row.reindex(pd.MultiIndex.from_frame(s[KEY + ["fire_step"]])).values
    ok = ~np.isnan(land) & ~np.isnan(fire)
    return land[ok].astype(int), fire[ok].astype(int), s.group_size.values[ok]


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
    land, shot = rematch(d)
    ok = shot >= 0
    f_land, f_fire, f_size = fifo(d, s)
    single = pd.Series(f_fire[f_size == 1], index=f_land[f_size == 1])
    both = [(a, single[b]) for a, b in zip(shot[ok], land[ok]) if b in single.index]
    flight = d.step.values[land[ok]] - d.step.values[shot[ok]]
    print(f"##### {name}: {d.episode.nunique()} episodes, {len(d)} decisions, hit landings {len(land)},"
          f" matched to a shot {ok.mean():.2f}; fifo gives the same shot {np.mean([a == b for a, b in both]):.2f},"
          f" an older one {np.mean([a > b for a, b in both]):.2f} (n {len(both)})")
    print(f"  flight of the matched hits: median {np.median(flight):.0f} decisions, p90 {np.percentile(flight, 90):.0f},"
          f" 8 and more {np.mean(flight >= 8):.2f}; mean (gamma lambda)^k {np.mean(decay ** flight):.3f}")
    rewards = {"event": event,
               "fire-step (fifo)": event + moved(len(d), pay, f_land, f_fire, 1.0 / f_size),
               "fire-step": event + moved(len(d), pay, land[ok], shot[ok], 1.0)}
    cut, end, lives, parities = frame(d)
    v = d.value.values.astype(float)
    v_next = np.where(cut, 0.0, np.where(end, v, np.r_[v[1:], 0.0]))
    u, fire = (d.fire - d.p_fire).values, (d.fire > 0.5).values
    ready = ((d.shells > 0) & (d.step >= 10) & (d.can_fire > 0.5)).values & ~end
    advantage = {k: backward_sum(r / sigma_r(r, g, end) + g * v_next - v, decay, end) for k, r in rewards.items()}
    for width in (2, 5):
        m = ready & (d.yaw.abs() < width).values & (d.distance >= lo).values & (d.distance < hi).values
        print(f"  fire < {width} deg, {lo:.0f}-{hi:.0f} m: n {int(m.sum())}, fired {int((m & fire).sum())}")
        for k, a in advantage.items():
            c = credits(a, {"cell": (u, m)}, lives, parities)["cell"]
            gap = a[m & fire].mean() - a[m & ~fire].mean()
            print(f"    {k:<18} credit {fmt(c)} se   fired - held {gap:+.3f}   sd of A in the cell {a[m].std():.3f},"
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
