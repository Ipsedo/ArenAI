"""From what duration does holding fire off target pay? One hold per tank and episode, several lengths in one export.

Input: a probe export played with --fire_under N --fire_under_tanks K --fire_hold_seconds A B ... (<prefix>.csv with
fire_hold_seconds and fire_blocked, <prefix>_rewards.csv, <prefix>_shots.csv).
Every tank, held or free, is read from the same moment: its first shot at N degrees or more, blocked on a held tank,
fired on a free one. Nothing the hold changes comes before it, so the tanks compare from there.
Output per hold length: held - free from that moment on, mean +- se over episodes, of the discounted return, the
hits, the kills and the shells fired. The return is read raw and adjusted: less its linear fit, on the free tanks, on
the tank's state at that moment (critic value, shells, angle, distance, step).
Known answers, printed first: shots fired at N degrees or more inside a hold (0), the last blocked shot per length
(under the length), hits of the shots file against the rewards file's, the free tanks' return from the first decision
(an ungated world's); and per length the difference under lengths shuffled within the episode (0 within its sd).
Usage: hold_duration_pay.py <prefix> --fire_under 5 [--gamma 0.998] [--decision_seconds 0.1]
"""

import argparse

import numpy as np
import pandas as pd

KEYS = ["episode", "tank"]
LENGTH = "fire_hold_seconds"
FREE = -1.0


def first_off_target_shots(decisions, fire_under):
    """One row per tank-episode with such a shot: its first shot at fire_under degrees or more, fired or blocked."""
    d = decisions
    shot = (d.can_fire > 0) & ((d.fire > 0) | (d.fire_blocked > 0)) & (d.best_angle >= fire_under)
    first = d[shot].sort_values("step").groupby(KEYS).first()
    return first.rename(columns={"step": "start"})


def from_start(first, rewards, gamma):
    """Each tank-episode with what it earns from its first off-target shot on."""
    r = rewards.merge(first[["start"]], left_on=KEYS, right_index=True)
    r = r[r.step >= r.start]
    r = r.assign(ret=r.reward * gamma ** (r.step - r.start))
    earned = r.groupby(KEYS).agg(ret=("ret", "sum"), hits=("hits", "sum"), kills=("kill", "sum"),
                                 fired=("fired", "sum"))
    return first.join(earned).reset_index()


def adjusted_return(table):
    """Return less its linear fit on the state at the first off-target shot, fitted on the free tanks."""
    x = np.column_stack([np.ones(len(table)), table.value, table.shells, table.shells ** 2, np.log(table.best_angle),
                         table.best_distance, np.minimum(table.start, 100)])
    free = (table[LENGTH] == FREE).to_numpy()
    fit, *_ = np.linalg.lstsq(x[free], table.ret.to_numpy()[free], rcond=None)
    return table.ret - x @ fit


def held_minus_free(table, column, seconds):
    """Mean over episodes of (held mean - free mean), its se over episodes, the number of held tank-episodes."""
    means = table.groupby(["episode", LENGTH])[column].mean().unstack()
    difference = (means[seconds] - means[FREE]).dropna()
    count = int((table[LENGTH] == seconds).sum())
    return difference.mean(), difference.std(ddof=1) / np.sqrt(len(difference)), count


def shuffled_difference(table, column, seconds, rng, draws=100):
    """Mean and sd of held_minus_free under lengths permuted within each episode."""
    ordered = table.sort_values("episode", kind="stable")
    lengths = ordered[LENGTH].to_numpy()
    values = []
    for _ in range(draws):
        permuted = lengths[np.lexsort((rng.random(len(ordered)), ordered.episode))]
        values.append(held_minus_free(ordered.assign(**{LENGTH: permuted}), column, seconds)[0])
    return float(np.mean(values)), float(np.std(values, ddof=1))


def inside_holds(decisions, first, decision_seconds):
    """Decisions of the held tanks from their first off-target shot until their time is up."""
    d = decisions.merge(first[["start"]], left_on=KEYS, right_index=True)
    d = d.assign(since=(d.step - d.start) * decision_seconds)
    return d[(d[LENGTH] >= 0) & (d.since >= 0) & (d.since < d[LENGTH] - 1e-3)]


def main(args):
    decisions = pd.read_csv(args.prefix + ".csv", sep=";", usecols=KEYS + [
        "step", "best_angle", "best_distance", "can_fire", "shells", "fire", "value", LENGTH, "fire_blocked"])
    rewards = pd.read_csv(args.prefix + "_rewards.csv", sep=";")
    shots = pd.read_csv(args.prefix + "_shots.csv", sep=";")
    first = first_off_target_shots(decisions, args.fire_under)

    held = inside_holds(decisions, first, args.decision_seconds)
    leaks = (held.best_angle >= args.fire_under) & (held.can_fire > 0) & (held.fire > 0)
    last_blocked = held[held.fire_blocked > 0].groupby(LENGTH).since.max().round(2).to_dict()
    whole = (rewards.reward * args.gamma ** rewards.step).groupby([rewards.episode, rewards.tank]).sum()
    free = whole[decisions.groupby(KEYS)[LENGTH].first() == FREE].groupby("episode").mean()
    print(f"episodes {decisions.episode.nunique()}, "
          f"mean length {rewards.groupby('episode').step.max().mean() + 1:.0f} decisions")
    print(f"shots at {args.fire_under:g} degrees or more inside a hold: {int(leaks.sum())}")
    print(f"blocked shots {int((decisions.fire_blocked > 0).sum())}, of which inside a hold "
          f"{int((held.fire_blocked > 0).sum())}; last one, seconds after the first, by hold length: {last_blocked}")
    print(f"hits, shots file {int((shots.hit > 0).sum())} against rewards file {int(rewards.hits.sum())}")
    print(f"free tanks' return from the first decision: {free.mean():.3f} +- {free.sem():.3f}")

    table = from_start(first, rewards, args.gamma)
    table["ret_adjusted"] = adjusted_return(table)
    rng = np.random.default_rng(0)
    print("hold s;tanks held;return adjusted;return raw;hits;kills;shells fired;shuffled return adjusted mean +- sd")
    for seconds in sorted(s for s in table[LENGTH].unique() if s != FREE):
        cells = [held_minus_free(table, c, seconds) for c in ("ret_adjusted", "ret", "hits", "kills", "fired")]
        null_mean, null_sd = shuffled_difference(table, "ret_adjusted", seconds, rng)
        print(f"{seconds:g};{cells[0][2]};" + ";".join(f"{mean:+.3f}+-{se:.3f}" for mean, se, _ in cells)
              + f";{null_mean:+.3f}+-{null_sd:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix")
    parser.add_argument("--fire_under", type=float, default=5.0)
    parser.add_argument("--gamma", type=float, default=0.998)
    parser.add_argument("--decision_seconds", type=float, default=0.1)
    main(parser.parse_args())
