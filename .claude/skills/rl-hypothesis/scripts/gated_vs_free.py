"""Does an imposed selective trigger earn more? Gated against free tanks sharing the same episodes or matches.

Input, probe (train rules): an export played with --fire_under (<prefix>.csv with fire_gated, <prefix>_rewards.csv,
<prefix>_shots.csv). Input, match (game rules): an export played with --fire_under (<prefix>_tanks.csv with
fire_held). In both a random half of the tanks fires only under N degrees of an enemy, the other half is free.
Output per quantity: mean per tank of each half, then gated - free as the mean over episodes (or matches) of the
within-episode difference, +- se over episodes, and the same difference under labels shuffled within the episode
(mean and sd over the draws: the known answer, zero within that sd).
Probe quantities: return (sum of gamma^step reward from the episode's first decision), dealt - received (health
fractions), the pay of its own hits and kills (3 hit + kill) before and from decision --window, hits, kills,
shells fired, decisions lived, died. Match quantities: hits, kills, shells fired, alive
at the end, dry at 10 s (among the living).
Known answers, probe: the gated tanks' shots fired at or beyond the gate angle (0 expected), and the shuffled
labels. Printed beside them: the hits of the shots file against the rewards file's (the shots file has no row for
a shell landing after its tank's death or still in flight at the end).
Usage: gated_vs_free.py probe <prefix> --fire_under 5 [--gamma 0.998] [--window 100]
       gated_vs_free.py match <prefix>
"""

import argparse

import numpy as np
import pandas as pd


def paired_difference(table, column, group):
    """Mean over groups of (gated mean - free mean), its se over groups, the number of groups."""
    per = table.groupby([group, "gated"])[column].mean().unstack("gated")
    difference = (per[True] - per[False]).dropna()
    return difference.mean(), difference.std(ddof=1) / np.sqrt(len(difference)), len(difference)


def shuffled_difference(table, column, group, rng, draws=200):
    """Mean and sd of the paired difference under labels permuted within each group."""
    values = []
    for _ in range(draws):
        gated = table.groupby(group)["gated"].transform(lambda x: rng.permutation(x.to_numpy()))
        values.append(paired_difference(table.assign(gated=gated), column, group)[0])
    return float(np.mean(values)), float(np.std(values, ddof=1))


def probe_table(prefix, gamma, window=100):
    keys = ["episode", "tank"]
    d = pd.read_csv(prefix + ".csv", sep=";", usecols=keys + ["step", "fire_gated"])
    r = pd.read_csv(prefix + "_rewards.csv", sep=";")
    r["discounted"] = r.reward * gamma ** r.step
    own = 3 * r.hit + r.kill
    r["own_before"], r["own_from"] = own.where(r.step < window, 0.0), own.where(r.step >= window, 0.0)
    t = d.groupby(keys).agg(gated=("fire_gated", "first"), lived=("step", "size"))
    t = t.join(r.groupby(keys).agg(
        ret=("discounted", "sum"), dealt=("hit", "sum"), received=("received", "sum"), kills=("kill", "sum"),
        hits=("hits", "sum"), fired=("fired", "sum"), died=("death", "min"), own_before=("own_before", "sum"),
        own_from=("own_from", "sum")))
    t["gated"] = t.gated.astype(bool)
    t["dealt_minus_received"] = t.dealt + t.received
    t["died"] = (t.died < 0).astype(float)
    return t.reset_index()


def match_table(prefix, dry_second=10.0):
    keys = ["match", "tank"]
    f = pd.read_csv(prefix + "_tanks.csv", sep=";")
    t = f.groupby(keys).agg(gated=("fire_held", "first"), hits=("hits", "sum"), kills=("kills", "sum"),
                            fired=("fired", "sum"), alive_at_end=("alive", "last"))
    at = f[(f.second - dry_second).abs() == (f.second - dry_second).abs().groupby(f.match).transform("min")]
    at = at[at.alive == 1].set_index(keys).out_of_shells.rename("dry_at_10s")
    t = t.join(at)
    t["gated"] = t.gated.astype(bool)
    return t.reset_index().astype({"alive_at_end": float})


def report(table, columns, group):
    rng = np.random.default_rng(0)
    print(f"quantity;gated;free;gated - free +- se ({group}s);shuffled labels mean +- sd")
    for column in columns:
        t = table.dropna(subset=[column])
        mean, se, n = paired_difference(t, column, group)
        null_mean, null_sd = shuffled_difference(t, column, group, rng)
        print(f"{column};{t[t.gated][column].mean():+.4f};{t[~t.gated][column].mean():+.4f};"
              f"{mean:+.4f}+-{se:.4f} ({n});{null_mean:+.4f}+-{null_sd:.4f}")


def main(args):
    if args.rules == "match":
        report(match_table(args.prefix), ["hits", "kills", "fired", "alive_at_end", "dry_at_10s"], "match")
        return
    t = probe_table(args.prefix, args.gamma, args.window)
    s = pd.read_csv(args.prefix + "_shots.csv", sep=";")
    s = s.merge(t[["episode", "tank", "gated"]], on=["episode", "tank"])
    print(f"hits, shots file {int((s.hit > 0).sum())} against rewards file {int(t.hits.sum())}")
    print(f"gated shots fired at {args.fire_under} degrees or more: "
          f"{int((s.gated & (s.fire_best_angle >= args.fire_under)).sum())} of {int(s.gated.sum())}")
    report(t, ["ret", "dealt_minus_received", "own_before", "own_from", "hits", "kills", "fired", "lived", "died"],
           "episode")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rules", choices=["probe", "match"])
    parser.add_argument("prefix")
    parser.add_argument("--fire_under", type=float, default=5.0)
    parser.add_argument("--gamma", type=float, default=0.998)
    parser.add_argument("--window", type=int, default=100)
    main(parser.parse_args())
