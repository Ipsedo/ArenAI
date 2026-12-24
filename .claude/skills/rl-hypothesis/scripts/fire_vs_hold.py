"""What a shot earns against a held shell, by the gun's angle off its best enemy, on a probe export.

Input: <prefix>.csv (per decision: can_fire, shells, best_angle, fire, value, value_one_shell_less, fire_gated
when the export has it) and <prefix>_rewards.csv. Per armed decision (can_fire, shells left) of a tank whose fire is its
own (not gated), G = sum_k gamma^k r_{t+k} to the episode's end. The action is sampled, so within an angle band
« fired » against « held » is a draw of the policy: fire - hold = mean over episodes of (mean G of the decisions
that fired - mean G of those that held), +- se over episodes, with the decisions' counts.
Known answer: the same difference under fire labels shuffled within episode and band (mean and sd over draws).
Printed last: the critic's value minus its value with one shell less, armed decisions, mean +- sd.
Usage: fire_vs_hold.py <prefix> [--gamma 0.998] [--bands 0 5 20 181] [--draws 200]
"""

import argparse

import numpy as np
import pandas as pd


def returns_to_go(rewards, gamma):
    """Per row, the discounted sum of the tank's rewards from that step to its last one."""
    r = rewards.sort_values(["episode", "tank", "step"])
    out = np.zeros(len(r))
    values, starts = r.reward.to_numpy(), (r.groupby(["episode", "tank"]).cumcount() == 0).to_numpy()
    steps = r.step.to_numpy()
    acc, next_step = 0.0, 0
    for i in range(len(r) - 1, -1, -1):
        last = i == len(r) - 1 or starts[i + 1]
        acc = values[i] if last else values[i] + gamma ** (next_step - steps[i]) * acc
        out[i], next_step = acc, steps[i]
    return r.assign(G=out)


def fire_minus_hold(table):
    """Mean over episodes of (fired mean G - held mean G), its se over episodes, counts fired and held."""
    per = table.groupby(["episode", "fired"]).G.mean().unstack("fired")
    difference = (per[True] - per[False]).dropna()
    se = difference.std(ddof=1) / np.sqrt(len(difference)) if len(difference) > 1 else float("nan")
    return difference.mean(), se, int(table.fired.sum()), int((~table.fired).sum())


def shuffled(table, rng, draws=200):
    values = []
    for _ in range(draws):
        fired = table.groupby("episode").fired.transform(lambda x: rng.permutation(x.to_numpy()))
        values.append(fire_minus_hold(table.assign(fired=fired))[0])
    return float(np.mean(values)), float(np.std(values, ddof=1))


def main(prefix, gamma, bands, draws):
    head = pd.read_csv(prefix + ".csv", sep=";", nrows=0).columns
    cols = ["episode", "step", "tank", "can_fire", "shells", "best_angle", "fire", "value", "value_one_shell_less"]
    d = pd.read_csv(prefix + ".csv", sep=";", usecols=cols + (["fire_gated"] if "fire_gated" in head else []))
    r = returns_to_go(pd.read_csv(prefix + "_rewards.csv", sep=";", usecols=["episode", "step", "tank", "reward"]), gamma)
    d = d.merge(r[["episode", "step", "tank", "G"]], on=["episode", "step", "tank"])
    armed = d[(d.can_fire > 0) & (d.shells > 0)].assign(fired=lambda x: x.fire > 0)
    free = armed[armed.fire_gated == 0] if "fire_gated" in armed else armed
    rng = np.random.default_rng(0)
    print("angle;fire - hold +- se (episodes);fired;held;shuffled labels mean +- sd")
    for low, high in zip(bands[:-1], bands[1:]):
        band = free[(free.best_angle >= low) & (free.best_angle < high)]
        mean, se, fired, held = fire_minus_hold(band)
        null_mean, null_sd = shuffled(band, rng, draws)
        print(f"{low:g}-{high:g};{mean:+.4f}+-{se:.4f};{fired};{held};{null_mean:+.4f}+-{null_sd:.4f}")
    price = armed.value - armed.value_one_shell_less
    print(f"critic, value - value with one shell less, armed: {price.mean():+.4f}+-{price.std():.4f} sd")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix")
    parser.add_argument("--gamma", type=float, default=0.998)
    parser.add_argument("--bands", type=float, nargs="*", default=[0, 5, 20, 181])
    parser.add_argument("--draws", type=int, default=200)
    args = parser.parse_args()
    main(args.prefix, args.gamma, args.bands, args.draws)
