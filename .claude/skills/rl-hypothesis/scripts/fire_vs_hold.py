"""What a shot earns against a held shell, by the gun's angle off its best enemy, on a probe export.

Input: <prefix>.csv (per decision: can_fire, shells, best_angle, p_fire, fire, value, value_one_shell_less, fire_gated
when the export has it) and <prefix>_rewards.csv. Per armed decision (can_fire, shells left) of a tank whose fire is its
own (not gated), G = sum_k gamma^k r_{t+k} to the episode's end. The shot is a draw of probability p_fire: only
fire - p_fire is independent of the situation. fire - hold = sum (fire - p) (G - b) / sum p (1 - p), b the linear fit of
G on p, p^2 and STATE over the band, +- se over episodes; a decision weighs p (1 - p), as in the policy gradient.
The mean G of fired minus held decisions is not this pay: p follows the situation inside an angle band, and that
difference reads the same on shots without a consequence.
Known answer: the same reading with every shot redrawn at its own p_fire, G kept (mean and sd over draws): zero.
Printed last: the critic's value minus its value with one shell less, armed decisions, mean +- sd.
Usage: fire_vs_hold.py <prefix> [--gamma 0.998] [--bands 0 5 20 181] [--draws 200]
"""

import argparse

import numpy as np
import pandas as pd

STATE = ["shells", "best_angle", "step", "value"]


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
    """Pay of a shot read from its own draw, its se over episodes, counts fired and held (module docstring)."""
    p, fired = table.p_fire.to_numpy(), table.fired.to_numpy().astype(float)
    state = [np.ones(len(table)), p, p**2] + [table[c].to_numpy() for c in STATE if c in table]
    state = np.column_stack(state).astype(float)
    G = table.G.to_numpy()
    residual = G - state @ np.linalg.lstsq(state, G, rcond=None)[0]
    per = pd.DataFrame({"episode": table.episode.to_numpy(), "push": (fired - p) * residual, "room": p * (1 - p)})
    per = per.groupby("episode").sum()
    pay, n = per.push.sum() / per.room.sum(), len(per)
    se = np.sqrt(((per.push - pay * per.room) ** 2).sum() * n / (n - 1)) / per.room.sum() if n > 1 else float("nan")
    return pay, se, int(fired.sum()), int((1 - fired).sum())


def redrawn(table, rng, draws=200):
    """Mean and sd of the pay of shots redrawn at the same p_fire, G kept: shots without a consequence."""
    values = [fire_minus_hold(table.assign(fired=rng.random(len(table)) < table.p_fire))[0] for _ in range(draws)]
    return float(np.mean(values)), float(np.std(values, ddof=1))


def main(prefix, gamma, bands, draws):
    head = pd.read_csv(prefix + ".csv", sep=";", nrows=0).columns
    cols = ["episode", "step", "tank", "can_fire", "shells", "best_angle", "p_fire", "fire", "value", "value_one_shell_less"]
    d = pd.read_csv(prefix + ".csv", sep=";", usecols=cols + (["fire_gated"] if "fire_gated" in head else []))
    r = returns_to_go(pd.read_csv(prefix + "_rewards.csv", sep=";", usecols=["episode", "step", "tank", "reward"]), gamma)
    d = d.merge(r[["episode", "step", "tank", "G"]], on=["episode", "step", "tank"])
    armed = d[(d.can_fire > 0) & (d.shells > 0)].assign(fired=lambda x: x.fire > 0)
    free = armed[armed.fire_gated == 0] if "fire_gated" in armed else armed
    rng = np.random.default_rng(0)
    print("angle;fire - hold +- se (episodes);fired;held;redrawn shots mean +- sd")
    for low, high in zip(bands[:-1], bands[1:]):
        band = free[(free.best_angle >= low) & (free.best_angle < high)]
        mean, se, fired, held = fire_minus_hold(band)
        null_mean, null_sd = redrawn(band, rng, draws)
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
