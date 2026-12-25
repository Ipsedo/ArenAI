"""Where the trigger is trained, and which way: armed decisions by the gun's angle off its best enemy.

Input: probe prefixes, sampled play (<prefix>.csv per decision: can_fire, shells, best_angle, p_fire, fire, and
<prefix>_rewards.csv). Rows: armed decisions (can fire, shells left), gated tanks left out. Per angle band: share of
the armed decisions, mean fire probability p, pay = fire - hold (discounted reward to the episode's end, read from the
shot's own draw, +- se over episodes: fire_vs_hold.py), and push = share x p (1 - p) x pay, the band's part of the
policy gradient on a trigger logit common to every armed decision. Then what becomes of a held shell: median seconds to
the tank's next shot, share of those shots at the band's lower angle or beyond (5 degrees in the first band). The last
line sums the bands: a positive sum raises a trigger that does not read the angle; +- se assumes the bands independent.
Known answer: fire_vs_hold.py on the same export gives the same pay and counts.
Scope: the push is read with the return actually played, not with the trainer's GAE advantage.
Usage: fire_push_by_angle.py <name>=<prefix> [...] [--gamma 0.998] [--bands 0 5 20 181] [--seconds 0]
--seconds N keeps the first N seconds of each episode (decisions of 0.1 s).
"""

import argparse

import numpy as np
import pandas as pd

from fire_vs_hold import fire_minus_hold, returns_to_go


def armed_decisions(prefix, gamma, seconds=0.0):
    head = pd.read_csv(prefix + ".csv", sep=";", nrows=0).columns
    cols = ["episode", "step", "tank", "can_fire", "shells", "best_angle", "p_fire", "fire", "value"]
    d = pd.read_csv(prefix + ".csv", sep=";", usecols=cols + (["fire_gated"] if "fire_gated" in head else []))
    r = returns_to_go(pd.read_csv(prefix + "_rewards.csv", sep=";", usecols=["episode", "step", "tank", "reward"]), gamma)
    d = d[(d.can_fire > 0) & (d.shells > 0)]
    if "fire_gated" in d:
        d = d[d.fire_gated == 0]
    if seconds > 0:
        d = d[d.step < seconds * 10]
    d = d.merge(r[["episode", "step", "tank", "G"]], on=["episode", "step", "tank"]).assign(fired=lambda x: x.fire > 0)
    return with_next_shot(d)


def with_next_shot(armed):
    """next_step, next_angle: step and gun angle of the tank's next shot after each decision, NaN without one."""
    d = armed.sort_values(["episode", "tank", "step"]).reset_index(drop=True)
    tank = [d.episode, d.tank]
    for name, column in (("next_step", "step"), ("next_angle", "best_angle")):
        d[name] = d[column].where(d.fired).groupby(tank).shift(-1).groupby(tank).bfill()
    return d


def pushes(armed, bands):
    """One row per band: share, p, pay, se, fired, held, push, push_se."""
    rows = []
    for low, high in zip(bands[:-1], bands[1:]):
        band = armed[(armed.best_angle >= low) & (armed.best_angle < high)]
        if band.fired.nunique() < 2:
            continue
        pay, se, fired, held = fire_minus_hold(band)
        kept = band[~band.fired & band.next_step.notna()]
        weight = len(band) / len(armed) * (band.p_fire * (1 - band.p_fire)).mean()
        rows.append({"band": f"{low:g}-{high:g}", "share": len(band) / len(armed), "p": band.p_fire.mean(), "pay": pay,
                     "se": se, "fired": fired, "held": held, "push": weight * pay, "push_se": weight * se,
                     "next_s": 0.1 * (kept.next_step - kept.step).median(),
                     "next_off": (kept.next_angle >= max(low, 5)).mean()})
    return pd.DataFrame(rows)


def main(args):
    print("export;angle;share of armed decisions;p_fire;pay fire - hold +- se;fired;held;push x 1000 +- se;"
          "held shell: seconds to next shot;share of them off")
    for arg in args.exports:
        name, prefix = arg.split("=", 1)
        t = pushes(armed_decisions(prefix, args.gamma, args.seconds), args.bands)
        for _, x in t.iterrows():
            print(f"{name};{x.band};{x.share:.3f};{x.p:.3f};{x.pay:+.4f}+-{x.se:.4f};{x.fired};{x.held};"
                  f"{1000 * x.push:+.2f}+-{1000 * x.push_se:.2f};"
                  f"{x.next_s:.1f};{x.next_off:.2f}")
        print(f"{name};sum;;;;;;{1000 * t.push.sum():+.2f}+-{1000 * np.sqrt((t.push_se ** 2).sum()):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exports", nargs="+")
    parser.add_argument("--gamma", type=float, default=0.998)
    parser.add_argument("--bands", type=float, nargs="*", default=[0, 5, 20, 181])
    parser.add_argument("--seconds", type=float, default=0.0)
    main(parser.parse_args())
