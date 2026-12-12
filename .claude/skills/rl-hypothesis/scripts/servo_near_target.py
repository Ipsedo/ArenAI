"""Does the gun command follow the aim error once the nearest enemy is near the axis?

Usage: servo_near_target.py [--command mu|act] [--cubic] <probe prefix> [<probe prefix> ...]
Needs <prefix>.csv. Population: armed decisions, step >= 10, nearest living enemy within 5 deg in yaw and in
pitch. Per distance band and axis (yaw: canon_x, full scale 18 deg per decision; pitch: canon_y, 7.2 deg):
nominal gain = -slope of (command x full scale) on the error (1 = the command asks to cancel the error in one
decision), R2 of that fit, share of consecutive decisions whose error changes sign, median |error|.
--command mu (default) reads the policy mean tanh(mu); act reads the applied command (oracle exports).
--cubic: the joystick is the command cubed (aim response of `b38d906d` onward).
Known answer: the oracle export gives gain 0.30 and R2 1.00 (cubic: 571 s48 laid oracle tanks, gain 0.29).
"""

import sys

import numpy as np
import pandas as pd

BANDS = ((0, 60), (60, 100), (100, 150), (150, 250))
WINDOW = 5.0
FULL_SCALE = {"yaw": 18.0, "pitch": 7.2}
DROP = 9.8 / (2 * 250.0**2)


def report(prefix, command, power):
    d = pd.read_csv(prefix + ".csv", sep=";").sort_values(["episode", "tank", "step"]).reset_index(drop=True)
    key = (d.episode.values * 1000 + d.tank.values).astype(int)
    follows = np.r_[False, (key[1:] == key[:-1]) & (d.step.values[1:] == d.step.values[:-1] + 1)]
    error = {"yaw": d.yaw.values, "pitch": d.pitch.values + np.degrees(np.arctan(DROP * d.distance.values))}
    asked = {"yaw": d.act_canon_x.values if command == "act" else np.tanh(d.mu_canon_x.values),
             "pitch": d.act_canon_y.values if command == "act" else np.tanh(d.mu_canon_y.values)}
    armed = (d.can_fire.values > 0) & (d.shells.values > 0) & (d.step.values >= 10)
    window = armed & (np.abs(error["yaw"]) < WINDOW) & (np.abs(error["pitch"]) < WINDOW)
    print(f"\n##### {prefix.rsplit('/', 1)[-1]} (command = {command}, power {power}): armed decisions in the window {int(window.sum())}")
    print("band | n | yaw gain | yaw R2 | yaw sign flips | median |yaw| | pitch gain | pitch R2 | pitch sign flips | median |pitch + drop|")
    for lo, hi in BANDS:
        m = window & (d.distance.values >= lo) & (d.distance.values < hi)
        if m.sum() < 200:
            print(f"{lo}-{hi} | {int(m.sum())} | too few")
            continue
        cells = []
        for axis in ("yaw", "pitch"):
            e, c = error[axis], asked[axis] ** power * FULL_SCALE[axis]
            slope = np.polyfit(e[m], c[m], 1)[0]
            r2 = np.corrcoef(e[m], c[m])[0, 1] ** 2
            pair = m & follows & np.r_[False, m[:-1]]
            flips = (np.sign(e[pair]) != np.sign(e[np.where(pair)[0] - 1])).mean()
            cells.append(f"{abs(slope):.2f} | {r2:.2f} | {flips:.2f} | {np.median(np.abs(e[m])):.2f}")
        print(f"{lo}-{hi} | {int(m.sum())} | " + " | ".join(cells))


if __name__ == "__main__":
    args = sys.argv[1:]
    mode, power = "mu", 1
    if args[0] == "--command":
        mode, args = args[1], args[2:]
    if args[0] == "--cubic":
        power, args = 3, args[1:]
    for p in args:
        report(p, mode, power)
