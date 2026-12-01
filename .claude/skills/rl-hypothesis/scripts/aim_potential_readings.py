"""Readings of the aim potential on a probe export: saturation, credit, critic, turret command.

Usage: aim_potential_readings.py <probe prefix> [--gamma 0.998]
<probe prefix>.csv is a decisions export of arenai_agent_probe carrying the `aim_p` column.
Bands are on the NEAREST living enemy (`distance` m, `yaw` deg, signed).
"""

import argparse

import numpy as np
import pandas as pd

DISTANCES = ((0, 60), (60, 100), (100, 200), (200, 400))
OFFSETS = ((0, 5), (5, 30), (30, 90), (90, 181))


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix")
    parser.add_argument("--gamma", type=float, default=0.998)
    args = parser.parse_args()

    d = pd.read_csv(f"{args.prefix}.csv", sep=";").sort_values(["episode", "tank", "step"])
    n = d.groupby(["episode", "tank"]).shift(-1)
    live = (d.distance > 0) & (n.distance > 0) & (n.step == d.step + 1)
    same_life = live & (n.shells <= d.shells) & ((n.distance - d.distance).abs() < 15)

    offset = d.yaw.abs()
    credit = args.gamma * n.aim_p - d.aim_p
    closing = offset - n.yaw.abs()
    value_step = args.gamma * n.value - d.value

    # sign of the command that raises the signed yaw of the nearest enemy
    turn = ((n.yaw - d.yaw + 180) % 360) - 180
    small = live & (turn.abs() < 40)
    sign = np.sign(corr(d.act_canon_x[small], turn[small]))
    toward = -sign * np.sign(d.yaw) * d.mu_canon_x

    print(f"n {len(d)}  aim_p mean {d.aim_p[d.distance > 0].mean():.3f}")
    print(
        f"turret command: share mu>0 {(d.mu_canon_x > 0).mean():.2f}, "
        f"|mu| p50 {d.mu_canon_x.abs().median():.2f}"
    )
    print(f"|credit| > 0.01 on {(credit[same_life].abs() > 0.01).mean():.2f} of decisions")

    print("\nnearest_m offset_deg n share P corr(credit,closing) credit_per_closing_step "
          "corr(credit,value_step) mu_toward |mu|")
    for lo, hi in DISTANCES:
        band = (d.distance >= lo) & (d.distance < hi)
        for a, b in OFFSETS:
            m = band & (offset >= a) & (offset < b)
            s = m & same_life
            step = s & (closing > 5)
            print(
                f"{lo:>3}-{hi:<3} {a:>3}-{b:<3} {m.sum():>6} {m.sum() / max(band.sum(), 1):.2f} "
                f"{d.aim_p[m].mean():.3f} {corr(credit[s], closing[s]):+.2f} "
                f"{credit[step].mean():+.4f} {corr(credit[s], value_step[s]):+.2f} "
                f"{(toward[m & (d.shells > 0)] > 0).mean():.2f} {d.mu_canon_x[m].abs().median():.2f}"
            )


if __name__ == "__main__":
    main()
