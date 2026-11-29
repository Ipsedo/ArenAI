"""Where does the gun settle next to a close enemy, and does the trigger fire there? One line per probe CSV.

Population: rows with the nearest enemy < 100 m and within 40° of the gun (step >= 10).
parked    = enemy bearing stable (|Δyaw| < 1°/step): share of the population, signed bearing quartiles, share
            within 2.5° of the gun.
on target = armed rows of the population with |yaw| < 2.5°: n, mean p_fire, sigma canon_x p50.
Usage: gun_offset_timeline.py <probe.csv> [<probe.csv> ...]
"""

import sys

import pandas as pd

COLUMNS = ["episode", "tank", "step", "distance", "yaw", "p_fire", "can_fire", "shells", "sigma_canon_x"]


def report(path):
    d = pd.read_csv(path, sep=";", usecols=COLUMNS).sort_values(["episode", "tank", "step"])
    change = d.groupby(["episode", "tank"]).yaw.diff()
    change = (change + 180) % 360 - 180
    close = d[(d.step >= 10) & (d.distance < 100)]
    pop = close[close.yaw.abs() < 40]
    parked = pop[change[pop.index].abs() < 1]
    on = pop[(pop.yaw.abs() < 2.5) & (pop.can_fire > 0) & (pop.shells > 0)]
    q = parked.yaw.quantile([0.25, 0.5, 0.75])
    print(f"{path.split('outputs/')[-1]:58s} close {len(close) / len(d):.2f} | parked {len(parked) / len(pop):.2f} "
          f"bearing {q[0.25]:+5.1f}/{q[0.5]:+5.1f}/{q[0.75]:+5.1f}° within 2.5° {(parked.yaw.abs() < 2.5).mean():.2f} "
          f"p_fire parked {parked.p_fire.mean():.2f} | on target n {len(on):5d} p_fire {on.p_fire.mean():.2f} "
          f"sigma {on.sigma_canon_x.median():.3f} | gun < 5° of close enemy {(close.yaw.abs() < 5).mean():.3f}")


if __name__ == "__main__":
    for csv in sys.argv[1:]:
        report(csv)
