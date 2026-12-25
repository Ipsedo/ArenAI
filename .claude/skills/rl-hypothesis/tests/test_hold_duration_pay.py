"""Known answers of the timed-hold reading: a planted gain per length is read, a leaking hold is seen."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from hold_duration_pay import (  # noqa: E402
    adjusted_return, first_off_target_shots, from_start, held_minus_free, inside_holds, shuffled_difference)


def decisions(**columns):
    return pd.DataFrame(dict(episode=0, can_fire=1, fire_blocked=0) | columns)


def planted(gains, episodes=60, free_tanks=8):
    rng = np.random.default_rng(1)
    rows = []
    for episode in range(episodes):
        level = rng.normal(0, 3)
        for tank, seconds in enumerate([*gains, *[-1.0] * free_tanks]):
            value = rng.normal(0, 2)
            rows.append(dict(episode=episode, tank=tank, fire_hold_seconds=seconds, value=value, start=tank,
                             shells=rng.random(), best_angle=rng.uniform(5, 90), best_distance=rng.uniform(20, 200),
                             ret=level + value + gains.get(seconds, 0.0) + rng.normal(0, 0.1)))
    return pd.DataFrame(rows)


def test_planted_gains_are_read_by_length():
    table = planted({0.5: 0.0, 5.0: 1.0})
    table["ret_adjusted"] = adjusted_return(table)
    for seconds, gain in ((0.5, 0.0), (5.0, 1.0)):
        mean, se, count = held_minus_free(table, "ret_adjusted", seconds)
        assert count == 60
        assert abs(mean - gain) < 4 * se
        assert se < held_minus_free(table, "ret", seconds)[1]


def test_shuffled_lengths_read_zero():
    table = planted({5.0: 1.0})
    mean, sd = shuffled_difference(table, "ret", 5.0, np.random.default_rng(0))
    assert abs(mean) < sd < 1.0


def test_the_first_off_target_shot_is_blocked_on_a_held_tank_and_fired_on_a_free_one():
    d = decisions(step=[0, 1, 2, 0, 1, 2], tank=[0, 0, 0, 1, 1, 1], best_angle=[2, 9, 9, 9, 9, 9],
                  fire=[1, 0, 1, 1, 0, 1], fire_blocked=[0, 1, 0, 0, 0, 0], fire_hold_seconds=[0.1] * 3 + [-1.0] * 3)
    d.loc[3, "can_fire"] = 0
    first = first_off_target_shots(d, 5.0)
    assert first.start.to_dict() == {(0, 0): 1, (0, 1): 2}


def test_the_return_starts_at_that_shot():
    first = pd.DataFrame(dict(episode=[0], tank=[0], start=[1])).set_index(["episode", "tank"])
    r = pd.DataFrame(dict(episode=0, tank=0, step=[0, 1, 2], reward=[8.0, 1.0, 2.0], hits=[1, 0, 1], kill=[0, 0, 1],
                          fired=[1, 0, 1]))
    row = from_start(first, r, gamma=0.5).iloc[0]
    assert (row.ret, row.hits, row.kills, row.fired) == (2.0, 1, 1, 1)


def test_a_hold_covers_its_length_and_no_more():
    d = decisions(step=range(8), tank=0, best_angle=9, fire=0, fire_hold_seconds=0.5)
    first = pd.DataFrame(dict(episode=[0], tank=[0], start=[1])).set_index(["episode", "tank"])
    assert inside_holds(d, first, 0.1).step.tolist() == [1, 2, 3, 4, 5]
