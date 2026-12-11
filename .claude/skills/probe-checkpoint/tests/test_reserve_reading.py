import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import reserve_reading as rr  # noqa: E402


def decisions(shells_by_tank):
    rows = []
    for tank, shells in shells_by_tank.items():
        for step, left in enumerate(shells):
            rows.append({"episode": 0, "step": step, "tank": tank, "shells": left,
                         "best_angle": 3.0, "best_distance": 30.0, "can_fire": 1, "p_fire": 0.5})
    return pd.DataFrame(rows)


def shots(fire_steps, hits):
    return pd.DataFrame({"episode": 0, "fire_step": fire_steps, "group_size": 1,
                         "group_hits": hits, "fire_best_angle": 3.0})


def test_first_empty_step_is_nan_for_a_tank_that_never_empties():
    d = decisions({0: [2, 1, 0, 0], 1: [2, 2, 2, 2]})

    empty = rr.first_empty_steps(d)

    assert empty[0] == 2
    assert pd.isna(empty[1])


def test_episode_reading_counts_shells_and_emptied_tanks_per_tank():
    d = decisions({0: [2] * 20 + [0] * 100, 1: [2] * 120})
    s = shots([0, 5, 15, 25], [1, 0, 0, 1])

    out = rr.episode_reading(d, s)

    assert out["shells fired per tank by 1 s"] == 1.0
    assert out["shells fired per tank by 2 s"] == 1.5
    assert out["shells fired per tank, whole episode"] == 2.0
    assert out["tank-episodes that empty"] == 0.5
    assert out["first empty reserve, median s"] == pytest.approx(2.0)
    assert out["emptied by 3 s"] == 0.5
    assert out["dry among tanks alive at 10 s"] == 0.5
    assert out["hit / shell"] == 0.5


def test_delta_over_se_is_the_difference_in_standard_errors():
    a = pd.Series([1.0, 3.0])
    b = pd.Series([0.0, 2.0])

    assert rr.delta_over_se(a, b) == pytest.approx(1.0 / (2.0 ** 0.5))
