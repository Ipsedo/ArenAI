"""Known answers of the shot matching: one tank, an enemy 100 m ahead (4 decisions of flight)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from fire_step_pay_replay import moved, rematch  # noqa: E402


def life(fired, hit_step, best_distance=100.0, best_angle=None):
    n = 12
    d = pd.DataFrame(dict(episode=0, tank=0, step=np.arange(n), fired=0.0, hit=0.0, best_distance=best_distance,
                          best_angle=1.0))
    d.loc[fired, "fired"] = 1.0
    d.loc[hit_step, "hit"] = 0.1
    if best_angle:
        for step, angle in best_angle.items():
            d.loc[step, "best_angle"] = angle
    return d


def test_hit_goes_to_the_shot_whose_flight_matches_the_range():
    # an older shot still in flight (step 0) must not take the hit of the shot fired at step 4
    land, shot = rematch(life(fired=[0, 4], hit_step=8))
    assert list(land) == [8] and list(shot) == [4]


def test_best_laid_shot_wins_among_matching_flights():
    land, shot = rematch(life(fired=[4, 5], hit_step=8, best_angle={4: 3.0, 5: 0.5}))
    assert list(shot) == [5]


def test_no_shot_matches():
    land, shot = rematch(life(fired=[0], hit_step=8))
    assert list(shot) == [-1]


def test_moved_pay_leaves_the_landing_for_the_shot():
    pay = np.array([0.0, 0.0, 0.0, 0.3])
    shift = moved(4, pay, np.array([3]), np.array([1]), 1.0)
    assert np.allclose(shift, [0.0, 0.3, 0.0, -0.3])
