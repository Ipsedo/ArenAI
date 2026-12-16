"""Known answers of the aim level and of the pass rule of the dense candidates' replay."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from dense_candidates_replay import aim_level, passes  # noqa: E402


def test_the_level_is_one_inside_the_hit_angle_and_zero_with_the_gun_opposite():
    rng = np.array([60.0, 150.0])
    assert np.allclose(aim_level(np.array([0.0, 0.001]), rng), 1.0)
    assert np.allclose(aim_level(np.full(2, np.pi), rng), 0.0)


def test_each_halving_of_the_error_pays_the_same():
    steps = np.diff(aim_level(np.radians([80.0, 40.0, 20.0, 10.0]), np.full(4, 100.0)))
    assert np.allclose(steps, steps[0]) and steps[0] > 0


def test_a_cell_passes_beyond_two_se_with_both_parities_of_its_sign():
    c = {"fire 20 off": (-2.5, -1.0, -0.2), "turn 0-60": (1.0, 1.0, 1.0), "turn held 0-60": (2.1, 0.5, 0.1)}
    assert passes(c, "fire 20 off", -1)
    assert passes(c, "turn 0-60", +1)
    assert not passes({**c, "fire 20 off": (-2.5, -1.0, 0.2)}, "fire 20 off", -1)
    assert not passes({**c, "fire 20 off": (np.nan, -1.0, -1.0)}, "fire 20 off", -1)
