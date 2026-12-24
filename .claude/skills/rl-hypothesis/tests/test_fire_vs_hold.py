"""Known answers of the fire-against-hold reading: the return to go and a planted price of a shot."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from fire_vs_hold import fire_minus_hold, returns_to_go  # noqa: E402


def test_return_to_go_discounts_per_tank_and_restarts_per_episode():
    rewards = pd.DataFrame(dict(episode=[0, 0, 0, 0, 1], tank=[0, 0, 1, 1, 0], step=[0, 1, 0, 1, 0],
                                reward=[1.0, 2.0, 0.0, 4.0, 8.0]))
    g = returns_to_go(rewards, 0.5).set_index(["episode", "tank", "step"]).G
    assert g[(0, 0, 0)] == 2.0 and g[(0, 0, 1)] == 2.0
    assert g[(0, 1, 0)] == 2.0 and g[(0, 1, 1)] == 4.0
    assert g[(1, 0, 0)] == 8.0


def test_planted_price_of_a_shot_is_read():
    rng = np.random.default_rng(2)
    rows = []
    for episode in range(30):
        level = rng.normal(0, 3)
        for _ in range(50):
            fired = rng.random() < 0.7
            rows.append(dict(episode=episode, fired=fired, G=level - 0.5 * fired + rng.normal(0, 0.2)))
    mean, se, fired, held = fire_minus_hold(pd.DataFrame(rows))
    assert abs(mean + 0.5) < 3 * se < 0.1
    assert fired + held == 1500
