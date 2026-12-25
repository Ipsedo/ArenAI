"""Known answers of the fire-against-hold reading: the return to go and a planted price of a shot."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from fire_vs_hold import fire_minus_hold, redrawn, returns_to_go  # noqa: E402


def test_return_to_go_discounts_per_tank_and_restarts_per_episode():
    rewards = pd.DataFrame(dict(episode=[0, 0, 0, 0, 1], tank=[0, 0, 1, 1, 0], step=[0, 1, 0, 1, 0],
                                reward=[1.0, 2.0, 0.0, 4.0, 8.0]))
    g = returns_to_go(rewards, 0.5).set_index(["episode", "tank", "step"]).G
    assert g[(0, 0, 0)] == 2.0 and g[(0, 0, 1)] == 2.0
    assert g[(0, 1, 0)] == 2.0 and g[(0, 1, 1)] == 4.0
    assert g[(1, 0, 0)] == 8.0


def situations(price):
    """Good situations pay more and are fired at more often; the shot itself pays price."""
    rng = np.random.default_rng(2)
    n = 40 * 200
    good = rng.random(n)
    p = 0.2 + 0.6 * good
    fired = rng.random(n) < p
    return pd.DataFrame(dict(episode=np.repeat(np.arange(40), 200), p_fire=p, fired=fired,
                             G=5 * good + price * fired + rng.normal(0, 0.5, n)))


@pytest.mark.parametrize("price", [0.0, -0.5])
def test_planted_price_is_read_under_a_trigger_that_follows_the_situation(price):
    table = situations(price)
    pay, se, fired, held = fire_minus_hold(table)
    assert abs(pay - price) < 3 * se < 0.1
    assert fired + held == len(table)
    assert table[table.fired].G.mean() - table[~table.fired].G.mean() > price + 0.5


def test_redrawn_shots_pay_nothing():
    mean, sd = redrawn(situations(-0.5), np.random.default_rng(0), draws=50)
    assert abs(mean) < sd < 0.1
