"""Known answers of the fire credit: a shell that costs reads its cost, a free shell reads nothing."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from shape_fire_credit import advantages, slope  # noqa: E402


def life(reward_of, steps=4000):
    rng = np.random.default_rng(0)
    fire = (rng.random(steps) < 0.3).astype(float)
    return pd.DataFrame(dict(episode=0, tank=0, step=np.arange(steps), fire=fire, p_fire=0.3, value=0.0,
                             reward=reward_of(fire, rng), done=0, truncated=0))


def test_a_shell_that_costs_reads_its_cost_over_ten_decisions_as_in_the_whole_advantage():
    d = advantages(life(lambda fire, rng: -2.0 * fire), sigma=1.0, gamma=0.998, lam=0.95)
    short, whole = slope(d.u.values, d.A10.values), slope(d.u.values, d.adv.values)
    assert whole < 0 and abs(short / whole - 1) < 0.15


def test_a_free_shell_reads_no_credit():
    d = advantages(life(lambda fire, rng: rng.normal(size=len(fire))), sigma=1.0, gamma=0.998, lam=0.95)
    assert abs(slope(d.u.values, d.adv.values)) < 0.15


def test_the_advantage_stops_at_a_death_and_at_a_hole_in_the_steps():
    raw = pd.DataFrame(dict(episode=0, tank=0, step=[0, 1, 2, 5, 6], fire=0.0, p_fire=0.5, value=0.0,
                            reward=[0.0, 0.0, 1.0, 0.0, 1.0], done=[0, 0, 1, 0, 0], truncated=0))
    d = advantages(raw, sigma=1.0, gamma=1.0, lam=1.0)
    assert d.G.values[0] == d.G.values[2] and d.G.values[3] == d.G.values[4]
    assert d.A10.values[0] == d.A10.values[2] and d.A10.values[3] == d.A10.values[4]
    assert d.open_end.tolist() == [False, False, False, False, True]
