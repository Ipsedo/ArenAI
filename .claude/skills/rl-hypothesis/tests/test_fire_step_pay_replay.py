"""Known answers of the moved pay: one tank over 10 decisions, 0.3 paid at its landing decision 8."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from fire_step_pay_replay import hit_shells, moved  # noqa: E402

LANDING, PAY = 8, 0.3


def shift(shells):
    """Pay moved per decision; `shells` the (fire_step, hit) of the tank's shells landing at decision 8."""
    d = pd.DataFrame(dict(episode=0, tank=0, step=np.arange(10)))
    s = pd.DataFrame(shells, columns=["fire_step", "hit"]).assign(episode=0, tank=0, land_step=LANDING)
    pay = np.zeros(len(d))
    pay[LANDING] = PAY
    land, fire, sharing = hit_shells(d, s)
    return moved(len(d), pay, land, fire, 1.0 / sharing)


def expected(at):
    out = np.zeros(10)
    out[LANDING] = -PAY
    for step, share in at.items():
        out[step] = share
    return out


def test_pay_of_a_hit_shell_leaves_its_landing_for_its_fire_decision():
    assert np.allclose(shift([(4, 1)]), expected({4: PAY}))


def test_shell_that_misses_on_the_same_landing_gets_nothing():
    assert np.allclose(shift([(3, 0), (4, 1)]), expected({4: PAY}))


def test_two_hit_shells_on_one_landing_split_its_pay():
    assert np.allclose(shift([(3, 1), (4, 1)]), expected({3: PAY / 2, 4: PAY / 2}))


def test_landing_without_hit_shell_keeps_its_pay():
    assert np.allclose(shift([(4, 0)]), np.zeros(10))
