"""Known answers of the two replayed terms: the note of the simulated shot and the bells of the landing shells."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from dense_shot_shell_cost_replay import dense_note, landing  # noqa: E402


def test_note_is_one_on_the_target_and_zero_behind_a_hill_or_when_dry():
    miss, blocked, armed = np.array([0.0, 0.0, 0.0, 4.0]), np.array([0, 1, 0, 0]), np.array([1.0, 1.0, 0.0, 1.0])
    note = dense_note(miss, blocked, armed, 4.0)
    assert np.allclose(note, [1.0, 0.0, 0.0, np.exp(-0.5)])


def test_shells_are_paid_at_their_landing_decision():
    d = pd.DataFrame(dict(episode=0, tank=[0, 0, 0, 1], step=[0, 1, 2, 2]))
    shots = pd.DataFrame(dict(episode=0, tank=[0, 0, 1], land_step=[2, 2, 2], group_miss=[0.0, 8.0, np.nan]))
    out = landing(d, shots, (8.0,))
    assert out.landed.tolist() == [0.0, 0.0, 2.0, 1.0]
    assert np.allclose(out.g8, [0.0, 0.0, 1.0 + np.exp(-0.5), 0.0])
