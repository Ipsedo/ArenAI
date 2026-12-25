import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import fire_push_by_angle as fp  # noqa: E402


def write_export(tmp_path, pay_by_angle, gated=False):
    """32 one-decision tanks per episode and angle: a shot pays pay_by_angle[angle], a hold pays 0."""
    rows, rewards = [], []
    for episode in range(4):
        tank = 0
        for angle, pay in pay_by_angle.items():
            for k in range(32):
                fired = k % 2
                rows.append((episode, 0, tank, 1, 0.3, angle, 0.5, fired) + ((int(k < 16),) if gated else ()))
                rewards.append((episode, 0, tank, pay * fired))
                tank += 1
    cols = ["episode", "step", "tank", "can_fire", "shells", "best_angle", "p_fire", "fire"]
    prefix = str(tmp_path / "probe")
    pd.DataFrame(rows, columns=cols + (["fire_gated"] if gated else [])).to_csv(prefix + ".csv", sep=";", index=False)
    pd.DataFrame(rewards, columns=["episode", "step", "tank", "reward"]).to_csv(
        prefix + "_rewards.csv", sep=";", index=False)
    return prefix


def test_push_is_share_times_variance_times_pay(tmp_path):
    prefix = write_export(tmp_path, {1.0: 0.8, 90.0: -0.4})
    t = fp.pushes(fp.armed_decisions(prefix, 0.998), [0, 5, 20, 181]).set_index("band")
    assert list(t.index) == ["0-5", "20-181"]
    assert t.loc["0-5", "pay"] == pytest.approx(0.8)
    assert t.loc["20-181", "pay"] == pytest.approx(-0.4)
    assert t.push.tolist() == pytest.approx([0.5 * 0.25 * 0.8, 0.5 * 0.25 * -0.4])


def test_gated_tanks_and_later_decisions_are_left_out(tmp_path):
    prefix = write_export(tmp_path, {1.0: 0.8}, gated=True)
    assert len(fp.armed_decisions(prefix, 0.998)) == 4 * 16
    d = pd.read_csv(prefix + ".csv", sep=";").assign(step=np.arange(128) % 2 * 50)
    r = pd.read_csv(prefix + "_rewards.csv", sep=";").assign(step=np.arange(128) % 2 * 50)
    d.to_csv(prefix + ".csv", sep=";", index=False)
    r.to_csv(prefix + "_rewards.csv", sep=";", index=False)
    assert set(fp.armed_decisions(prefix, 0.998, seconds=2).step) == {0}
