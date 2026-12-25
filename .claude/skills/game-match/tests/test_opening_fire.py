import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import opening_fire as of  # noqa: E402


def write_matches(tmp_path, fired_in_the_void):
    """One tank per match, 20 decisions: on target for 1 s then in the void, one shell each on-target decision."""
    rows = []
    for match, void in enumerate(fired_in_the_void):
        for k in range(20):
            on_target = k < 10
            rows.append((match, (k + 1) * 0.1, 0, 1, 0.3, 1 if on_target else int(k < 10 + void), 0,
                         0.0 if on_target else 90.0, 100.0))
    cols = ["match", "second", "tank", "alive", "shells", "fired", "hits", "best_angle", "best_distance"]
    prefix = str(tmp_path / "match")
    pd.DataFrame(rows, columns=cols).to_csv(prefix + "_tanks.csv", sep=";", index=False)
    return prefix


def test_rates_are_pooled_and_spread_over_matches(tmp_path):
    pooled, mean, sd = of.over_matches(of.load(write_matches(tmp_path, [0, 4])), 10.0)
    assert pooled["0-10 s, on target (<3 m): shells/s"] == pytest.approx(10.0)
    assert pooled["0-10 s, void (>=32 m): shells/s"] == pytest.approx(2.0)
    assert mean["0-10 s, void (>=32 m): shells/s"] == pytest.approx(2.0)
    assert sd["0-10 s, void (>=32 m): shells/s"] == pytest.approx(8 ** 0.5)
    assert pooled["0-10 s: shells per tank"] == pytest.approx(12.0)


def test_the_opening_window_leaves_later_fire_out(tmp_path):
    readings = of.readings(of.load(write_matches(tmp_path, [4, 4])), 1.0)
    assert readings["0-1 s: shells per tank"] == pytest.approx(10.0)
    assert readings["match, void (>=32 m): shells/s"] == pytest.approx(4.0)
