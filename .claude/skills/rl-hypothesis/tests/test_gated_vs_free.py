"""Known answers of the gated-against-free reading: a planted gap is read, shuffled labels read zero."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from gated_vs_free import match_table, paired_difference, probe_table, shuffled_difference  # noqa: E402


def planted(gap, episodes=40, tanks=8):
    rng = np.random.default_rng(1)
    rows = []
    for episode in range(episodes):
        level = rng.normal(0, 5)
        for tank in range(tanks):
            gated = tank < tanks // 2
            rows.append(dict(episode=episode, tank=tank, gated=gated, pay=level + gap * gated + rng.normal(0, 0.1)))
    return pd.DataFrame(rows)


def test_planted_gap_is_read_despite_the_episode_level():
    mean, se, n = paired_difference(planted(1.0), "pay", "episode")
    assert n == 40
    assert abs(mean - 1.0) < 3 * se < 0.1


def test_shuffled_labels_read_zero():
    table = planted(1.0)
    mean, sd = shuffled_difference(table, "pay", "episode", np.random.default_rng(0), draws=100)
    assert abs(mean) < 3 * sd / np.sqrt(100) + 0.05
    assert sd < 0.5


def test_probe_table_discounts_from_the_first_decision(tmp_path):
    prefix = str(tmp_path / "export")
    pd.DataFrame(dict(episode=0, step=[0, 1, 0, 1], tank=[0, 0, 1, 1], fire_gated=[1, 1, 0, 0])).to_csv(
        prefix + ".csv", sep=";", index=False)
    pd.DataFrame(dict(episode=0, step=[0, 1, 0, 1], tank=[0, 0, 1, 1], reward=[1.0, 1.0, 0.0, 2.0], done=0,
                      truncated=0, hit=[0.5, 0.0, 0.0, 0.0], kill=0.0, received=[0.0, 0.0, -0.5, 0.0],
                      death=[0.0, 0.0, 0.0, -1.0], fired=[1, 0, 0, 0], hits=[1, 0, 0, 0])).to_csv(
        prefix + "_rewards.csv", sep=";", index=False)
    t = probe_table(prefix, gamma=0.5, window=1).set_index("tank")
    assert t.loc[0, "ret"] == 1.5 and t.loc[1, "ret"] == 1.0
    assert t.loc[0, "own_before"] == 1.5 and t.loc[0, "own_from"] == 0.0
    assert t.loc[0, "gated"] and not t.loc[1, "gated"]
    assert t.loc[0, "dealt_minus_received"] == 0.5 and t.loc[1, "dealt_minus_received"] == -0.5
    assert t.loc[1, "died"] == 1.0 and t.loc[0, "died"] == 0.0


def test_match_table_sums_the_rows_and_reads_dry_among_the_living(tmp_path):
    prefix = str(tmp_path / "export")
    pd.DataFrame(dict(match=0, second=[9.9, 9.9, 10.0, 10.0, 20.0, 20.0], tank=[0, 1, 0, 1, 0, 1],
                      alive=[1, 1, 1, 0, 1, 0], out_of_shells=[0, 1, 1, 1, 1, 1], fired=[1, 2, 1, 0, 0, 0],
                      hits=[0, 1, 1, 0, 0, 0], kills=[0, 0, 1, 0, 0, 0], fire_held=[1, 0, 1, 0, 1, 0])).to_csv(
        prefix + "_tanks.csv", sep=";", index=False)
    t = match_table(prefix).set_index("tank")
    assert t.loc[0, "hits"] == 1 and t.loc[0, "kills"] == 1 and t.loc[1, "fired"] == 2
    assert t.loc[0, "dry_at_10s"] == 1 and np.isnan(t.loc[1, "dry_at_10s"])
    assert t.loc[0, "alive_at_end"] == 1.0 and t.loc[1, "alive_at_end"] == 0.0
