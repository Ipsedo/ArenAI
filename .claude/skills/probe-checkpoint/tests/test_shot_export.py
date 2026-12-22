import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from shot_export import read_shots, shot_rows  # noqa: E402

PAIRED = "episode;tank;fire_step;land_step;hit;miss\n0;1;4;8;1;0.5\n0;1;5;8;0;12\n"
OLDEST_PENDING = "episode;tank;fire_step;land_step\n0;1;4;8\n"


def export(tmp_path, text):
    path = tmp_path / "save_1_side500_shots.csv"
    path.write_text(text)
    return str(path)


def test_each_reader_gives_one_row_per_shell(tmp_path):
    path = export(tmp_path, PAIRED)
    assert read_shots(path).hit.tolist() == [1, 0]
    assert [r["miss"] for r in shot_rows(path)] == ["0.5", "12"]


@pytest.mark.parametrize("reader", [read_shots, shot_rows])
def test_export_without_hit_column_is_refused(tmp_path, reader):
    path = export(tmp_path, OLDEST_PENDING)
    with pytest.raises(SystemExit, match="no `hit` column") as refusal:
        reader(path)
    assert path in str(refusal.value)
