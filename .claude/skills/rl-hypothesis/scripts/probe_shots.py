"""`read_shots(path)` of probe-checkpoint's `shot_export.py`, for the scripts of this folder."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "probe-checkpoint" / "scripts"))

from shot_export import read_shots  # noqa: E402, F401
