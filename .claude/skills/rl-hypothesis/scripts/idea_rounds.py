"""What the idea rounds yield: rounds -> candidates -> standing -> picked -> trained -> validated by a game match.

Input: round notes (default: every .claude/knowledge/comparisons/*_ideas-*.md), each closing on the table
| viewpoint | mechanism | stopped at | picked | run | game |, one row per candidate.
A candidate is standing when `stopped at` is « standing », picked when `picked` is filled, trained when `run` is
filled (an empty cell or a dash is not filled), validated when `game` starts with « validated »; a filled `game`
cell otherwise starts with « rejected ».
Output: one line per viewpoint and one for all; then each note left out, with why: no table, a row that is not six
cells, a `game` cell that holds neither verdict. A note left out counts for nothing, zero included.
Usage: idea_rounds.py [<note> ...]
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

COLUMNS = ["viewpoint", "mechanism", "stopped at", "picked", "run", "game"]
STAGES = ["candidates", "standing", "picked", "trained", "validated"]
NOTES = Path(__file__).resolve().parents[3] / "knowledge" / "comparisons"


def cells(line):
    """Cells of a markdown table row, None for any other line."""
    line = line.strip()
    if len(line) < 2 or not (line.startswith("|") and line.endswith("|")):
        return None
    return [c.strip() for c in re.split(r"(?<!\\)\|", line[1:-1])]


def bare(cell):
    """A cell without its quotation marks and emphasis, lower case."""
    return cell.strip("«»\"'`* \u00a0").lower()


def filled(cell):
    return bare(cell) not in ("", "-", "–", "—")


def candidates(text):
    """Rows of the last candidate table of a note as dicts; raises ValueError saying why the note is left out."""
    lines = [cells(line) for line in text.splitlines()]
    heads = [i for i, row in enumerate(lines) if row is not None and [bare(c) for c in row] == COLUMNS]
    if not heads:
        raise ValueError("no table")
    rows = []
    for row in lines[heads[-1] + 1:]:
        if row is None:
            break
        if all(set(c) <= set("-: ") for c in row):
            continue
        if len(row) != len(COLUMNS):
            raise ValueError(f"a row of {len(row)} cells")
        rows.append(dict(zip(COLUMNS, row)))
    return rows


def stages(row):
    """The stages of the funnel a candidate reached; raises ValueError on a `game` cell that holds no verdict."""
    game = bare(row["game"])
    if filled(row["game"]) and not game.startswith(("validated", "rejected")):
        raise ValueError(f"game cell « {row['game']} »")
    return dict(candidates=True, standing=bare(row["stopped at"]) == "standing", picked=filled(row["picked"]),
                trained=filled(row["run"]), validated=game.startswith("validated"))


def funnel(notes):
    """Counts per viewpoint and under « all » (rounds, then STAGES), and the notes left out as {name: why}."""
    counts = defaultdict(lambda: dict.fromkeys(["rounds"] + STAGES, 0))
    left_out = {}
    for name, text in notes.items():
        try:
            reached = [(bare(row["viewpoint"]) if filled(row["viewpoint"]) else "none", stages(row))
                       for row in candidates(text)]
        except ValueError as why:
            left_out[name] = str(why)
            continue
        for key in {"all"} | {viewpoint for viewpoint, _ in reached}:
            counts[key]["rounds"] += 1
        for viewpoint, stage in reached:
            for key in ("all", viewpoint):
                for reached_stage, hit in stage.items():
                    counts[key][reached_stage] += hit
    return dict(counts), left_out


def main(paths):
    paths = [Path(p) for p in paths] or sorted(NOTES.glob("*_ideas-*.md"))
    counts, left_out = funnel({p.name: p.read_text() for p in paths})
    print("viewpoint;" + ";".join(["rounds"] + STAGES))
    for key in sorted(counts, key=lambda k: (k == "all", k)):
        print(key + ";" + ";".join(str(counts[key][c]) for c in ["rounds"] + STAGES))
    for name, why in left_out.items():
        print(f"left out;{name};{why}")


if __name__ == "__main__":
    main(sys.argv[1:])
