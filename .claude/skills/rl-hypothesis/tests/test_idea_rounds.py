"""Known answer of the idea-round funnel: a note without its table is left out, not counted as an empty round."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from idea_rounds import funnel  # noqa: E402

HEAD = "| viewpoint | mechanism | stopped at | picked | run | game |\n|---|---|---|---|---|---|\n"
ROUND = ("# Idea round\n\n| design | R |\n|---|---|\n| today | 0.66 |\n\n" + HEAD
         + "| control engineer | a | the flaw: sign | | | |\n"
         + "| control engineer | b | « standing » | « le b » | train_601 | validated, game_labels 2027-01-02 |\n"
         + "| animal trainer | c | standing | yes | train_602 | rejected |\n"
         + "| — | d | standing | — | | |\n")


def test_each_stage_is_counted_per_viewpoint_and_for_all():
    counts, left_out = funnel({"a.md": ROUND, "b.md": HEAD + "| animal trainer | e | the archive | | | |\n"})
    assert left_out == {}
    assert counts["all"] == dict(rounds=2, candidates=5, standing=3, picked=2, trained=2, validated=1)
    assert counts["control engineer"] == dict(rounds=1, candidates=2, standing=1, picked=1, trained=1, validated=1)
    assert counts["animal trainer"] == dict(rounds=2, candidates=2, standing=1, picked=1, trained=1, validated=0)
    assert counts["none"] == dict(rounds=1, candidates=1, standing=1, picked=0, trained=0, validated=0)


def test_a_note_that_cannot_be_read_is_left_out_with_its_reason():
    counts, left_out = funnel({
        "no_table.md": "# Idea round\n\n| design | R |\n|---|---|\n| today | 0.66 |\n",
        "short_row.md": HEAD + "| control engineer | a | standing |\n",
        "free_game.md": HEAD + "| control engineer | a | standing | yes | train_601 | better aim |\n",
    })
    assert counts == {}
    assert left_out == {"no_table.md": "no table", "short_row.md": "a row of 3 cells",
                        "free_game.md": "game cell « better aim »"}


def test_an_empty_table_is_a_round_without_candidates():
    counts, left_out = funnel({"empty.md": HEAD})
    assert left_out == {}
    assert counts["all"] == dict(rounds=1, candidates=0, standing=0, picked=0, trained=0, validated=0)
