"""Run and question files: every broken input is refused, so it never turns into a recall of zero."""

import json

import pytest

from skinnyrag.eval.runs import read_questions, read_run, select_rankings

SPAN = {"source_id": "a.md", "source_version": "v1", "start": 0, "end": 10}


def _entry(rank: int, passage_id: str, **span_overrides: object) -> dict[str, object]:
    """One ranked-pool entry of a run file."""
    return {"rank": rank, "passage_id": passage_id, **SPAN, **span_overrides}


def _question(query_id: str, split: str = "test", facts: list[object] | None = None) -> dict[str, object]:
    """One question row with one single-span fact unless facts are given."""
    if facts is None:
        facts = [{"fact_id": "f1", "support": [[SPAN]]}]
    return {"query_id": query_id, "question": "q?", "split": split, "facts": facts}


def _write(path, rows: list[dict[str, object]]):
    """Write rows as JSON lines and return the path."""
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("rows", "pattern"),
    [
        ([{"query_id": "q1", "pool_ids": ["p1"]}], "no 'ranked' list"),
        ([{"query_id": "q1", "ranked": [_entry(1, "p1"), _entry(3, "p2")]}], "must have rank 2"),
        ([{"query_id": "q1", "ranked": [_entry(2, "p1")]}], "must have rank 1"),
        ([{"query_id": "q1", "ranked": []}, {"query_id": "q1", "ranked": []}], "appears twice"),
        (
            [
                {"query_id": "q1", "ranked": [_entry(1, "p1")]},
                {"query_id": "q2", "ranked": [_entry(1, "p1", end=11)]},
            ],
            "two different spans",
        ),
        ([{"query_id": "q1", "ranked": [_entry(1, "p1", start=True)]}], "start must be an integer"),
        ([{"query_id": "q1", "ranked": [_entry(True, "p1")]}], "must have rank 1"),
        ([{"query_id": "q1", "ranked": [_entry(1.0, "p1")]}], "must have rank 1"),
    ],
)
def test_read_run_refuses_broken_rankings(tmp_path, rows, pattern):
    # Bug caught: an old run without spans, a truncated or reordered pool, a duplicated question or a passage
    # with two spans silently giving wrong recall numbers.
    with pytest.raises(ValueError, match=pattern):
        read_run(_write(tmp_path / "run.jsonl", rows))


@pytest.mark.parametrize(
    ("rows", "pattern"),
    [
        ([_question("q1"), _question("q1")], "appears twice"),
        ([_question("q1", facts=[{"fact_id": "f1", "support": [[{**SPAN, "end": 0}]]}])], "must be after its start"),
        ([_question("q1", facts=[{"fact_id": "f", "support": [[SPAN]]}] * 2)], "share one fact_id"),
        ([_question("q1", split="train")], "split must be"),
        ([_question("q1", facts=[{"fact_id": "f1", "support": [[]]}])], "non-empty list of spans"),
    ],
)
def test_read_questions_refuses_invalid_gold(tmp_path, rows, pattern):
    # Bug caught: a gold span that no passage can cover, or a duplicated fact counted twice in the recall.
    with pytest.raises(ValueError, match=pattern):
        read_questions(_write(tmp_path / "questions.jsonl", rows))


def test_select_rankings_keeps_one_split_and_refuses_unknown_or_missing_questions(tmp_path):
    # Bug caught: scoring the wrong split, a run of another question file accepted, or a missing question
    # counted as zero recall instead of an error.
    questions = read_questions(_write(tmp_path / "q.jsonl", [_question("d1", "dev"), _question("t1", "test")]))
    rankings = read_run(
        _write(
            tmp_path / "run.jsonl",
            [{"query_id": "d1", "ranked": [_entry(1, "p1")]}, {"query_id": "t1", "ranked": [_entry(1, "p1")]}],
        )
    )

    kept, selected = select_rankings(questions, rankings, split="test", run_name="run")
    assert [question.query_id for question in kept] == ["t1"]
    assert list(selected) == ["t1"]

    with pytest.raises(ValueError, match="not in the question file"):
        select_rankings(questions[:1], rankings, split=None, run_name="run")
    with pytest.raises(ValueError, match="no ranking for 1 of 2"):
        select_rankings(questions, {"d1": rankings["d1"]}, split=None, run_name="run")
