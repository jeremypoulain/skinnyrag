"""The eval and compare commands score run files on the chosen split."""

import json

import pytest

from skinnyrag.cli import main


def _write_jsonl(path, rows: list[dict]) -> str:
    """Write rows as JSON lines and return the path as text."""
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return str(path)


def _ranked(*source_ids: str) -> list[dict]:
    """A ranked pool whose passage n covers characters 0 to 100 of the n-th source."""
    return [
        {"rank": rank, "passage_id": f"p-{source}", "source_id": source, "source_version": "v1", "start": 0, "end": 100}
        for rank, source in enumerate(source_ids, 1)
    ]


def test_eval_and_compare_score_run_files_on_the_chosen_split(tmp_path, capsys):
    # Bug caught: eval scoring both splits when one is asked, compare pairing the wrong runs, or the pooled
    # interval missing when several --pair are given.
    span = {"source_id": "gold.md", "source_version": "v1", "start": 10, "end": 20}
    questions = _write_jsonl(
        tmp_path / "questions.jsonl",
        [
            {"query_id": "t1", "question": "?", "split": "test", "facts": [{"fact_id": "f", "support": [[span]]}]},
            {"query_id": "t2", "question": "?", "split": "test", "facts": [{"fact_id": "f", "support": [[span]]}]},
            {"query_id": "d1", "question": "?", "split": "dev", "facts": [{"fact_id": "f", "support": [[span]]}]},
        ],
    )
    pool = ["x1.md", "x2.md", "x3.md", "x4.md", "x5.md", "x6.md"]
    base = _write_jsonl(
        tmp_path / "base.jsonl",
        [
            {"query_id": "t1", "ranked": _ranked(*pool, "gold.md")},  # gold at rank 7
            {"query_id": "t2", "ranked": _ranked("gold.md", *pool)},  # gold at rank 1
            {"query_id": "d1", "ranked": _ranked(*pool)},  # never found
        ],
    )
    new = _write_jsonl(
        tmp_path / "new.jsonl",
        [
            {"query_id": "t1", "ranked": _ranked("x1.md", "gold.md", *pool[1:])},  # gold at rank 2
            {"query_id": "t2", "ranked": _ranked("gold.md", *pool)},
            {"query_id": "d1", "ranked": _ranked(*pool)},
        ],
    )

    # eval on the test split only: one question has the gold at rank 7, the other at rank 1.
    main(["eval", base, "--questions", questions, "--split", "test", "--json"])
    summary = json.loads(capsys.readouterr().out)
    assert summary["questions"] == 2
    assert summary["recall"]["R@5"] == 0.5
    assert summary["recall"]["R@10"] == 1.0
    assert summary["MRR@10"] == pytest.approx((1 / 7 + 1) / 2)

    # compare: t1 moves into the top 5, so the mean R@5 difference is +0.5; two pairs give a pooled interval.
    main(["compare", base, new, "--questions", questions, "--split", "test", "--json"])
    comparison = json.loads(capsys.readouterr().out)
    assert comparison["pairs"][0]["difference"]["mean"] == 0.5
    assert comparison["pooled"] is None
    main(["compare", "--pair", base, new, questions, "--pair", base, new, questions, "--split", "test", "--json"])
    assert json.loads(capsys.readouterr().out)["pooled"]["mean"] == 0.5


def test_compare_refuses_questions_without_a_positional_pair(capsys):
    # Bug caught: --questions silently ignored when no positional BASE NEW pair is given.
    with pytest.raises(SystemExit) as exit_info:
        main(["compare", "--questions", "questions.jsonl"])
    assert exit_info.value.code == 2
    assert "--questions applies to the positional BASE NEW pair" in capsys.readouterr().err


def test_eval_reports_answer_metrics_with_the_gold_answers_next_to_the_questions(tmp_path, capsys):
    # Bug caught: answers of a --generate run ignored by eval, gold_answers.jsonl not found next to the
    # questions file, or EM/F1 printed as zero instead of left out when the gold file is absent.
    span = {"source_id": "gold.md", "source_version": "v1", "start": 10, "end": 20}
    fact = [{"fact_id": "f", "support": [[span]]}]
    questions = _write_jsonl(
        tmp_path / "questions.jsonl",
        [{"query_id": query_id, "question": "?", "split": "dev", "facts": fact} for query_id in ("q1", "q2")],
    )
    answer = {"prompt_version": "reader_v1", "passages": 5, "abstained": False, "finish_reason": "stop"}
    run = _write_jsonl(
        tmp_path / "run.jsonl",
        [
            {"query_id": "q1", "ranked": _ranked("gold.md"), "answer": "Paris", **answer},
            {"query_id": "q2", "ranked": _ranked("x.md"), "answer": "the Paris region", **answer},
        ],
    )

    # Without gold answers: the answer counts are there, EM and F1 are left out.
    main(["eval", run, "--questions", questions, "--json"])
    assert json.loads(capsys.readouterr().out)["answers"]["exact_match"] is None

    # With gold answers: EM 1 and 0; F1 1 and 2/3 ("paris region" against "paris": precision 1/2, recall 1).
    _write_jsonl(tmp_path / "gold_answers.jsonl", [{"query_id": q, "gold_answers": ["Paris"]} for q in ("q1", "q2")])
    main(["eval", run, "--questions", questions, "--json"])
    answers = json.loads(capsys.readouterr().out)["answers"]
    assert answers["exact_match"]["mean"] == 0.5
    assert answers["f1"]["mean"] == pytest.approx((1 + 2 / 3) / 2)
    assert answers["unsupported_answers"] == 1


def test_compare_metric_em_pairs_the_answers_and_refuses_a_run_without_answers(tmp_path, capsys):
    # Bug caught: --metric em comparing R@k instead, a right answer not counted as gained, or a retrieval-only
    # run compared as if every answer were wrong.
    span = {"source_id": "gold.md", "source_version": "v1", "start": 10, "end": 20}
    fact = [{"fact_id": "f", "support": [[span]]}]
    questions = _write_jsonl(
        tmp_path / "questions.jsonl",
        [{"query_id": query_id, "question": "?", "split": "dev", "facts": fact} for query_id in ("q1", "q2")],
    )
    _write_jsonl(tmp_path / "gold_answers.jsonl", [{"query_id": q, "gold_answers": ["Paris"]} for q in ("q1", "q2")])
    answer = {"ranked": _ranked("gold.md"), "prompt_version": "reader_v1", "passages": 5}
    base = _write_jsonl(
        tmp_path / "base.jsonl",
        [{"query_id": "q1", "answer": "Paris", **answer}, {"query_id": "q2", "answer": "Lyon", **answer}],
    )
    new = _write_jsonl(
        tmp_path / "new.jsonl",
        [{"query_id": "q1", "answer": "Paris", **answer}, {"query_id": "q2", "answer": "paris.", **answer}],
    )

    main(["compare", base, new, "--questions", questions, "--metric", "em", "--json"])
    pair = json.loads(capsys.readouterr().out)["pairs"][0]
    assert (pair["base_mean"], pair["new_mean"], pair["gained"], pair["lost"]) == (0.5, 1.0, 1, 0)

    retrieval_only = _write_jsonl(tmp_path / "retrieval.jsonl", [{"query_id": q, "ranked": []} for q in ("q1", "q2")])
    with pytest.raises(SystemExit) as exit_info:
        main(["compare", retrieval_only, new, "--questions", questions, "--metric", "em"])
    assert exit_info.value.code == 2
    assert "holds no answer" in capsys.readouterr().err
