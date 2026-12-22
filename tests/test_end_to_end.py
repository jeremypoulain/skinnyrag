"""End to end on a small made-up corpus: index, search and run with the fake servers."""

import json
from pathlib import Path

import pytest

from fakes import FakeDeciderServer, FakeEmbeddingServer, pinned_tokenizer_path, read_json_lines
from skinnyrag import defaults
from skinnyrag.cli import main

pytestmark = pytest.mark.integration

DIMENSION = 1024
DATA_DIR = Path(__file__).parent / "data" / "e2e"
CORPUS_DIR = DATA_DIR / "corpus"
QUESTIONS_PATH = DATA_DIR / "questions.jsonl"


def _embedder_arguments(embedding_server: FakeEmbeddingServer) -> list[str]:
    """Embedder arguments for the fake embedding server."""
    return ["--embedder", embedding_server.base_url, "--embedder-dimension", str(DIMENSION)]


def _endpoint_arguments(embedding_server: FakeEmbeddingServer, decider_server: FakeDeciderServer) -> list[str]:
    """Endpoint arguments for the fake embedding server and the fake Decider server."""
    return [*_embedder_arguments(embedding_server), "--decider", decider_server.base_url]


def test_index_search_and_run_find_both_gold_passages(tmp_path, capsys, monkeypatch):
    # Bug caught: a broken requery merge leaving the second gold passage out of the top 5, a bulk
    # run that ranks differently from a single search, or a rebuilt index that ranks differently.
    # The tokenizer only cuts the passages; the test skips when its pinned file is absent.
    tokenizer_path = pinned_tokenizer_path()
    if tokenizer_path is None:
        pytest.skip(f"pinned tokenizer.json not found (set {defaults.TOKENIZER_PATH_VARIABLE} or download it)")
    monkeypatch.setenv(defaults.TOKENIZER_PATH_VARIABLE, str(tokenizer_path))

    # Read the questions and their two gold passages, then index the corpus with word-count vectors.
    # The word counts make passages that share words rank high, so the search has to work for real.
    question_rows = read_json_lines(QUESTIONS_PATH)
    assert len(question_rows) == 5
    assert all(len(row["gold"]) == 2 for row in question_rows)
    first_run_path = tmp_path / "first-run.jsonl"

    # Index the corpus, run every question, and keep the run file bytes for the determinism check.
    with (
        FakeEmbeddingServer(dimension=DIMENSION, bag_of_words=True) as embedding_server,
        FakeDeciderServer() as decider_server,
    ):
        embedder_arguments = _embedder_arguments(embedding_server)
        endpoint_arguments = _endpoint_arguments(embedding_server, decider_server)
        first_index_dir = tmp_path / "first-index"
        main(["index", str(CORPUS_DIR), "--out", str(first_index_dir), *embedder_arguments])
        main(
            [
                "run",
                str(first_index_dir),
                "--questions",
                str(QUESTIONS_PATH),
                "--out",
                str(first_run_path),
                *endpoint_arguments,
            ]
        )
        first_run_bytes = first_run_path.read_bytes()
        run_rows = read_json_lines(first_run_path)
        capsys.readouterr()
        assert [row["query_id"] for row in run_rows] == [row["query_id"] for row in question_rows]

        # Check that both gold passages of every question are in the top 5 hits of the run.
        # A gold passage is found by its source document and a piece of its text, never by its id.
        run_rows_by_id = {row["query_id"]: row for row in run_rows}
        for question_row in question_rows:
            top_hits = run_rows_by_id[question_row["query_id"]]["hits"][:5]
            assert len(top_hits) == 5
            for gold in question_row["gold"]:
                found = any(hit["source_id"] == gold["source_id"] and gold["text"] in hit["text"] for hit in top_hits)
                assert found, (
                    f"gold passage from {gold['source_id']} is not in the top 5 "
                    f"for question {question_row['question']!r}: "
                    f"{[(hit['source_id'], hit['text'][:60]) for hit in top_hits]}"
                )

        # Search each question on its own and check that the hits match the bulk run exactly.
        for question_row in question_rows:
            main(
                [
                    "search",
                    str(first_index_dir),
                    question_row["question"],
                    *endpoint_arguments,
                ]
            )
            search_hits = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
            assert search_hits == run_rows_by_id[question_row["query_id"]]["hits"]

        # Build a second index from the same documents, run the questions again, and compare the bytes.
        # The same documents must give byte-identical output, so ties and order come from the data alone.
        second_index_dir = tmp_path / "second-index"
        second_run_path = tmp_path / "second-run.jsonl"
        main(["index", str(CORPUS_DIR), "--out", str(second_index_dir), *embedder_arguments])
        main(
            [
                "run",
                str(second_index_dir),
                "--questions",
                str(QUESTIONS_PATH),
                "--out",
                str(second_run_path),
                *endpoint_arguments,
            ]
        )
        assert second_run_path.read_bytes() == first_run_bytes
