"""Stage runs: the pool-order run calls no Decider, the no-requery run sends the dense list to the Decider."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from cli_support import DIMENSION, build_index, endpoint_args, write_questions
from fakes import FakeDeciderServer, FakeEmbeddingServer
from skinnyrag.retrieval.pipeline import RetrievalPipeline
from skinnyrag.retrieval.store import MilvusStore

SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "stage_runs.py"
SCRIPT_SPEC = importlib.util.spec_from_file_location("stage_runs", SCRIPT_PATH)
stage_runs = importlib.util.module_from_spec(SCRIPT_SPEC)
SCRIPT_SPEC.loader.exec_module(stage_runs)


def _run_script(monkeypatch, mode: str, run_arguments: list[str]) -> None:
    """Run the script in this process; the pipeline methods it replaces are restored after the test."""
    for name in ("_dense_search", "_score_candidates", "_requery"):
        monkeypatch.setattr(RetrievalPipeline, name, getattr(RetrievalPipeline, name))
    monkeypatch.setattr(stage_runs, "DENSE_IDS_BY_QUESTION", {})
    monkeypatch.setattr(sys, "argv", ["stage_runs.py", mode, "--", *run_arguments])
    stage_runs.main()


def _ranked_ids(path: Path) -> list[tuple[str, list[str]]]:
    """Read the query ids and ranked passage ids of a run file, in file order."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [(row["query_id"], [entry["passage_id"] for entry in row["ranked"]]) for row in rows]


@pytest.mark.integration
def test_pool_order_run_sends_no_decider_call_and_writes_the_dense_run(tmp_path, monkeypatch):
    # Bug caught: a Decider call (or its /health check) left in the pool-order run, so the "no Decider" row needs a
    # server or a paid route; or a dense file out of the order of the questions file.
    out = tmp_path / "pool.jsonl"
    with FakeEmbeddingServer(dimension=8) as embedding_server, FakeDeciderServer() as decider_server:
        index_dir = build_index(tmp_path, embedding_server)
        arguments = ["run", index_dir, "--questions", write_questions(tmp_path), "--out", str(out)]
        _run_script(monkeypatch, "pool-order", [*arguments, *endpoint_args(embedding_server, decider_server)])

    assert decider_server.requests == []
    assert decider_server.health_requests == 0
    pool_rows, dense_rows = _ranked_ids(out), _ranked_ids(tmp_path / "pool.dense.jsonl")
    assert [query_id for query_id, _ids in dense_rows] == ["q1", "q2"]
    for (_query_id, pool_ids), (_dense_id, dense_ids) in zip(pool_rows, dense_rows, strict=True):
        assert pool_ids[0] == dense_ids[0]  # the pool starts with the best dense passage


@pytest.mark.integration
def test_pool_order_run_needs_no_decider_option_and_no_key(tmp_path, monkeypatch):
    # Bug caught: pool-order still needs --decider, so the "no Decider" row asks for a server or an API key that it
    # never uses (the stage runs of 2026-12-21 failed this way with --decider openrouter and no OPENROUTER_API_KEY).
    for name in ("OPENROUTER_API_KEY", "OPENCODE_GO_API_KEY", "NVIDIA_NIM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    out = tmp_path / "pool.jsonl"
    with FakeEmbeddingServer(dimension=8) as embedding_server:
        index_dir = build_index(tmp_path, embedding_server)
        arguments = ["run", index_dir, "--questions", write_questions(tmp_path), "--out", str(out)]
        embedder = ["--embedder", embedding_server.base_url, "--embedder-dimension", str(DIMENSION)]
        _run_script(monkeypatch, "pool-order", [*arguments, *embedder])

    assert [query_id for query_id, _ids in _ranked_ids(out)] == ["q1", "q2"]


@pytest.mark.integration
def test_no_requery_run_sends_the_dense_top_passages_to_the_decider(tmp_path, monkeypatch):
    # Bug caught: the requery still embedded or merged into the pool, so the "no requery" row measures the full
    # chain; or the Decider reading the passages in another order than the dense search.
    out = tmp_path / "norequery.jsonl"
    with FakeEmbeddingServer(dimension=8) as embedding_server, FakeDeciderServer() as decider_server:
        index_dir = build_index(tmp_path, embedding_server)
        requests_before = len(embedding_server.requests)
        arguments = ["run", index_dir, "--questions", write_questions(tmp_path), "--out", str(out)]
        _run_script(monkeypatch, "no-requery", [*arguments, *endpoint_args(embedding_server, decider_server)])
        question_requests = len(embedding_server.requests) - requests_before

    assert question_requests == 1  # the two questions in one request, and no requery texts
    dense_ids_by_query = dict(_ranked_ids(tmp_path / "norequery.dense.jsonl"))
    questions = {"q1": "Tell me about topic 2 cats", "q2": "Tell me about topic 4 cats"}
    with MilvusStore.open(Path(index_dir)) as store:
        expected = {
            questions[query_id]: [passage.text for passage in store.passages(ids[:15])]
            for query_id, ids in dense_ids_by_query.items()
        }
    assert {request["query"]: request["passages"] for request in decider_server.requests} == expected
