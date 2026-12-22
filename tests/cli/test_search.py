"""The search and run commands: hits as JSON lines, the ranked pool, embed-ahead, cache-only, question ids."""

import json

import pytest

from cli_support import DIMENSION, QUESTIONS, build_index, endpoint_args, write_questions
from fakes import FakeChatServer, FakeDeciderServer, FakeEmbeddingServer, read_json_lines
from skinnyrag import defaults, run_file
from skinnyrag.cli import main


@pytest.mark.integration
def test_search_prints_hits_as_json_lines(tmp_path, capsys):
    # Bug caught: hits printed as prose, or ranks starting at 0, which no downstream tool can parse.
    with FakeEmbeddingServer(dimension=DIMENSION) as embedding_server, FakeDeciderServer() as decider_server:
        index_dir = build_index(tmp_path, embedding_server)
        main(
            [
                "search",
                index_dir,
                QUESTIONS[0]["question"],
                "--top-k",
                "3",
                *endpoint_args(embedding_server, decider_server),
            ]
        )
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert [row["rank"] for row in lines] == [1, 2, 3]
    assert all(row["passage_id"].startswith("p") for row in lines)
    assert all(row["scored_by"] == "decider" for row in lines)


@pytest.mark.integration
def test_run_bulk_writes_one_pool_line_per_question(tmp_path):
    # Bug caught: bulk run writing only the top hits, or writing the questions in the wrong order.
    with FakeEmbeddingServer(dimension=DIMENSION) as embedding_server, FakeDeciderServer() as decider_server:
        index_dir = build_index(tmp_path, embedding_server)
        out_path = tmp_path / "run.jsonl"
        main(
            [
                "run",
                index_dir,
                "--questions",
                write_questions(tmp_path),
                "--out",
                str(out_path),
                *endpoint_args(embedding_server, decider_server),
            ]
        )
        rows = read_json_lines(out_path)
    assert [row["query_id"] for row in rows] == ["q1", "q2"]
    assert all([entry["rank"] for entry in row["ranked"]] == [1, 2, 3, 4, 5, 6] for row in rows)
    assert all(
        set(entry) == {"rank", "passage_id", "source_id", "source_version", "start", "end"}
        for row in rows
        for entry in row["ranked"]
    )
    assert all(
        [hit["passage_id"] for hit in row["hits"]] == [entry["passage_id"] for entry in row["ranked"][:5]]
        for row in rows
    )
    assert all(row["timings"] is None for row in rows)


@pytest.mark.integration
def test_run_per_question_with_trace_records_timings(tmp_path):
    # Bug caught: --trace accepted but timings dropped, which breaks the latency measurement.
    with FakeEmbeddingServer(dimension=DIMENSION) as embedding_server, FakeDeciderServer() as decider_server:
        index_dir = build_index(tmp_path, embedding_server)
        out_path = tmp_path / "run.jsonl"
        main(
            [
                "run",
                index_dir,
                "--questions",
                write_questions(tmp_path),
                "--out",
                str(out_path),
                "--per-question",
                "--trace",
                *endpoint_args(embedding_server, decider_server),
            ]
        )
        rows = read_json_lines(out_path)
    assert all(row["timings"] is not None for row in rows)
    assert all(set(row["timings"]) >= {"embed_query", "dense_search", "mdr_embed", "decider", "total"} for row in rows)


@pytest.mark.integration
def test_run_embed_ahead_warms_only_the_embedding_cache(tmp_path, capsys, monkeypatch):
    # Bug caught: embed-ahead scoring with the Decider, which defeats the two-phase rental flow; or
    # embed-ahead refusing to start without a --decider, its key or its cache, none of which it uses.
    monkeypatch.delenv(defaults.OPENROUTER_KEY_VARIABLE, raising=False)
    with FakeEmbeddingServer(dimension=DIMENSION) as embedding_server:
        index_dir = build_index(tmp_path, embedding_server)
        cache_path = tmp_path / "embeddings.sqlite3"
        main(
            [
                "run",
                index_dir,
                "--questions",
                write_questions(tmp_path),
                "--embed-ahead",
                "--embedding-cache",
                str(cache_path),
                "--embedder",
                embedding_server.base_url,
                "--embedder-dimension",
                str(DIMENSION),
            ]
        )
        report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])["embed_ahead"]
        assert cache_path.exists()
    assert report["questions"] == 2
    assert report["texts"] >= 2


@pytest.mark.integration
def test_run_two_phase_flow_reads_embeddings_from_the_cache_and_scores_live(tmp_path):
    # Bug caught: --cache-only refusing to start without a Decider cache, which breaks the two-phase rental
    # flow (embed ahead, then score with only the Decider on the card); or cache-only with no cache at all
    # accepted, which would only make live calls.
    with FakeEmbeddingServer(dimension=DIMENSION) as embedding_server, FakeDeciderServer() as decider_server:
        index_dir = build_index(tmp_path, embedding_server)
        questions_path = write_questions(tmp_path)
        cache_path = tmp_path / "embeddings.sqlite3"
        embedder_args = ["--embedder", embedding_server.base_url, "--embedder-dimension", str(DIMENSION)]
        main(
            [
                "run",
                index_dir,
                "--questions",
                questions_path,
                "--embed-ahead",
                "--embedding-cache",
                str(cache_path),
                *embedder_args,
            ]
        )
        embedding_requests = len(embedding_server.requests)

        out_path = tmp_path / "run.jsonl"
        main(
            [
                "run",
                index_dir,
                "--questions",
                questions_path,
                "--out",
                str(out_path),
                "--cache-only",
                "--embedding-cache",
                str(cache_path),
                *endpoint_args(embedding_server, decider_server),
            ]
        )
        assert len(read_json_lines(out_path)) == len(QUESTIONS)
        assert len(embedding_server.requests) == embedding_requests
        assert len(decider_server.requests) > 0

        with pytest.raises(SystemExit) as exit_info:
            main(
                [
                    "run",
                    index_dir,
                    "--questions",
                    questions_path,
                    "--out",
                    str(tmp_path / "none.jsonl"),
                    "--cache-only",
                    *endpoint_args(embedding_server, decider_server),
                ]
            )
        assert exit_info.value.code == 2


@pytest.mark.integration
def test_run_cache_only_replays_without_new_requests_and_refuses_a_miss(tmp_path):
    # Bug caught: cache-only mode quietly calling a paid server, or succeeding on an empty cache.
    with FakeEmbeddingServer(dimension=DIMENSION) as embedding_server, FakeDeciderServer() as decider_server:
        index_dir = build_index(tmp_path, embedding_server)
        questions_path = write_questions(tmp_path)
        embedding_cache = tmp_path / "embeddings.sqlite3"
        decider_cache = tmp_path / "scores.sqlite3"
        cache_args = [
            "--embedding-cache",
            str(embedding_cache),
            "--decider-cache",
            str(decider_cache),
        ]
        first_out = tmp_path / "first.jsonl"
        main(
            [
                "run",
                index_dir,
                "--questions",
                questions_path,
                "--out",
                str(first_out),
                *endpoint_args(embedding_server, decider_server),
                *cache_args,
            ]
        )
        first_rows = read_json_lines(first_out)
        embedding_requests = len(embedding_server.requests)
        decider_requests = len(decider_server.requests)

        second_out = tmp_path / "second.jsonl"
        main(
            [
                "run",
                index_dir,
                "--questions",
                questions_path,
                "--out",
                str(second_out),
                "--cache-only",
                *endpoint_args(embedding_server, decider_server),
                *cache_args,
            ]
        )
        second_rows = read_json_lines(second_out)
        assert [row["ranked"] for row in second_rows] == [row["ranked"] for row in first_rows]
        assert len(embedding_server.requests) == embedding_requests
        assert len(decider_server.requests) == decider_requests

        # An empty cache in cache-only mode must fail with exit code 2, not fall back to the network.
        with pytest.raises(SystemExit) as exit_info:
            main(
                [
                    "run",
                    index_dir,
                    "--questions",
                    questions_path,
                    "--out",
                    str(tmp_path / "miss.jsonl"),
                    "--cache-only",
                    "--embedding-cache",
                    str(tmp_path / "missing.sqlite3"),
                    "--decider-cache",
                    str(decider_cache),
                    *endpoint_args(embedding_server, decider_server),
                ]
            )
        assert exit_info.value.code == 2
        assert len(embedding_server.requests) == embedding_requests


def _generate_args(chat_server: FakeChatServer, answer_cache, *extra: str) -> list[str]:
    """Generation options for the fake chat server, with an answer cache file."""
    return [
        "--generate",
        "--provider",
        "openai_compatible",
        "--provider-url",
        chat_server.base_url,
        "--model",
        "test-model",
        "--answer-cache",
        str(answer_cache),
        *extra,
    ]


@pytest.mark.integration
def test_run_generate_gives_the_same_answers_in_bulk_and_per_question_from_the_cache(tmp_path, monkeypatch):
    # Bug caught: answers generated from another list of passages in one of the two modes (a cache miss, so a
    # second paid call), citations recorded as positions instead of the pool's passage ids, or answers written
    # to the wrong question, or the run file not naming the server the answers came from.
    with (
        FakeEmbeddingServer(dimension=DIMENSION) as embedding_server,
        FakeDeciderServer() as decider_server,
        FakeChatServer() as chat_server,
    ):
        chat_server.answer_text = "The answer [1]."
        index_dir = build_index(tmp_path, embedding_server)
        questions_path = write_questions(tmp_path)
        common = [index_dir, "--questions", questions_path, *endpoint_args(embedding_server, decider_server)]
        generate = _generate_args(chat_server, tmp_path / "answers.sqlite3", "--passages", "3")
        main(["run", *common, "--out", str(tmp_path / "bulk.jsonl"), *generate])
        assert len(chat_server.requests) == 2

        main(["run", *common, "--out", str(tmp_path / "single.jsonl"), "--per-question", *generate])
        assert len(chat_server.requests) == 2
        chat_url = chat_server.base_url

    bulk, single = read_json_lines(tmp_path / "bulk.jsonl"), read_json_lines(tmp_path / "single.jsonl")
    assert [row["answer"] for row in single] == [row["answer"] for row in bulk] == ["The answer [1]."] * 2
    for row in bulk:
        assert (row["prompt_version"], row["passages"], row["abstained"]) == ("rag_v1", 3, False)
        assert row["endpoint"] == chat_url
        assert row["cited_passage_ids"] == [row["ranked"][0]["passage_id"]]
    assert QUESTIONS[0]["question"] in chat_server.requests[0]["messages"][1]["content"]


@pytest.mark.integration
def test_run_generate_from_a_ranking_file_needs_no_retrieval_and_shows_only_the_first_passages(tmp_path, monkeypatch):
    # Bug caught: --ranking still opening the embedder or the Decider, the whole pool shown instead of the first
    # --passages entries, the pool not copied (so eval cannot score it), or --passages 0 still sending passages.
    with FakeEmbeddingServer(dimension=DIMENSION) as embedding_server, FakeDeciderServer() as decider_server:
        index_dir = build_index(tmp_path, embedding_server)
        questions_path = write_questions(tmp_path)
        ranking = tmp_path / "ranking.jsonl"
        endpoints = endpoint_args(embedding_server, decider_server)
        main(["run", index_dir, "--questions", questions_path, "--out", str(ranking), *endpoints])

    # The fake embedding and Decider servers are closed now: any retrieval call would fail.
    with FakeChatServer() as chat_server:
        common = ["run", index_dir, "--questions", questions_path, "--ranking", str(ranking)]
        reader = ("--prompt-version", "reader_v1")
        two = _generate_args(chat_server, tmp_path / "answers.sqlite3", *reader, "--passages", "2")
        closed = _generate_args(chat_server, tmp_path / "answers.sqlite3", *reader, "--passages", "0")
        main([*common, "--out", str(tmp_path / "two.jsonl"), *two])
        main([*common, "--out", str(tmp_path / "closed.jsonl"), *closed])

    two_passages = chat_server.requests[0]["messages"][0]["content"]
    assert "[2] " in two_passages
    assert "[3] " not in two_passages
    closed_book = chat_server.requests[2]["messages"][0]["content"]
    assert closed_book.startswith(f"Question: {QUESTIONS[0]['question']}")
    rows = read_json_lines(tmp_path / "closed.jsonl")
    assert [row["ranked"] for row in rows] == [row["ranked"] for row in read_json_lines(ranking)]
    assert [row["passages"] for row in rows] == [0, 0]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--ranking", "run.jsonl"], "--ranking needs --generate"),
        (["--generate", "--provider", "openrouter"], "--generate needs --provider and --model"),
        (["--generate", "--provider", "openrouter", "--model", "m", "--passages", "0"], "cannot use rag_v1"),
        (
            ["--generate", "--provider", "openrouter", "--model", "m", "--prompt-version", "hipporag_qa_v1"],
            "shows whole documents",
        ),
        (["--generate", "--provider", "openrouter", "--model", "m", "--cache-only"], "needs --answer-cache"),
    ],
)
def test_run_refuses_generation_options_that_cannot_work(tmp_path, capsys, extra, message):
    # Bug caught: a closed-book run with rag_v1 that silently abstains on every question, a ranking file
    # ignored without --generate (so a full retrieval runs and is paid for), or hipporag_qa_v1 failing for a
    # missing corpus only after the retrieval is paid, or --cache-only that still pays every answer.
    with pytest.raises(SystemExit) as exit_info:
        main(["run", "index", "--questions", write_questions(tmp_path), "--out", str(tmp_path / "o"), *extra])
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


def _run_generate(tmp_path, chat_server: FakeChatServer) -> list[dict]:
    """Run retrieval and generation on the two test questions; return the lines of the run file."""
    with FakeEmbeddingServer(dimension=DIMENSION) as embedding_server, FakeDeciderServer() as decider_server:
        index_dir = build_index(tmp_path, embedding_server)
        out_path = tmp_path / "run.jsonl"
        main(
            [
                "run",
                index_dir,
                "--questions",
                write_questions(tmp_path),
                "--out",
                str(out_path),
                *endpoint_args(embedding_server, decider_server),
                *_generate_args(chat_server, tmp_path / "answers.sqlite3"),
            ]
        )
    return read_json_lines(out_path)


@pytest.mark.integration
def test_run_generate_goes_on_when_one_question_fails(tmp_path, monkeypatch):
    # Bug caught: a refusal that concerns one question (here a 403, as a content filter sends) stopping the
    # whole run, or the failed question left without the empty answer and error that eval counts.
    with FakeChatServer() as chat_server:
        chat_server.answer_text = "Paris."
        chat_server.fail_next, chat_server.fail_status = 1, 403
        rows = _run_generate(tmp_path, chat_server)

    assert [row["answer"] for row in rows] == ["", "Paris."]
    assert "403" in rows[0]["generation_error"]
    assert "generation_error" not in rows[1]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("fail_status", "answer_text", "failures_in_a_row"),
    [(401, "Paris.", run_file.MAX_FAILURES_IN_A_ROW), (None, "", 2)],
)
def test_run_generate_stops_on_a_run_failure_and_keeps_the_run_file(
    tmp_path, monkeypatch, fail_status, answer_text, failures_in_a_row
):
    # Bug caught: a wrong key (401) treated as a failure of one question, so every paid call fails in turn; or
    # empty replies on every question (thinking used the whole budget) never stopping the run. The 401 case keeps
    # the real limit, above the 2 questions, so only the status can stop it. The run file must survive either way.
    monkeypatch.setattr(run_file, "MAX_FAILURES_IN_A_ROW", failures_in_a_row)
    with FakeChatServer() as chat_server:
        chat_server.answer_text = answer_text
        if fail_status is not None:
            chat_server.fail_next, chat_server.fail_status = 10, fail_status
        with pytest.raises(SystemExit) as exit_info:
            _run_generate(tmp_path, chat_server)

    assert exit_info.value.code == 2
    rows = read_json_lines(tmp_path / "run.jsonl")
    assert [row["query_id"] for row in rows] == ["q1", "q2"]
    assert all(row["ranked"] for row in rows)
