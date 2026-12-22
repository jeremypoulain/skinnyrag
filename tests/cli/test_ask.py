"""The ask command: answer and sources, --json, --show-context with no call, --min-score, cache-only replay."""

import json

import pytest

from cli_support import DIMENSION, QUESTIONS, build_index, endpoint_args
from fakes import FakeChatServer, FakeDeciderServer, FakeEmbeddingServer
from skinnyrag import defaults
from skinnyrag.cli import main


@pytest.mark.integration
def test_ask_prints_the_answer(tmp_path, capsys, monkeypatch):
    # Bug caught: the answer printed as prose, the provider/model dropped, or the key of --provider-key-env not
    # sent as a bearer token.
    monkeypatch.setenv("TEST_CHAT_KEY", "test-key")
    with (
        FakeEmbeddingServer(dimension=DIMENSION) as embedding_server,
        FakeDeciderServer() as decider_server,
        FakeChatServer() as chat_server,
    ):
        index_dir = build_index(tmp_path, embedding_server)
        main(
            [
                "ask",
                index_dir,
                QUESTIONS[0]["question"],
                *endpoint_args(embedding_server, decider_server),
                "--provider",
                "openai_compatible",
                "--provider-url",
                chat_server.base_url,
                "--provider-key-env",
                "TEST_CHAT_KEY",
                "--model",
                "test-model",
                "--json",
            ]
        )
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert lines[0]["answer"] == "The answer."
    assert lines[0]["provider"] == "openai_compatible"
    assert lines[0]["model"] == "test-model"
    assert chat_server.requests[0]["model"] == "test-model"
    assert chat_server.authorization_headers == ["Bearer test-key"]


def test_ask_refuses_an_unknown_provider(capsys):
    # Bug caught: a provider typo failing only on the first paid call.
    with pytest.raises(SystemExit) as exit_info:
        main(["ask", "index", "question", "--provider", "bogus", "--model", "test-model"])
    assert exit_info.value.code == 2
    assert "unknown chat provider" in capsys.readouterr().err


@pytest.mark.integration
def test_ask_trace_prints_the_generate_timing(tmp_path, capsys, monkeypatch):
    # Bug caught: --trace accepted but the generate stage dropped from the timings.
    with (
        FakeEmbeddingServer(dimension=DIMENSION) as embedding_server,
        FakeDeciderServer() as decider_server,
        FakeChatServer() as chat_server,
    ):
        index_dir = build_index(tmp_path, embedding_server)
        main(
            [
                "ask",
                index_dir,
                QUESTIONS[0]["question"],
                *endpoint_args(embedding_server, decider_server),
                "--provider",
                "openai_compatible",
                "--provider-url",
                chat_server.base_url,
                "--model",
                "test-model",
                "--trace",
                "--json",
            ]
        )
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    timings = next(line for line in lines if "timings" in line)["timings"]
    assert timings["generate"] is not None


@pytest.mark.integration
def test_ask_cache_only_replays_and_refuses_a_miss(tmp_path, capsys, monkeypatch):
    # Bug caught: cache-only quietly calling the chat provider on a miss, instead of failing before any request.
    answer_cache = tmp_path / "answers.sqlite3"
    with (
        FakeEmbeddingServer(dimension=DIMENSION) as embedding_server,
        FakeDeciderServer() as decider_server,
        FakeChatServer() as chat_server,
    ):
        index_dir = build_index(tmp_path, embedding_server)
        base = [
            "ask",
            index_dir,
            QUESTIONS[0]["question"],
            *endpoint_args(embedding_server, decider_server),
            "--provider",
            "openai_compatible",
            "--provider-url",
            chat_server.base_url,
            "--model",
            "test-model",
            "--answer-cache",
            str(answer_cache),
        ]
        main(base)
        chat_requests = len(chat_server.requests)

        # Replay the same question from the cache: no new chat request.
        main([*base, "--cache-only"])
        assert len(chat_server.requests) == chat_requests

        # A different question is a miss in cache-only mode: exit 2, no chat request.
        with pytest.raises(SystemExit) as exit_info:
            main(
                [
                    "ask",
                    index_dir,
                    QUESTIONS[1]["question"],
                    *endpoint_args(embedding_server, decider_server),
                    "--provider",
                    "openai_compatible",
                    "--provider-url",
                    chat_server.base_url,
                    "--model",
                    "test-model",
                    "--answer-cache",
                    str(answer_cache),
                    "--cache-only",
                ]
            )
        assert exit_info.value.code == 2
        assert len(chat_server.requests) == chat_requests


def _ask(index_dir: str, embedding_server, decider_server, *extra: str) -> list[str]:
    """Build the ask arguments for the first toy question, with the given extra options."""
    return ["ask", index_dir, QUESTIONS[0]["question"], *endpoint_args(embedding_server, decider_server), *extra]


def _chat_args(chat_server: FakeChatServer) -> list[str]:
    """Provider, URL and model options bound to one fake chat server."""
    return ["--provider", "openai_compatible", "--provider-url", chat_server.base_url, "--model", "test-model"]


@pytest.mark.integration
def test_ask_prints_the_answer_then_its_cited_sources(tmp_path, capsys, monkeypatch):
    # Bug caught: sources printed under a number the model did not see, or the cited span missing, so a reader
    # cannot check a claim.
    with (
        FakeEmbeddingServer(dimension=DIMENSION) as embedding_server,
        FakeDeciderServer() as decider_server,
        FakeChatServer() as chat_server,
    ):
        chat_server.answer_text = "Cats [1]."
        index_dir = build_index(tmp_path, embedding_server)
        main(_ask(index_dir, embedding_server, decider_server, *_chat_args(chat_server)))
        sent = chat_server.requests[0]["messages"][1]["content"]

    output = capsys.readouterr().out.splitlines()
    assert output[0] == "Cats [1]."
    assert output[2] == "Sources:"
    source_id_and_span = output[3].split("  ")[0]
    assert source_id_and_span.startswith("[1] ")
    extract = output[3].split("  ", 1)[1]
    first_block = sent.split('<passage number="1">\n')[1].split("\n</passage>")[0]
    assert first_block.startswith(extract[:40])


@pytest.mark.integration
def test_show_context_needs_no_provider_and_makes_no_call(tmp_path, capsys, monkeypatch):
    # Bug caught: --show-context reading the generation key or calling the provider, so checking the evidence
    # costs money or fails without a key.
    monkeypatch.delenv(defaults.OPENROUTER_KEY_VARIABLE, raising=False)
    with FakeEmbeddingServer(dimension=DIMENSION) as embedding_server, FakeDeciderServer() as decider_server:
        index_dir = build_index(tmp_path, embedding_server)
        main(_ask(index_dir, embedding_server, decider_server, "--show-context", "--json"))

    context = json.loads(capsys.readouterr().out)
    assert [message["role"] for message in context["messages"]] == ["system", "user"]
    assert [block["number"] for block in context["blocks"]] == list(range(1, len(context["blocks"]) + 1))
    assert context["estimated_tokens"] > 0


def test_ask_without_provider_and_without_show_context_is_refused(capsys):
    # Bug caught: a missing provider failing deep inside the client, or after a paid retrieval.
    with pytest.raises(SystemExit) as exit_info:
        main(["ask", "index", "question", "--model", "test-model"])
    assert exit_info.value.code == 2
    assert "--provider and --model" in capsys.readouterr().err


@pytest.mark.integration
@pytest.mark.parametrize(("min_score", "calls"), [("1000", 0), ("-1000", 1)])
def test_min_score_abstains_without_a_call_below_the_threshold(tmp_path, capsys, monkeypatch, min_score, calls):
    # Bug caught: a call paid while the best passage scores below min_score, or an abstention above it.
    with (
        FakeEmbeddingServer(dimension=DIMENSION) as embedding_server,
        FakeDeciderServer() as decider_server,
        FakeChatServer() as chat_server,
    ):
        index_dir = build_index(tmp_path, embedding_server)
        main(
            _ask(
                index_dir,
                embedding_server,
                decider_server,
                *_chat_args(chat_server),
                "--min-score",
                min_score,
                "--json",
            )
        )
        assert len(chat_server.requests) == calls

    answer = json.loads(capsys.readouterr().out)
    assert answer["abstained"] is (calls == 0)
    assert answer["top_score"] is not None
