"""Shared options: options without their route are refused before any request; the Nemotron route flags."""

import pytest

from cli_support import DIMENSION, build_index, endpoint_args
from fakes import FakeDeciderServer, FakeEmbeddingServer, chunking_settings
from skinnyrag import defaults
from skinnyrag.cli import _build_parser, main


def test_search_refuses_an_embedder_url_next_to_an_embedder_that_is_already_a_url(capsys):
    # Bug caught: --embedder-url silently dropped when --embedder is already a URL.
    with pytest.raises(SystemExit) as exit_info:
        main(
            [
                "search",
                "missing-index",
                "cats",
                "--embedder",
                "http://127.0.0.1:1/v1",
                "--embedder-url",
                "http://127.0.0.1:2/v1",
                "--decider",
                "http://127.0.0.1:3",
            ]
        )
    assert exit_info.value.code == 2
    assert "--embedder-url applies to a route name" in capsys.readouterr().err


@pytest.mark.integration
@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("--requery-embedder-requests-per-minute", "30", "--requery-embedder-requests-per-minute needs"),
        ("--requery-embedding-cache", "requery.sqlite3", "--requery-embedding-cache needs"),
    ],
)
def test_search_refuses_a_requery_option_without_a_requery_route(tmp_path, capsys, option, value, message):
    # Bug caught: a requery option silently ignored. A rate limit lost sends the requery texts at full speed and
    # the free tier answers HTTP 429; a separate requery cache lost puts every requery vector in the question cache.
    with FakeEmbeddingServer(dimension=DIMENSION) as embedding_server, FakeDeciderServer() as decider_server:
        index_dir = build_index(tmp_path, embedding_server)
        requests_before = len(embedding_server.requests)
        arguments = [
            "search",
            index_dir,
            "cats",
            *endpoint_args(embedding_server, decider_server),
            option,
            str(tmp_path / value) if value.endswith(".sqlite3") else value,
        ]
        with pytest.raises(SystemExit) as exit_info:
            main(arguments)

    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err
    assert len(embedding_server.requests) == requests_before


@pytest.mark.integration
def test_search_through_a_nemotron_url_posts_systemone_with_the_served_model(tmp_path):
    # Bug caught: a /v1 URL sent to the serve-decider route, or --decider-model dropped on the way to the
    # client, so the chain calls the wrong endpoint or a model the server does not serve.
    with FakeEmbeddingServer(dimension=DIMENSION) as embedding_server, FakeDeciderServer() as decider_server:
        decider_server.served_models = ["local/nemotron-decision"]
        index_dir = build_index(tmp_path, embedding_server)
        arguments = [
            "search",
            index_dir,
            "cats",
            *endpoint_args(embedding_server, decider_server)[:-1],
            f"{decider_server.base_url}/v1/",
            "--decider-model",
            "local/nemotron-decision",
        ]
        main(arguments)

    assert decider_server.health_requests == 1
    assert [request["model"] for request in decider_server.requests] == ["local/nemotron-decision"]
    assert "read_kwargs" in decider_server.requests[0]


@pytest.mark.integration
def test_search_refuses_a_decider_model_for_a_decider_server_url(tmp_path, capsys):
    # Bug caught: --decider-model silently ignored for a Decider server, so the user believes another model
    # scored the passages.
    with FakeEmbeddingServer(dimension=DIMENSION) as embedding_server, FakeDeciderServer() as decider_server:
        index_dir = build_index(tmp_path, embedding_server)
        arguments = [
            "search",
            index_dir,
            "cats",
            *endpoint_args(embedding_server, decider_server),
            "--decider-model",
            "other/model",
        ]
        with pytest.raises(SystemExit) as exit_info:
            main(arguments)

    assert exit_info.value.code == 2
    assert "--decider-model" in capsys.readouterr().err
    assert decider_server.requests == []


@pytest.mark.parametrize(
    "command",
    [
        ["search", "my_index", "cats"],
        ["run", "my_index", "--questions", "questions.jsonl"],
        ["ask", "my_index", "cats"],
    ],
)
def test_cache_names_the_embedding_cache_as_in_skinnyrag_index(command):
    # Bug caught: --cache read as an abbreviation of --cache-only, so the file name becomes a stray argument.
    arguments = _build_parser().parse_args([*command, "--cache", "vectors.sqlite3"])
    assert arguments.embedding_cache == "vectors.sqlite3"
    assert arguments.cache_only is False


def test_an_abbreviated_option_is_refused(capsys):
    # Bug caught: argparse expanding a prefix to another option, which hides a typo behind a wrong meaning.
    with pytest.raises(SystemExit) as exit_info:
        _build_parser().parse_args(["search", "my_index", "cats", "--decider-c", "scores.sqlite3"])
    assert exit_info.value.code == 2
    assert "unrecognized arguments: --decider-c" in capsys.readouterr().err


def test_a_missing_index_is_reported_before_a_missing_api_key(tmp_path, capsys, monkeypatch):
    # Bug caught: the key error first, so the user sets a key and only then learns there is no index.
    monkeypatch.delenv(defaults.OPENROUTER_KEY_VARIABLE, raising=False)
    missing_index = tmp_path / "no_index"
    with pytest.raises(SystemExit) as exit_info:
        main(["search", str(missing_index), "cats", "--embedder", "openrouter", "--decider", "openrouter"])
    assert exit_info.value.code == 2
    error = capsys.readouterr().err
    assert f"index directory {missing_index} does not exist" in error
    assert defaults.OPENROUTER_KEY_VARIABLE not in error


def _openai_compatible_args(server: FakeEmbeddingServer) -> list[str]:
    """Embedder options for the OpenAI-compatible route on one fake server, with a key and an instruction."""
    return [
        "--embedder",
        "openai_compatible",
        "--embedder-url",
        f"{server.base_url}/v1",
        "--embedder-model",
        "test-model",
        "--embedder-dimension",
        str(DIMENSION),
        "--embedder-key-env",
        "SKINNYRAG_TEST_EMBEDDER_KEY",
        "--embedder-query-instruction",
        "Instruct: find passages\nQuery:",
        "--embedder-passage-instruction",
        "title: none | text: ",
    ]


@pytest.mark.integration
def test_search_sends_the_instruction_and_key_to_an_openai_compatible_server(tmp_path, monkeypatch):
    # Bug caught: --embedder-query-instruction or --embedder-key-env parsed but never given to the client, so the
    # questions go out without the instruction the model expects, or without the key (HTTP 401 at DeepInfra).
    monkeypatch.setenv("SKINNYRAG_TEST_EMBEDDER_KEY", "test-key")
    with FakeEmbeddingServer(dimension=DIMENSION) as embedding_server, FakeDeciderServer() as decider_server:
        index_dir = build_index(tmp_path, embedding_server)
        requests_before = len(embedding_server.requests)
        main(
            [
                "search",
                index_dir,
                "cats",
                *_openai_compatible_args(embedding_server),
                "--decider",
                decider_server.base_url,
            ]
        )

    question_request = embedding_server.requests[requests_before]
    assert question_request["path"] == "/v1/embeddings"
    assert question_request["payload"]["input"] == ["Instruct: find passages\nQuery:cats"]
    assert question_request["authorization"] == "Bearer test-key"


@pytest.mark.integration
def test_index_sends_the_key_and_the_passage_instruction_to_an_openai_compatible_server(tmp_path, monkeypatch):
    # Bug caught: skinnyrag index dropping --embedder-key-env or --embedder-passage-instruction (a different code
    # path from search), or putting the query instruction in front of the passages.
    chunking_settings()  # skips the test when the pinned tokenizer is absent
    monkeypatch.setenv("SKINNYRAG_TEST_EMBEDDER_KEY", "test-key")
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "a.md").write_text("# Cats\n\nCats sleep a lot.\n")
    with FakeEmbeddingServer(dimension=DIMENSION) as embedding_server:
        main(["index", str(docs_dir), "--out", str(tmp_path / "index"), *_openai_compatible_args(embedding_server)])

    assert embedding_server.requests
    for request in embedding_server.requests:
        assert request["authorization"] == "Bearer test-key"
        assert all(text.startswith("title: none | text: ") for text in request["payload"]["input"])
