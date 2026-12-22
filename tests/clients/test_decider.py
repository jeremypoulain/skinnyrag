"""Decider client: benchmark cache key, health gate, lazy check, cache-only mode, OpenRouter and Nemotron routes."""

import math
import re
from concurrent.futures import ThreadPoolExecutor

import pytest

from fakes import FakeDeciderServer
from skinnyrag import defaults
from skinnyrag.clients.cache import CacheSettings
from skinnyrag.clients.decider import (
    DeciderClient,
    DeciderRoute,
    DeciderSettings,
    _parse_probability_scores,
    decider_cache_key,
    decider_cache_metadata,
    nemotron_decision_request,
    openrouter_decision_request,
)
from skinnyrag.clients.transport import RetryPolicy
from skinnyrag.errors import CacheMissError, ConfigurationError


def _settings_for(server: FakeDeciderServer, **overrides: object) -> DeciderSettings:
    """Build settings bound to one fake Decider server, with no retry waiting in tests."""
    values: dict[str, object] = {
        "base_url": server.base_url,
        "retry": RetryPolicy(max_attempts=2, base_delay_sec=0.0, max_delay_sec=0.0),
    }
    values.update(overrides)
    return DeciderSettings(**values)  # type: ignore[arg-type]


def test_cache_key_matches_the_benchmark_computation():
    # Bug caught: a reordered metadata field, sort_keys, or compact separators in json.dumps
    # orphaning the frozen Decider scores.
    key = decider_cache_key(
        decider_cache_metadata(True),
        "Which film directed the sequel?",
        ["A passage about the sequel.", "Another passage."],
    )
    assert key.hex() == "f9c30e6d68c9c7909b918df976a0e3174a6b1c817f5264a787d7ebdaad5d0741"
    key_not_fast = decider_cache_key(
        decider_cache_metadata(False),
        "Which film directed the sequel?",
        ["A passage about the sequel.", "Another passage."],
    )
    assert key_not_fast.hex() == "e3833adcf9a98c39fda577a66ce607c4563e90c1fdda31e77e7ca514e19c1f62"


@pytest.mark.parametrize(
    ("overrides", "pattern"),
    [
        ({"timeout_sec": 0.0}, "timeout_sec"),
        ({"parallel_requests": 0}, "parallel_requests"),
        ({"requests_per_minute": 0}, "requests_per_minute"),
        ({"base_url": " "}, "base_url"),
    ],
)
def test_decider_settings_validate_their_fields(overrides, pattern):
    # Bug caught: an invalid setting surfacing only when a client is built or a request is sent.
    with pytest.raises(ValueError, match=pattern):
        DeciderSettings(**overrides)


@pytest.mark.integration
def test_score_checks_health_once_then_posts_all_passages_in_order():
    # Bug caught: a /health call per score, or passages sent one at a time.
    with FakeDeciderServer() as server:
        client = DeciderClient(_settings_for(server))
        try:
            scores = client.score("cats and dogs", ["cats sleep", "quantum physics", "dogs bark"])
            again = client.score("cats and dogs", ["cats sleep", "quantum physics", "dogs bark"])
        finally:
            client.close()
        assert scores == again == [1.0, 0.0, 1.0]
        assert server.health_requests == 1
        assert len(server.requests) == 2
        assert server.requests[0] == {
            "query": "cats and dogs",
            "passages": ["cats sleep", "quantum physics", "dogs bark"],
        }


@pytest.mark.integration
def test_health_fast_mismatch_refuses_with_the_restart_hint():
    # Bug caught: scoring against a server in the wrong mode, which silently changes every score.
    with FakeDeciderServer(fast=False) as server:
        client = DeciderClient(_settings_for(server, fast=True))
        try:
            with pytest.raises(ConfigurationError, match=r"fast=False.*restart it in fast mode"):
                client.score("question", ["one passage"])
        finally:
            client.close()
        assert server.requests == []


@pytest.mark.integration
@pytest.mark.parametrize(("reported", "warned"), [(True, True), (False, False), (None, False)])
def test_health_warns_only_for_a_server_that_reports_fp8(caplog, reported, warned):
    # Bug caught: an FP8 server scoring silently, though FP8 changes the R@5 of some questions; or a warning
    # (or a refusal) for a server that does not report the field, as an older or hosted server does not.
    with FakeDeciderServer() as server:
        if reported is not None:
            server.health_overrides["fp8"] = reported
        client = DeciderClient(_settings_for(server))
        try:
            with caplog.at_level("WARNING", logger="skinnyrag.clients.decider"):
                client.check_health()
        finally:
            client.close()
    assert ("--fp8" in caplog.text) is warned
    if warned:
        assert "about 1% of questions" in caplog.text


@pytest.mark.integration
def test_health_revision_mismatch_refuses():
    # Bug caught: accepting a different checkpoint than the one the cache keys name.
    with FakeDeciderServer() as server:
        server.health_overrides["revision"] = "some-other-revision"
        client = DeciderClient(_settings_for(server))
        try:
            with pytest.raises(ConfigurationError, match="revision"):
                client.check_health()
        finally:
            client.close()


@pytest.mark.parametrize(
    ("passages", "pattern"),
    [
        (["passage"] * 16, "at most 15"),
        ([], "at least one"),
    ],
)
def test_score_refuses_too_many_or_no_passages(passages, pattern):
    # Bug caught: sending 16 passages into a 15-passage context, or an empty call to the server.
    client = DeciderClient(DeciderSettings(base_url="http://127.0.0.1:1"))
    try:
        with pytest.raises(ValueError, match=pattern):
            client.score("question", passages)
    finally:
        client.close()


@pytest.mark.integration
def test_scores_are_cached_and_a_cache_only_client_needs_no_server(tmp_path):
    # Bug caught: re-scoring on the second call, or cache-only mode contacting /health first.
    cache_path = tmp_path / "scores.sqlite3"
    with FakeDeciderServer() as server:
        writer = DeciderClient(_settings_for(server, cache=CacheSettings(cache_path)))
        try:
            first = writer.score("cats", ["cats sleep", "dogs bark"])
            second = writer.score("cats", ["cats sleep", "dogs bark"])
            assert first == second == [1.0, 0.0]
            assert len(server.requests) == 1
        finally:
            writer.close()
    # The server is gone; the read-only client answers from the cache without any connection.
    offline = DeciderClient(
        DeciderSettings(
            base_url="http://127.0.0.1:1",
            cache=CacheSettings(cache_path, mode="read_only"),
        )
    )
    try:
        assert offline.score("cats", ["cats sleep", "dogs bark"]) == [1.0, 0.0]
        with pytest.raises(CacheMissError, match="cache-only"):
            offline.score("dogs", ["cats sleep", "dogs bark"])
    finally:
        offline.close()


@pytest.mark.integration
def test_wrong_number_of_scores_from_the_server_is_refused():
    # Bug caught: aligning a short score list with passages by position and ranking garbage.
    with FakeDeciderServer() as server:
        server.score_count_delta = -1
        client = DeciderClient(_settings_for(server))
        try:
            with pytest.raises(ValueError, match="wrong number of scores"):
                client.score("question", ["one", "two"])
        finally:
            client.close()


@pytest.mark.integration
def test_a_closed_client_refuses_even_a_cached_call(tmp_path):
    # Bug caught: the cache reopening its file after close(), so a closed client keeps answering.
    with FakeDeciderServer() as server:
        client = DeciderClient(_settings_for(server, cache=CacheSettings(tmp_path / "scores.sqlite3")))
        client.score("cats", ["cats sleep"])
        client.close()
        with pytest.raises(ValueError, match="closed"):
            client.score("cats", ["cats sleep"])


def test_openrouter_request_is_the_benchmark_context_request():
    # Bug caught: a state or instruction text that differs from the benchmark server, which changes every score,
    # or questions numbered from 0.
    request = openrouter_decision_request("some/decider", "Who wrote it?", ["First text.", "Second text."])
    assert request == {
        "model": "some/decider",
        "state": "Question: Who wrote it?\n\nPassages:\n[1] First text.\n\n[2] Second text.",
        "questions": {
            "p1": {"type": "noul", "instructions": "Is passage [1] relevant to the question?"},
            "p2": {"type": "noul", "instructions": "Is passage [2] relevant to the question?"},
        },
    }


def test_openrouter_and_nemotron_scores_never_share_a_cache_key_with_the_benchmark_scores():
    # Bug caught: OpenRouter scores (a dated snapshot) or Nemotron scores served as if they came from the pinned
    # benchmark checkpoint, or the scores of two models (NVFP4 and BF16 Nemotron) mixed under one key.
    question, passages = "Which film directed the sequel?", ["A passage about the sequel."]
    keys = {
        decider_cache_key(decider_cache_metadata(True, route, model), question, passages)
        for route, model in [
            (DeciderRoute.SERVER, None),
            (DeciderRoute.OPENROUTER, None),
            (DeciderRoute.OPENROUTER, "other/decider"),
            (DeciderRoute.NEMOTRON, None),
            (DeciderRoute.NEMOTRON, "nvidia/nemotron-3.5-decision-8b"),
        ]
    }
    assert len(keys) == 5
    assert decider_cache_metadata(True, DeciderRoute.NEMOTRON)["layout"] == defaults.NEMOTRON_DECISION_LAYOUT


@pytest.mark.integration
def test_openrouter_route_posts_decisions_without_health_and_returns_the_benchmark_margins():
    # Bug caught: a /health call OpenRouter does not serve, answers read by position instead of by key
    # (the fake writes them in reverse), or probabilities returned without the logit that gives the margin.
    passages = ["cats sleep", "quantum physics", "dogs bark cats"]
    with FakeDeciderServer() as server:
        client = DeciderClient(_settings_for(server, route=DeciderRoute.OPENROUTER, api_key_variable=""))
        try:
            scores = client.score("cats and dogs", passages)
        finally:
            client.close()
        assert scores == pytest.approx([1.0, 0.0, 2.0])
        assert server.health_requests == 0
        assert server.requests == [
            openrouter_decision_request(defaults.DECIDER_OPENROUTER_MODEL, "cats and dogs", passages)
        ]


@pytest.mark.integration
def test_nemotron_route_checks_the_served_model_once_then_posts_systemone_with_the_fast_layout():
    # Bug caught: the request sent without the throughput layout (9x slower calls, other scores), sent to
    # /decisions or /score, answers read by position (the fake writes them in reverse), or /models asked
    # before every call.
    passages = ["cats sleep", "quantum physics", "dogs bark cats"]
    with FakeDeciderServer() as server:
        client = DeciderClient(_settings_for(server, base_url=f"{server.base_url}/v1", route=DeciderRoute.NEMOTRON))
        try:
            scores = client.score("cats and dogs", passages)
            client.score("cats only", passages[:1])
        finally:
            client.close()
        assert scores == pytest.approx([1.0, 0.0, 2.0])
        assert server.health_requests == 1
        assert server.requests[0] == nemotron_decision_request(
            defaults.NEMOTRON_DECISION_MODEL, "cats and dogs", passages
        )
        assert server.requests[0]["read_kwargs"] == {"decision_attention_layout": "state_sees_no_questions"}


@pytest.mark.integration
def test_nemotron_route_refuses_a_server_that_does_not_serve_the_model():
    # Bug caught: every call failing with a vague 404 from vLLM because the served model name differs, or the
    # BF16 model scored while the run is labelled NVFP4.
    with FakeDeciderServer() as server:
        server.served_models = ["nvidia/nemotron-3.5-decision-8b"]
        client = DeciderClient(_settings_for(server, base_url=f"{server.base_url}/v1", route=DeciderRoute.NEMOTRON))
        try:
            with pytest.raises(ConfigurationError, match="--decider-model"):
                client.score("cats", ["cats sleep"])
        finally:
            client.close()
        assert server.requests == []


def test_nemotron_route_without_a_url_says_to_give_its_url():
    # Bug caught: a default URL guessed for a server the user never started, or a message about the benchmark server.
    with pytest.raises(ValueError, match=re.escape("--decider http://127.0.0.1:8300/v1")):
        DeciderClient(DeciderSettings(route=DeciderRoute.NEMOTRON))


@pytest.mark.parametrize(
    ("answer", "pattern"),
    [
        ({"type": "refusal", "refusal": "no"}, "no yes-or-no answer for passage 2"),
        (None, "no yes-or-no answer for passage 2"),
        ({"type": "noul", "noul": "high"}, "not a number"),
        ({"type": "noul", "noul": 1.5}, "outside"),
    ],
)
def test_openrouter_answer_that_is_not_a_probability_is_refused(answer, pattern):
    # Bug caught: a refused or missing answer scored as 0, which silently drops a passage from the ranking.
    answers: dict[str, object] = {"p1": {"type": "noul", "noul": 0.5}}
    if answer is not None:
        answers["p2"] = answer
    with pytest.raises(ValueError, match=pattern):
        _parse_probability_scores({"answers": answers}, 2, "OpenRouter Decider", "hint")


def test_openrouter_certain_answers_keep_finite_scores_in_order():
    # Bug caught: log(0) or a division by zero for a probability rounded to 0 or 1 in transit.
    answers = {f"p{number}": {"type": "noul", "noul": value} for number, value in enumerate([1.0, 0.999, 0.0], 1)}
    scores = _parse_probability_scores({"answers": answers}, 3, "OpenRouter Decider", "hint")
    assert all(math.isfinite(score) for score in scores)
    assert scores[0] > scores[1] > 0 > scores[2]


@pytest.mark.integration
def test_openrouter_route_has_no_health_check():
    # Bug caught: an explicit health check that passes silently, as if the benchmark checkpoint were confirmed.
    with FakeDeciderServer() as server:
        client = DeciderClient(_settings_for(server, route=DeciderRoute.OPENROUTER, api_key_variable=""))
        try:
            with pytest.raises(ConfigurationError, match="no /health check"):
                client.check_health()
        finally:
            client.close()
        assert server.health_requests == 0


def test_openrouter_route_without_its_key_says_which_variable_to_set(monkeypatch):
    # Bug caught: an anonymous call that OpenRouter answers with 401 after the run has started.
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ConfigurationError, match="OPENROUTER_API_KEY"):
        DeciderClient(DeciderSettings(route=DeciderRoute.OPENROUTER))


@pytest.mark.integration
@pytest.mark.parametrize(("key_value", "expected_header"), [("hosted-token", "Bearer hosted-token"), (None, None)])
def test_server_route_sends_the_hosted_key_only_when_it_is_set(monkeypatch, key_value, expected_header):
    # Bug caught: SKINNYRAG_DECIDER_API_KEY never read, so a hosted Decider answers 401; or the variable
    # required, so the self-hosted server refuses to start without a key it does not need.
    if key_value is None:
        monkeypatch.delenv(defaults.DECIDER_KEY_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(defaults.DECIDER_KEY_VARIABLE, key_value)
    with FakeDeciderServer() as server:
        client = DeciderClient(_settings_for(server))
        client.score("Who directed it?", ["First passage.", "Second passage."])
        client.close()
    assert server.authorization_headers == [expected_header]


@pytest.mark.integration
@pytest.mark.parametrize(("key_value", "expected_header"), [("nim-token", "Bearer nim-token"), (None, None)])
def test_nemotron_route_sends_the_nim_key_only_when_it_is_set(monkeypatch, key_value, expected_header):
    # Bug caught: the NIM API answering 401 because NVIDIA_NIM_API_KEY is never read, or a local vLLM server
    # refused because the variable is required although that server needs no key.
    if key_value is None:
        monkeypatch.delenv(defaults.NIM_KEY_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(defaults.NIM_KEY_VARIABLE, key_value)
    with FakeDeciderServer() as server:
        client = DeciderClient(_settings_for(server, base_url=f"{server.base_url}/v1", route=DeciderRoute.NEMOTRON))
        client.score("Who directed it?", ["First passage.", "Second passage."])
        client.close()
    assert server.authorization_headers == [expected_header]


@pytest.mark.integration
@pytest.mark.parametrize("route", [DeciderRoute.SERVER, DeciderRoute.OPENROUTER, DeciderRoute.NEMOTRON])
def test_parallel_calls_use_parallel_connections_and_check_health_once(route):
    # Bug caught: a pool of one connection whatever parallel_requests says, so parallel calls wait in line;
    # or every thread that starts together sending its own /health request.
    with FakeDeciderServer() as server:
        server.delay_sec = 0.2
        client = DeciderClient(_settings_for(server, route=route, api_key_variable="", parallel_requests=4))
        try:
            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = [executor.submit(client.score, f"question {number}", ["a passage"]) for number in range(4)]
                for future in futures:
                    future.result()
        finally:
            client.close()
        assert server.max_in_flight == 4
        assert server.health_requests == (0 if route is DeciderRoute.OPENROUTER else 1)
