"""Chat client: payload, retries, cache, truncation, empty answer, key secrecy."""

from dataclasses import replace

import pytest

from fakes import FakeChatServer
from skinnyrag import defaults
from skinnyrag.clients.cache import CacheSettings
from skinnyrag.clients.generation import (
    CHAT_PROVIDERS,
    ChatClient,
    GeneratorSettings,
    answer_cache_key,
)
from skinnyrag.clients.transport import HttpSettings, JsonHttpClient, RetryPolicy
from skinnyrag.errors import CacheMissError, ConfigurationError, ServiceError
from skinnyrag.types import Passage

PASSAGE_ONE = "First passage about cats."
PASSAGE_TWO = "Second passage about dogs."
MESSAGE = (
    "Passages:\n[1] First passage about cats.\n\n[2] Second passage about dogs.\n\n"
    "Question: Who wrote it?\n\nAnswer with a short answer (a few words), no explanation."
)
MESSAGES = [{"role": "user", "content": MESSAGE}]


def _passage(passage_id: str, text: str) -> Passage:
    """Build one toy passage with a fixed span."""
    return Passage(passage_id=passage_id, text=text, source_id="doc.md", source_version="1", start=0, end=len(text))


def _settings(server: FakeChatServer, **overrides: object) -> GeneratorSettings:
    """Build settings for one fake chat server, with no retry waiting in tests.

    The default is an ``openai_compatible`` server at the fake's URL. A named provider has a fixed endpoint, so
    its settings carry no URL: :func:`_client` injects an HTTP client bound to the fake instead.
    """
    values: dict[str, object] = {
        "provider": "openai_compatible",
        "model": "test-model",
        "base_url": server.base_url,
        "prompt_version": defaults.READER_PROMPT_VERSION,
        "retry": RetryPolicy(max_attempts=2, base_delay_sec=0.0, max_delay_sec=0.0),
    }
    values.update(overrides)
    if values["provider"] != "openai_compatible":
        values.pop("base_url", None)
    return GeneratorSettings(**values)


def _point_provider_at(monkeypatch, provider: str, url: str) -> None:
    """Point the fixed endpoint of a named provider at a fake server, for tests that build their own HTTP client."""
    monkeypatch.setitem(CHAT_PROVIDERS, provider, replace(CHAT_PROVIDERS[provider], base_url=url))


def _client(server: FakeChatServer, **overrides: object) -> ChatClient:
    """Build a client bound to one fake chat server, with an injected HTTP client so no key is read."""
    settings = _settings(server, **overrides)
    http = JsonHttpClient(
        HttpSettings(
            base_url=server.base_url, route=f"generation/{settings.provider}", timeout_sec=5.0, retry=settings.retry
        ),
        api_key="test-key",
    )
    return ChatClient(settings, http=http)


def test_answer_cache_key_is_built_only_from_what_is_sent():
    # Bug caught: a key field (base URL, message, temperature) missing, or a run/query/timeout field added,
    # so equal requests are paid twice or unequal requests share one answer.
    settings = GeneratorSettings(provider="openrouter", model="openai/gpt-4o-mini", prompt_version="reader_v1")
    key = answer_cache_key(settings, "https://openrouter.ai/api/v1", MESSAGES)
    assert key.hex() == "2c24010e973d21dd308f7da6221ec2eee678783ea184f8e5f905eca8da98c694"

    # Every field that can change the answer must change the key.
    assert answer_cache_key(settings, "http://127.0.0.1:1", MESSAGES) != key
    other_provider = GeneratorSettings(provider="opencode_go", model="openai/gpt-4o-mini", prompt_version="reader_v1")
    assert answer_cache_key(other_provider, CHAT_PROVIDERS["opencode_go"].base_url, MESSAGES) != key
    with_reasoning = GeneratorSettings(
        provider="openrouter", model="openai/gpt-4o-mini", prompt_version="reader_v1", reasoning_effort="none"
    )
    assert answer_cache_key(with_reasoning, "https://openrouter.ai/api/v1", MESSAGES) != key
    with_system = [{"role": "system", "content": "Be brief."}, *MESSAGES]
    assert answer_cache_key(settings, "https://openrouter.ai/api/v1", with_system) != key
    pinned = GeneratorSettings(
        provider="openrouter", model="openai/gpt-4o-mini", prompt_version="reader_v1", provider_routing=("openai",)
    )
    assert answer_cache_key(pinned, "https://openrouter.ai/api/v1", MESSAGES) != key


@pytest.mark.parametrize(
    ("overrides", "pattern"),
    [
        ({"model": ""}, "model"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"passages": 0}, "passages"),
        ({"temperature": -1.0}, "temperature"),
        ({"reasoning_effort": "max"}, "reasoning_effort"),
        ({"prompt_version": ""}, "prompt_version"),
        ({"min_score": float("nan")}, "min_score"),
    ],
)
def test_generator_settings_validate_their_fields(overrides, pattern):
    # Bug caught: an invalid setting surfacing only when a client is built or a request is sent.
    values = {"provider": "openrouter", "model": "test-model"}
    values.update(overrides)
    with pytest.raises(ValueError, match=pattern):
        GeneratorSettings(**values)


def test_generator_settings_refuse_an_unknown_provider():
    # Bug caught: a typo in the provider name failing only on the first paid call.
    with pytest.raises(ValueError, match="unknown chat provider"):
        GeneratorSettings(provider="bogus", model="test-model")


@pytest.mark.integration
@pytest.mark.parametrize("provider", ["openrouter", "opencode_go", "openai_compatible"])
def test_payload_shape_is_the_openai_shape_for_each_provider(provider):
    # Bug caught: a provider posting to the wrong path or payload, so the server rejects every call.
    with FakeChatServer() as server:
        client = _client(server, provider=provider)
        try:
            generated = client.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE), _passage("p2", PASSAGE_TWO)])
        finally:
            client.close()

    request = server.requests[0]
    assert request["model"] == "test-model"
    assert request["temperature"] == 0.0
    assert request["max_tokens"] == defaults.GENERATION_MAX_TOKENS
    assert "reasoning" not in request
    message = request["messages"][0]
    assert message["role"] == "user"
    assert "Passages:\n[1] First passage about cats.\n\n[2] Second passage about dogs." in message["content"]
    assert "Question: Who wrote it?" in message["content"]
    assert generated.provider == provider
    assert generated.text == "The answer."


@pytest.mark.integration
@pytest.mark.parametrize(
    ("provider", "reasoning_effort", "field", "value"),
    [
        ("openrouter", None, None, None),
        ("openrouter", "none", "reasoning", {"enabled": False}),
        ("openrouter", "low", "reasoning", {"effort": "low"}),
        ("openrouter", "high", "reasoning", {"effort": "high"}),
        ("opencode_go", None, None, None),
        ("opencode_go", "low", "reasoning_effort", "low"),
        ("opencode_go", "high", "reasoning_effort", "high"),
    ],
)
def test_reasoning_effort_uses_the_provider_wire_format(provider, reasoning_effort, field, value):
    # Bug caught: reasoning sent in one provider's wire format to the other, "none" sent as a string a
    # provider rejects, or None sent as a field.
    with FakeChatServer() as server:
        client = _client(server, provider=provider, reasoning_effort=reasoning_effort)
        try:
            client.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)])
        finally:
            client.close()
    request = server.requests[0]
    if field is None:
        assert "reasoning" not in request
        assert "reasoning_effort" not in request
    else:
        assert request[field] == value


@pytest.mark.integration
def test_provider_routing_pins_the_openrouter_providers_with_no_fallback():
    # Bug caught: the provider order sent without allow_fallbacks=false, so OpenRouter silently answers some
    # questions from another upstream provider, or the field sent when no routing is set.
    with FakeChatServer() as server:
        with _client(server, provider="openrouter", provider_routing=("openai", "azure")) as client:
            client.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)])
        with _client(server) as client:
            client.generate("Who wrote it?", [_passage("p1", PASSAGE_TWO)])
    assert server.requests[0]["provider"] == {"order": ["openai", "azure"], "allow_fallbacks": False}
    assert "provider" not in server.requests[1]


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"provider": "opencode_go", "provider_routing": ("openai",)}, ConfigurationError),
        ({"provider_routing": ()}, ValueError),
        ({"provider_routing": ("openai", " ")}, ValueError),
    ],
)
def test_provider_routing_is_refused_off_openrouter_or_empty(overrides, error):
    # Bug caught: a routing that opencode_go ignores, or an empty name that OpenRouter rejects on the first call.
    values = {"provider": "openrouter", "model": "test-model", **overrides}
    with pytest.raises(error, match="provider_routing"):
        GeneratorSettings(**values)


@pytest.mark.integration
def test_opencode_go_sends_one_session_id_per_client_and_openrouter_none(monkeypatch):
    # Bug caught: no x-opencode-session header (OpenCode Go answers HTTP 400 MissingSessionID to every call), a
    # new id on every request (a new session per question), or the header leaking to OpenRouter.
    monkeypatch.setenv(defaults.OPENCODE_GO_KEY_VARIABLE, "test-key")
    monkeypatch.setenv(defaults.OPENROUTER_KEY_VARIABLE, "test-key")
    with FakeChatServer() as server:
        _point_provider_at(monkeypatch, "opencode_go", server.base_url)
        _point_provider_at(monkeypatch, "openrouter", server.base_url)
        for provider in ("opencode_go", "opencode_go", "openrouter"):
            with ChatClient(_settings(server, provider=provider)) as client:
                client.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)])
                client.generate("Who wrote it?", [_passage("p2", PASSAGE_TWO)])
    first, second, third = server.session_headers[0:2], server.session_headers[2:4], server.session_headers[4:6]
    assert first[0] is not None
    assert first[0].startswith("skinnyrag-")
    assert first[0] == first[1]
    assert second[0] == second[1] != first[0]
    assert third == [None, None]


def test_opencode_go_refuses_to_disable_thinking():
    # Bug caught: sending reasoning "none" to opencode_go, which does not understand it, so the call fails.
    with pytest.raises(ConfigurationError, match="opencode_go"):
        GeneratorSettings(provider="opencode_go", model="test-model", reasoning_effort="none")


@pytest.mark.integration
def test_served_model_and_provider_are_parsed_and_none_when_absent():
    # Bug caught: dropping the served snapshot or upstream provider, so a rerun would pay again to learn them.
    with FakeChatServer() as server:
        server.served_model = "openai/gpt-4o-mini-2024-07-18"
        server.served_provider = "OpenAI"
        client = _client(server)
        try:
            generated = client.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)])
        finally:
            client.close()
    assert generated.served_model == "openai/gpt-4o-mini-2024-07-18"
    assert generated.served_provider == "OpenAI"

    # A response without the fields reads as None.
    with FakeChatServer() as server:
        server.served_model = None
        server.served_provider = None
        client = _client(server)
        try:
            generated = client.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)])
        finally:
            client.close()
    assert generated.served_model is None
    assert generated.served_provider is None


@pytest.mark.integration
def test_served_model_and_provider_replay_from_the_cache(tmp_path):
    # Bug caught: the served snapshot/provider lost on replay, so a cache-only rerun reports None.
    cache_path = tmp_path / "answers.sqlite3"
    with FakeChatServer() as server:
        server.served_model = "openai/gpt-4o-mini-2024-07-18"
        server.served_provider = "OpenAI"
        client = _client(server, cache=CacheSettings(cache_path))
        try:
            client.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)])
        finally:
            client.close()
        server_url = server.base_url

    offline = ChatClient(
        GeneratorSettings(
            provider="openai_compatible",
            model="test-model",
            base_url=server_url,
            prompt_version=defaults.READER_PROMPT_VERSION,
            cache=CacheSettings(cache_path, mode="read_only"),
        )
    )
    try:
        replayed = offline.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)])
    finally:
        offline.close()
    assert replayed.served_model == "openai/gpt-4o-mini-2024-07-18"
    assert replayed.served_provider == "OpenAI"


@pytest.mark.integration
def test_non_string_answer_content_is_refused():
    # Bug caught: a list-of-parts content str()'d into an answer instead of refused as a wrong shape.
    with FakeChatServer() as server:
        server.raw_content = [{"type": "text", "text": "hi"}]
        client = _client(server)
        try:
            with pytest.raises(ValueError, match="content is not text"):
                client.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)])
        finally:
            client.close()


@pytest.mark.integration
def test_a_transient_failure_is_retried_then_succeeds():
    # Bug caught: no retry on a transient 503, so a single blip fails the whole answer.
    with FakeChatServer() as server:
        server.fail_next = 1
        client = _client(server)
        try:
            generated = client.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)])
        finally:
            client.close()
    assert generated.text == "The answer."
    assert len(server.requests) == 2


@pytest.mark.integration
def test_retries_stop_after_the_configured_limit():
    # Bug caught: retrying forever, so a broken provider hangs the run.
    with FakeChatServer() as server:
        server.fail_next = 10
        server.fail_status = 503
        client = _client(server)
        try:
            with pytest.raises(ServiceError, match="HTTP 503") as error_info:
                client.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)])
        finally:
            client.close()
    assert error_info.value.route == "generation/openai_compatible"
    assert error_info.value.status == 503
    assert len(server.requests) == 2


@pytest.mark.integration
def test_retry_after_is_honoured_over_the_backoff():
    # Bug caught: the Retry-After hint ignored, so a rate-limited provider fails more than it must.
    sleeps: list[float] = []
    with FakeChatServer() as server:
        server.fail_next = 1
        server.retry_after = "3"
        http = JsonHttpClient(
            HttpSettings(
                base_url=server.base_url,
                route="generation/openai_compatible",
                timeout_sec=5.0,
                retry=RetryPolicy(max_attempts=2, base_delay_sec=5.0, max_delay_sec=60.0),
            ),
            api_key=None,
            sleep=sleeps.append,
        )
        client = ChatClient(_settings(server), http=http)
        try:
            client.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)])
        finally:
            client.close()
    assert sleeps == [3.0]


@pytest.mark.integration
def test_cache_replay_makes_no_request(tmp_path):
    # Bug caught: re-sending a paid request for an answer already in the cache.
    cache_path = tmp_path / "answers.sqlite3"
    with FakeChatServer() as server:
        client = _client(server, cache=CacheSettings(cache_path))
        try:
            first = client.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)])
            second = client.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)])
        finally:
            client.close()
    assert first.text == second.text == "The answer."
    assert len(server.requests) == 1
    server_url = server.base_url

    # The server is gone; the read-only client answers from the cache without any connection. The key holds the
    # base URL, so the offline client must reuse the same URL to find the entry.
    offline = ChatClient(
        GeneratorSettings(
            provider="openai_compatible",
            model="test-model",
            base_url=server_url,
            prompt_version=defaults.READER_PROMPT_VERSION,
            cache=CacheSettings(cache_path, mode="read_only"),
        )
    )
    try:
        assert offline.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)]).text == "The answer."
        with pytest.raises(CacheMissError, match="cache-only"):
            offline.generate("Who wrote it?", [_passage("p2", PASSAGE_TWO)])
    finally:
        offline.close()


@pytest.mark.integration
def test_a_truncated_answer_is_flagged_and_logged(caplog):
    # Bug caught: a truncated answer silently returned as complete, or raised instead of flagged.
    with FakeChatServer() as server:
        server.finish_reason = "length"
        client = _client(server)
        try:
            with caplog.at_level("WARNING", logger="skinnyrag.clients.generation"):
                generated = client.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)])
        finally:
            client.close()
    assert generated.finish_reason == "length"
    assert "was cut by max_tokens" in caplog.text


@pytest.mark.integration
def test_an_empty_answer_raises_a_service_error():
    # Bug caught: an empty answer returned as a valid result, so eval scores nothing without noticing.
    with FakeChatServer() as server:
        server.answer_text = ""
        client = _client(server)
        try:
            with pytest.raises(ServiceError, match="max_tokens") as error_info:
                client.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)])
        finally:
            client.close()
    assert "reasoning_effort" in str(error_info.value)
    assert error_info.value.route == "generation/openai_compatible"


@pytest.mark.integration
def test_thinking_text_is_never_returned_as_the_answer():
    # Bug caught: message.reasoning returned as the answer for a reasoning model.
    with FakeChatServer() as server:
        server.reasoning_text = "Let me think about this step by step."
        server.answer_text = "The final answer."
        client = _client(server)
        try:
            generated = client.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)])
        finally:
            client.close()
    assert generated.text == "The final answer."
    assert "think" not in generated.text


@pytest.mark.integration
def test_usage_tokens_reasoning_and_cost_are_parsed():
    # Bug caught: reasoning tokens and cost dropped from the usage, so the run file under-reports.
    with FakeChatServer() as server:
        server.input_tokens = 12
        server.output_tokens = 5
        server.reasoning_tokens = 7
        server.cost_usd = 0.0015
        client = _client(server)
        try:
            generated = client.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)])
        finally:
            client.close()
    usage = generated.usage
    assert usage.input_tokens == 12
    assert usage.output_tokens == 5
    assert usage.reasoning_tokens == 7
    assert usage.cost_usd == pytest.approx(0.0015)


def test_provider_key_variable_is_required(monkeypatch):
    # Bug caught: an anonymous call that the provider answers 401 after the run has started.
    monkeypatch.delenv(defaults.OPENROUTER_KEY_VARIABLE, raising=False)
    with pytest.raises(ConfigurationError, match="OPENROUTER_API_KEY"):
        ChatClient(GeneratorSettings(provider="openrouter", model="test-model"))


@pytest.mark.integration
def test_key_value_never_appears_in_an_error_message(monkeypatch):
    # Bug caught: the key value leaking into an error message through the route or URL.
    monkeypatch.setenv("TEST_CHAT_KEY", "top-secret-token")
    with FakeChatServer() as server:
        server.fail_next = 1
        server.fail_status = 401
        client = ChatClient(_settings(server, key_variable="TEST_CHAT_KEY"))
        try:
            with pytest.raises(ServiceError) as error_info:
                client.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)])
        finally:
            client.close()
    assert "top-secret-token" not in str(error_info.value)


@pytest.mark.integration
def test_a_closed_client_refuses_even_a_cached_call(tmp_path):
    # Bug caught: the cache reopening its file after close(), so a closed client keeps answering.
    with FakeChatServer() as server:
        client = _client(server, cache=CacheSettings(tmp_path / "answers.sqlite3"))
        client.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)])
        client.close()
        with pytest.raises(ValueError, match="closed"):
            client.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)])


def _source_passage(passage_id: str, text: str, source_id: str) -> Passage:
    """Build a passage alone in its own source, so the overlap merge keeps it whole."""
    return Passage(passage_id=passage_id, text=text, source_id=source_id, source_version="1", start=0, end=len(text))


@pytest.mark.integration
def test_rag_prompt_sends_numbered_passages_and_reads_the_citations_back():
    # Bug caught: rag_v1 sent without its system message or numbers, or citations read against the wrong list.
    passages = [_source_passage("p1", PASSAGE_ONE, "a.md"), _source_passage("p2", PASSAGE_TWO, "b.md")]
    with FakeChatServer() as server:
        server.answer_text = "Dogs [2]."
        client = _client(server, prompt_version="rag_v1")
        try:
            generated = client.generate("Which animal?", passages)
        finally:
            client.close()

    messages = server.requests[0]["messages"]
    assert [message["role"] for message in messages] == ["system", "user"]
    assert '<passage number="2">\nSecond passage about dogs.\n</passage>' in messages[1]["content"]
    assert generated.text == "Dogs [2]."
    assert generated.cited_passages == (1,)
    assert generated.citation_error is False
    assert generated.abstained is False


@pytest.mark.integration
def test_rag_prompt_abstains_without_a_call_when_no_passage_is_left():
    # Bug caught: a paid call made with an empty context, or an empty-context answer not marked as an abstention.
    with FakeChatServer() as server:
        client = _client(server, prompt_version="rag_v1")
        try:
            generated = client.generate("Which animal?", [])
        finally:
            client.close()

    assert server.requests == []
    assert generated.text == defaults.ABSTENTION_TEXT
    assert generated.abstained is True
    assert generated.finish_reason == "local_abstention"


@pytest.mark.integration
def test_citations_are_read_again_from_the_cached_raw_reply(tmp_path):
    # Bug caught: parsed citations frozen in the cache (so a parser fix needs a paid call again), or a replayed
    # answer losing its citation flags.
    passages = [_source_passage("p1", PASSAGE_ONE, "a.md"), _source_passage("p2", PASSAGE_TWO, "b.md")]
    cache = CacheSettings(tmp_path / "answers.sqlite3")
    with FakeChatServer() as server:
        server.answer_text = "Cats [1], dogs [1, 2]."
        client = _client(server, prompt_version="rag_v1", cache=cache)
        try:
            fresh = client.generate("Which animals?", passages)
            replayed = client.generate("Which animals?", passages)
        finally:
            client.close()

    assert len(server.requests) == 1
    assert replayed == fresh
    assert (fresh.cited_passages, fresh.citation_error) == ((0,), True)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"provider": "openrouter", "base_url": "https://api.z.ai/api/paas/v4"}, "fixed endpoint"),
        ({"provider": "opencode_go", "key_variable": "ZAI_API_KEY"}, "fixed endpoint"),
        ({"provider": "openai_compatible"}, "needs the server URL"),
        ({"provider": "openai_compatible", "base_url": "http://127.0.0.1:1/v1", "key_variable": " "}, "key_variable"),
    ],
)
def test_a_key_is_only_sent_to_the_server_it_belongs_to(overrides, message):
    # Bug caught: the OpenRouter key sent to another server given as base_url (the key leaks to a third party),
    # or an openai_compatible provider with no URL that fails only at the first call.
    with pytest.raises((ConfigurationError, ValueError), match=message):
        GeneratorSettings(model="test-model", **overrides)


@pytest.mark.integration
@pytest.mark.parametrize(("key_variable", "expected_header"), [("TEST_CHAT_KEY", "Bearer secret"), (None, None)])
def test_openai_compatible_sends_the_key_of_its_own_variable_or_none(monkeypatch, key_variable, expected_header):
    # Bug caught: the key of another provider sent to this server, or a local server without a key refused at
    # start because some key variable is unset.
    monkeypatch.setenv("TEST_CHAT_KEY", "secret")
    monkeypatch.setenv(defaults.OPENROUTER_KEY_VARIABLE, "openrouter-key")
    with FakeChatServer() as server, ChatClient(_settings(server, key_variable=key_variable)) as client:
        answer = client.generate("Who wrote it?", [_passage("p1", PASSAGE_ONE)])
    assert server.authorization_headers == [expected_header]
    assert answer.provider == "openai_compatible"
