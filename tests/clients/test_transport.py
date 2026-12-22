"""HTTP layer: retry timing and limits, kept-alive reuse, quota and redirect refusal, key secrecy."""

import logging
import socket
import threading

import pytest

from fakes import FakeEmbeddingServer
from skinnyrag.clients.transport import HttpSettings, JsonHttpClient, RequestThrottle, RetryPolicy, read_api_key
from skinnyrag.errors import ConfigurationError, ServiceError


def test_retry_delay_doubles_until_the_cap_and_honours_retry_after():
    # Bug caught: a linear delay, or Retry-After ignored (rate-limited servers then fail more).
    policy = RetryPolicy(max_attempts=6, base_delay_sec=2.0, max_delay_sec=60.0)
    assert [policy.delay_sec(attempt, None) for attempt in (1, 2, 3, 4, 6)] == [2.0, 4.0, 8.0, 16.0, 60.0]
    assert policy.delay_sec(1, 5.0) == 5.0
    assert policy.delay_sec(1, 3600.0) == 60.0


def test_read_api_key_returns_none_without_a_variable_and_refuses_an_unset_one(monkeypatch):
    # Bug caught: sending an unauthenticated request instead of failing before it leaves.
    assert read_api_key(None) is None
    monkeypatch.delenv("SKINNYRAG_TEST_KEY", raising=False)
    with pytest.raises(ConfigurationError, match="SKINNYRAG_TEST_KEY"):
        read_api_key("SKINNYRAG_TEST_KEY")
    monkeypatch.setenv("SKINNYRAG_TEST_KEY", "s3cret-value")
    assert read_api_key("SKINNYRAG_TEST_KEY") == "s3cret-value"


def test_missing_key_error_never_contains_a_secret(monkeypatch):
    # Bug caught: the key value leaking into an error message through the variable name path.
    monkeypatch.setenv("SKINNYRAG_TEST_KEY", "s3cret-value")
    monkeypatch.setenv("SKINNYRAG_OTHER_KEY", "")
    with pytest.raises(ConfigurationError) as error_info:
        read_api_key("SKINNYRAG_OTHER_KEY")
    assert "s3cret-value" not in str(error_info.value)


def test_base_url_validation_error_never_echoes_a_query_secret():
    # Bug caught: quoting the full URL in a validation error, leaking an api_key query parameter, or dropping
    # the URL entirely, so the user cannot tell which endpoint is wrong.
    settings = HttpSettings(
        base_url="https://example.com/v1?api_key=top-secret-token",
        route="embeddings/nim",
        timeout_sec=5.0,
    )
    with pytest.raises(ValueError, match="query, fragment or trailing slash") as error_info:
        JsonHttpClient(settings, api_key=None)
    assert "top-secret-token" not in str(error_info.value)
    assert "https://example.com/v1" in str(error_info.value)


def _client_for(server: FakeEmbeddingServer, sleeps: list[float]) -> JsonHttpClient:
    """Build a client for one fake server with a zero-delay retry policy recording its sleeps."""
    settings = HttpSettings(
        base_url=server.base_url,
        route="embeddings/nim",
        timeout_sec=5.0,
        retry=RetryPolicy(max_attempts=3, base_delay_sec=0.0, max_delay_sec=0.0),
    )
    return JsonHttpClient(settings, api_key=None, sleep=sleeps.append)


@pytest.mark.integration
def test_client_retries_a_503_then_succeeds_on_the_same_pooled_connection():
    # Bug caught: no retry on a transient 503, or a new connection (and TLS setup) per request.
    sleeps: list[float] = []
    with FakeEmbeddingServer(dimension=4) as server:
        server.fail_next = 1
        with _client_for(server, sleeps) as client:
            first = client.post("/embeddings", {"model": "m", "input": ["one"]})
            second = client.post("/embeddings", {"model": "m", "input": ["two"]})
        assert isinstance(first, dict)
        assert isinstance(second, dict)
        assert len(sleeps) == 1
        ports = [request["client_port"] for request in server.requests]
        assert ports[0] == ports[1] == ports[2]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("status", "attempts", "hint"),
    [(503, 3, "read its log"), (429, 3, "rate limited"), (404, 1, "check the server URL")],
)
def test_client_gives_up_with_the_route_the_status_and_a_hint_for_its_class(status, attempts, hint):
    # Bug caught: retrying forever, raising without the route/status callers need, or telling the user to
    # check the URL when a server that was reached failed inside (an out-of-memory 5xx, for example).
    sleeps: list[float] = []
    with FakeEmbeddingServer(dimension=4) as server:
        server.fail_next = 10
        server.fail_status = status
        client = _client_for(server, sleeps)
        with pytest.raises(ServiceError) as error_info:
            client.post("/embeddings", {"model": "m", "input": ["one"]})
        client.close()
        assert error_info.value.route == "embeddings/nim"
        assert error_info.value.status == status
        assert hint in str(error_info.value)
        assert len(server.requests) == attempts


@pytest.mark.integration
@pytest.mark.parametrize("gzip_responses", [False, True])
def test_a_refused_request_shows_the_provider_reason_with_the_key_masked(gzip_responses):
    # Bug caught: a 400 that only says "check the URL" when the provider said why (OpenCode Go's
    # MissingSessionID), the key echoed by a provider printed in the message, or a gzipped reason missed.
    with FakeEmbeddingServer(dimension=4) as server:
        server.fail_next = 1
        server.fail_status = 400
        server.gzip_responses = gzip_responses
        server.fail_body = {
            "error": {"type": "MissingSessionID", "message": "key test-secret-key lacks a session", "extra": "x"}
        }
        settings = HttpSettings(base_url=server.base_url, route="generation/opencode_go", timeout_sec=5.0)
        with (
            JsonHttpClient(settings, api_key="test-secret-key") as client,
            pytest.raises(ServiceError) as error_info,
        ):
            client.post("/chat/completions", {"model": "m"})
    message = str(error_info.value)
    assert "MissingSessionID: key *** lacks a session" in message
    assert "test-secret-key" not in message
    assert "extra" not in message


@pytest.mark.integration
@pytest.mark.parametrize("gzip_responses", [False, True])
@pytest.mark.parametrize(
    "quota_body",
    [
        {"error": {"message": "free-models-per-day quota exhausted"}},
        {"error": {"type": "GoUsageLimitError", "message": "OpenCode Go usage limit reached (5-hour)"}},
    ],
)
def test_daily_quota_429_fails_at_once_without_retrying(gzip_responses, quota_body):
    # Bug caught: retrying a quota that no retry can fix (OpenRouter's daily quota, an OpenCode Go 5-hour
    # limit) and reporting the wasted requests as attempts; or missing the marker when the 429 body is
    # gzip-compressed, since the client asks for gzip.
    sleeps: list[float] = []
    with FakeEmbeddingServer(dimension=4) as server:
        server.fail_next = 10
        server.fail_status = 429
        server.fail_body = quota_body
        server.gzip_responses = gzip_responses
        client = _client_for(server, sleeps)
        with pytest.raises(ServiceError, match="daily quota or usage limit"):
            client.post("/embeddings", {"model": "m", "input": ["one"]})
        client.close()
        assert len(server.requests) == 1
        assert sleeps == []


@pytest.mark.integration
def test_redirect_is_refused_and_the_key_is_not_forwarded_or_printed():
    # Bug caught: following a redirect with a second request, or printing the key in errors.
    sleeps: list[float] = []
    with FakeEmbeddingServer(dimension=4) as server:
        server.redirect_next = True
        settings = HttpSettings(base_url=server.base_url, route="embeddings/nim", timeout_sec=5.0)
        client = JsonHttpClient(settings, api_key="top-secret-token", sleep=sleeps.append)
        with pytest.raises(ServiceError) as error_info:
            client.post("/embeddings", {"model": "m", "input": ["one"]})
        client.close()
        assert "top-secret-token" not in str(error_info.value)
        assert len(server.requests) == 1


@pytest.mark.integration
def test_gzip_responses_are_decompressed():
    # Bug caught: returning compressed bytes as if they were JSON (large embedding answers are gzipped).
    sleeps: list[float] = []
    with FakeEmbeddingServer(dimension=4) as server:
        server.gzip_responses = True
        with _client_for(server, sleeps) as client:
            result = client.post("/embeddings", {"model": "m", "input": ["one"]})
        assert isinstance(result, dict)
        assert result["data"][0]["index"] == 0


@pytest.mark.integration
@pytest.mark.parametrize("damage", ["truncated", "corrupt"])
def test_a_broken_gzip_body_raises_a_service_error(damage):
    # Bug caught: a raw EOFError (cut body) or zlib.error (bad bytes) escaping instead of a ServiceError
    # that names the route, so callers that catch ServiceError crash.
    sleeps: list[float] = []
    with FakeEmbeddingServer(dimension=4) as server:
        server.gzip_responses = True
        server.gzip_damage = damage
        with _client_for(server, sleeps) as client, pytest.raises(ServiceError, match="not valid gzip"):
            client.post("/embeddings", {"model": "m", "input": ["one"]})


def test_plain_http_to_a_non_loopback_host_is_refused():
    # Bug caught: sending a bearer key in clear text to a remote host.
    with pytest.raises(ValueError, match="https"):
        JsonHttpClient(
            HttpSettings(base_url="http://example.com/v1", route="embeddings/nim", timeout_sec=5.0),
            api_key="token",
        )


@pytest.mark.integration
def test_an_unexpected_request_error_gives_the_connection_back_to_the_pool():
    # Bug caught: an error outside the network errors (here a header value http.client refuses) keeps
    # the pooled connection, so with one connection the next request waits forever.
    with FakeEmbeddingServer(dimension=4) as server:
        settings = HttpSettings(
            base_url=server.base_url,
            route="embeddings/nim",
            timeout_sec=5.0,
            retry=RetryPolicy(max_attempts=1, base_delay_sec=0.0, max_delay_sec=0.0),
            pool_size=1,
            extra_headers=(("X-Broken", "line\nbreak"),),
        )
        with JsonHttpClient(settings, api_key=None) as client:
            with pytest.raises(ValueError, match="header"):
                client.post("/embeddings", {"model": "m", "input": ["one"]})

            # Send a second request in a thread: it must fail the same way, not wait for a free connection.
            errors: list[BaseException] = []
            second = threading.Thread(target=_post_and_record, args=(client, errors), daemon=True)
            second.start()
            second.join(timeout=5.0)
            assert not second.is_alive(), "the second request is still waiting for a pooled connection"
            assert len(errors) == 1
            assert isinstance(errors[0], ValueError)


def _post_and_record(client: JsonHttpClient, errors: list[BaseException]) -> None:
    """Send one request and record the ValueError it raises."""
    try:
        client.post("/embeddings", {"model": "m", "input": ["two"]})
    except ValueError as error:
        errors.append(error)


class _FakeClock:
    """Monotonic clock that only moves when a test sleeps on it."""

    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)


def test_throttle_spaces_requests_started_together_and_lets_a_late_one_go_at_once():
    # Bug caught: every thread that starts together reading the same free time and leaving at once,
    # so a free tier answers the burst with HTTP 429; or a wait added after a long quiet time.
    clock = _FakeClock()
    throttle = RequestThrottle(30, sleep=clock.sleep, clock=clock.time)

    # Three requests at the same instant: the first leaves at once, the next two 2 s and 4 s later.
    for _ in range(3):
        throttle.wait()
    assert clock.sleeps == [2.0, 4.0]

    # A request long after the last reserved time leaves at once.
    clock.now += 60.0
    throttle.wait()
    assert clock.sleeps == [2.0, 4.0]


@pytest.mark.integration
def test_client_throttles_every_attempt_retries_included():
    # Bug caught: a throttle that spaces new requests but lets a retry after a 503 leave at once.
    sleeps: list[float] = []
    with FakeEmbeddingServer(dimension=4) as server:
        server.fail_next = 1
        settings = HttpSettings(
            base_url=server.base_url,
            route="embeddings/nim",
            timeout_sec=5.0,
            retry=RetryPolicy(max_attempts=3, base_delay_sec=0.0, max_delay_sec=0.0),
            requests_per_minute=60,
        )
        with JsonHttpClient(settings, api_key=None, sleep=sleeps.append) as client:
            client.post("/embeddings", {"model": "m", "input": ["one"]})

    # Sleeps: the zero retry delay, then the throttle wait of about 1 s before the second attempt.
    throttle_waits = [seconds for seconds in sleeps if seconds > 0]
    assert len(throttle_waits) == 1
    assert throttle_waits[0] == pytest.approx(1.0, abs=0.2)


@pytest.mark.integration
def test_each_retry_after_a_network_error_is_logged_at_info(caplog):
    # Bug caught: retries logged at DEBUG only, so the CLI stays silent for minutes on a wrong URL.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        closed_port = probe.getsockname()[1]
    settings = HttpSettings(
        base_url=f"http://127.0.0.1:{closed_port}/v1",
        route="embeddings/vllm",
        timeout_sec=5.0,
        retry=RetryPolicy(max_attempts=3, base_delay_sec=0.0, max_delay_sec=0.0),
    )
    caplog.set_level(logging.INFO, logger="skinnyrag.clients.transport")
    with JsonHttpClient(settings, api_key=None, sleep=lambda _delay_sec: None) as client, pytest.raises(ServiceError):
        client.get("/models")
    retry_lines = [record.getMessage() for record in caplog.records if record.levelno == logging.INFO]
    assert len(retry_lines) == 2
    assert "attempt 1 of 3" in retry_lines[0]
    assert "attempt 2 of 3" in retry_lines[1]
