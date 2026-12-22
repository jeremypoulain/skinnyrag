"""Decider server: benchmark request, /health and /score with a fake scorer, 503 loading, 400 cases, GPU lock."""

import http.client
import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from skinnyrag import defaults
from skinnyrag.clients.decider import DeciderClient, DeciderSettings
from skinnyrag.clients.transport import RetryPolicy
from skinnyrag.errors import ConfigurationError, GpuMemoryError, ServiceError
from skinnyrag.server.decider import (
    DeciderServer,
    _DeciderHandler,
    build_server,
    health_payload,
)


class _FakeScorer:
    """Scorer that returns a fixed score per passage text, records calls, and can sleep inside the call."""

    def __init__(self, scores_by_text: dict[str, float] | None = None, *, delay_sec: float = 0.0) -> None:
        """Start with no calls; a delay makes the call hold the GPU for that long."""
        self._scores_by_text = dict(scores_by_text or {})
        self._delay_sec = delay_sec
        self.calls: list[tuple[str, tuple[str, ...]]] = []
        self.max_in_flight = 0
        self._in_flight = 0
        self._lock = threading.Lock()

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Record the call, sleep when asked, then return the fixed scores in passage order."""
        with self._lock:
            self.calls.append((query, tuple(passages)))
            self._in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self._in_flight)
        try:
            if self._delay_sec:
                time.sleep(self._delay_sec)
            return [self._scores_by_text.get(text, 0.0) for text in passages]
        finally:
            with self._lock:
                self._in_flight -= 1


class _OutOfMemoryOnceScorer(_FakeScorer):
    """Scorer whose first call runs out of GPU memory, as on a card shared with vLLM."""

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Fail the first call with GpuMemoryError, then score as the fake scorer does."""
        if not self.calls:
            self.calls.append((query, tuple(passages)))
            raise GpuMemoryError("the GPU ran out of memory while scoring")
        return super().score(query, passages)


class _RunningServer:
    """Run one built DeciderServer in a thread on its bound port."""

    def __init__(self, server: DeciderServer) -> None:
        """Keep the server; serving starts on entry."""
        self._server = server
        self._thread = threading.Thread(target=server.serve_forever, daemon=True)

    def __enter__(self) -> "_RunningServer":
        """Start serving in the background thread."""
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        """Stop serving and close the listening socket."""
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    @property
    def base_url(self) -> str:
        """HTTP base URL of the bound server, without a trailing slash."""
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"


def _open(request: Request) -> tuple[int, dict]:
    """Send one HTTP request and return its status and JSON body, errors included."""
    try:
        with urlopen(request, timeout=5) as reply:
            return reply.status, json.loads(reply.read().decode("utf-8"))
    except HTTPError as error:
        return error.code, json.loads(error.read().decode("utf-8"))


def _request_json(base_url: str, path: str, payload: object = None) -> tuple[int, dict]:
    """Send one JSON request (GET when no payload is given) and return status and body."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = Request(
        base_url + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data is not None else "GET",
    )
    return _open(request)


def _request_raw(base_url: str, path: str, raw: bytes) -> tuple[int, dict]:
    """Send one raw POST body and return status and JSON body."""
    request = Request(base_url + path, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    return _open(request)


def _health(**overrides: object) -> dict[str, object]:
    """Build the pinned health body of a fake-GPU server, with field overrides for mismatch tests."""
    body = health_payload(revision=defaults.DECIDER_REVISION, fast=True, fp8=False, device="fake-gpu")
    body.update(overrides)
    return body


def test_handler_disables_nagle_for_fast_replies():
    # Bug caught: Nagle's algorithm left on, so each reply waits about 40 ms for a delayed ACK.
    assert _DeciderHandler.disable_nagle_algorithm is True


@pytest.mark.integration
def test_health_reports_the_full_benchmark_identity():
    # Bug caught: a renamed or missing field that the client checks (model_id, revision, mode, context,
    # fast), or a dropped benchmark field (device, score, prompt) that other consumers read.
    server = build_server("127.0.0.1", 0, _FakeScorer(), _health())
    with _RunningServer(server) as running:
        status, body = _request_json(running.base_url, "/health")
    assert status == 200
    assert body == {
        "device": "fake-gpu",
        "model_id": defaults.DECIDER_MODEL_ID,
        "revision": defaults.DECIDER_REVISION,
        "mode": defaults.DECIDER_MODE,
        "context": True,
        "fast": True,
        "fp8": False,
        "score": "noul logit margin true-false",
        "prompt": "context",
    }


@pytest.mark.integration
def test_score_returns_scorer_scores_in_passage_order_in_one_call():
    # Bug caught: scores sorted, reversed, or aligned to sorted passages; or one scorer call per passage,
    # which would change the one-context scores of the benchmark runs.
    passages = ["gamma text", "alpha text", "beta text"]
    scorer = _FakeScorer({"gamma text": 0.25, "alpha text": -1.5, "beta text": 2.5})
    server = build_server("127.0.0.1", 0, scorer, _health())
    with _RunningServer(server) as running:
        status, body = _request_json(running.base_url, "/score", {"query": "q?", "passages": passages})
    assert status == 200
    assert body["scores"] == [0.25, -1.5, 2.5]
    assert isinstance(body["elapsed_ms"], float)
    assert body["elapsed_ms"] >= 0
    assert scorer.calls == [("q?", tuple(passages))]


@pytest.mark.integration
def test_real_client_passes_health_and_scores_against_this_server():
    # Bug caught: a /health field this server reports under another name or value, which the real
    # DeciderClient refuses before any scoring.
    scorer = _FakeScorer({"cats sleep": 1.0, "quantum physics": -2.0})
    server = build_server("127.0.0.1", 0, scorer, _health())
    with _RunningServer(server) as running:
        client = DeciderClient(
            DeciderSettings(
                base_url=running.base_url,
                retry=RetryPolicy(max_attempts=2, base_delay_sec=0.0, max_delay_sec=0.0),
            )
        )
        try:
            client.check_health()
            scores = client.score("cats?", ["cats sleep", "quantum physics"])
        finally:
            client.close()
    assert scores == [1.0, -2.0]


@pytest.mark.integration
def test_real_client_retries_a_call_that_ran_out_of_gpu_memory():
    # Bug caught: an out-of-memory call answered with a status the client does not retry (500), so one short
    # memory peak on a shared card stops the whole run.
    scorer = _OutOfMemoryOnceScorer({"cats sleep": 1.0})
    server = build_server("127.0.0.1", 0, scorer, _health())
    with _RunningServer(server) as running:
        client = DeciderClient(
            DeciderSettings(
                base_url=running.base_url,
                retry=RetryPolicy(
                    max_attempts=2, base_delay_sec=0.0, max_delay_sec=0.0, retry_statuses=frozenset({503})
                ),
            )
        )
        try:
            scores = client.score("cats?", ["cats sleep"])
        finally:
            client.close()
    assert scores == [1.0]
    assert len(scorer.calls) == 2


@pytest.mark.integration
@pytest.mark.parametrize("client_key", ["server-secret", None, "wrong-secret"])
def test_server_with_a_key_answers_only_the_client_that_sends_it(monkeypatch, client_key):
    # Bug caught: a server key that is never checked, so anyone who reaches the port uses the GPU; a check
    # that refuses the right token; or the server key quoted in the refusal.
    if client_key is None:
        monkeypatch.delenv(defaults.DECIDER_KEY_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(defaults.DECIDER_KEY_VARIABLE, client_key)
    scorer = _FakeScorer({"cats sleep": 1.0})
    server = build_server("127.0.0.1", 0, scorer, _health(), api_key="server-secret")
    with _RunningServer(server) as running:
        client = DeciderClient(
            DeciderSettings(
                base_url=running.base_url,
                retry=RetryPolicy(max_attempts=2, base_delay_sec=0.0, max_delay_sec=0.0),
            )
        )
        try:
            if client_key == "server-secret":
                assert client.score("cats?", ["cats sleep"]) == [1.0]
                return
            with pytest.raises(ServiceError, match="401") as error_info:
                client.score("cats?", ["cats sleep"])
        finally:
            client.close()
    assert "server-secret" not in str(error_info.value)
    assert scorer.calls == []


@pytest.mark.integration
@pytest.mark.parametrize(
    ("overrides", "pattern"),
    [
        ({"revision": "another-revision"}, "revision"),
        ({"fast": False}, r"fast=False.*restart it in fast mode"),
    ],
)
def test_real_client_refuses_another_revision_or_fast_flag(overrides, pattern):
    # Bug caught: accepting a server on another checkpoint revision or in the wrong mode, whose scores
    # silently differ from the pinned benchmark scores.
    server = build_server("127.0.0.1", 0, _FakeScorer(), _health(**overrides))
    with _RunningServer(server) as running:
        client = DeciderClient(
            DeciderSettings(
                base_url=running.base_url,
                retry=RetryPolicy(max_attempts=2, base_delay_sec=0.0, max_delay_sec=0.0),
            )
        )
        try:
            with pytest.raises(ConfigurationError, match=pattern):
                client.check_health()
        finally:
            client.close()


@pytest.mark.integration
def test_health_and_score_answer_503_while_loading_then_serve():
    # Bug caught: reporting ready (200) before the model is warm, so the first client scores against a
    # cold or absent model; or staying at 503 after mark_ready.
    scorer = _FakeScorer({"a passage": 3.0})
    server = build_server("127.0.0.1", 0, scorer=None, health=_health())
    with _RunningServer(server) as running:
        status, body = _request_json(running.base_url, "/health")
        assert status == 503
        assert "still loading" in body["error"]

        status, body = _request_json(running.base_url, "/score", {"query": "q", "passages": ["a passage"]})
        assert status == 503
        assert "still loading" in body["error"]
        assert scorer.calls == []

        server.mark_ready(scorer, _health())
        status, body = _request_json(running.base_url, "/health")
        assert status == 200
        assert body["revision"] == defaults.DECIDER_REVISION


@pytest.mark.integration
@pytest.mark.parametrize(
    ("payload", "pattern"),
    [
        ([], "expected a JSON object"),
        ({}, 'has no "query"'),
        ({"query": 7, "passages": ["a"]}, '"query" must be a string'),
        ({"query": "q"}, 'has no "passages"'),
        ({"query": "q", "passages": "a"}, '"passages" must be a list'),
        ({"query": "q", "passages": []}, '"passages" is empty'),
        ({"query": "q", "passages": ["ok", 7]}, "passage 2 is not a string"),
        ({"query": "q", "passages": ["p"] * 16}, "at most 15 passages"),
    ],
)
def test_bad_score_bodies_are_refused_with_a_named_reason(payload, pattern):
    # Bug caught: accepting a wrongly typed field and crashing in the model (or scoring garbage), or
    # refusing it with one opaque message that does not name the wrong field.
    scorer = _FakeScorer()
    server = build_server("127.0.0.1", 0, scorer, _health())
    with _RunningServer(server) as running:
        status, body = _request_json(running.base_url, "/score", payload)
    assert status == 400
    assert pattern in body["error"]
    assert scorer.calls == []


@pytest.mark.integration
@pytest.mark.parametrize(
    ("method", "path", "headers", "body", "message"),
    [
        ("POST", "/score", [("Transfer-Encoding", "chunked")], b"2\r\n{}\r\n0\r\n\r\n", "Transfer-Encoding"),
        ("GET", "/health", [("Content-Length", "2")], b"{}", "GET requests must not carry a body"),
        ("POST", "/score", [], b"{}", "missing Content-Length"),
        ("POST", "/score", [("Content-Length", "2"), ("Content-Length", "2")], b"{}", "multiple Content-Length"),
        ("POST", "/score", [("Content-Length", "+2")], b"{}", "not a whole number"),
    ],
)
def test_bodies_that_could_desync_the_connection_are_refused_and_it_is_closed(method, path, headers, body, message):
    # Bug caught: leaving an unread chunked, GET or unmeasured body on a kept-alive connection, where it is
    # parsed as the next request instead of being discarded by closing the connection. Two Content-Length
    # headers, or one that int() accepts but other servers read differently ("+2"), are request smuggling.
    server = build_server("127.0.0.1", 0, _FakeScorer(), _health())
    with _RunningServer(server) as running:
        port = int(running.base_url.rsplit(":", 1)[1])
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            connection.putrequest(method, path)
            for name, value in headers:
                connection.putheader(name, value)
            connection.endheaders()
            connection.send(body)
            response = connection.getresponse()
            reply = json.loads(response.read())
        finally:
            connection.close()
    assert response.status == 400
    assert message in reply["error"]
    assert response.getheader("Connection") == "close"


@pytest.mark.integration
def test_a_malformed_request_line_gets_a_json_error_and_a_closed_connection():
    # Bug caught: the standard library's HTML error page (with its Python version) reaching a client that
    # only reads JSON, or the connection staying open after a request that could not be parsed.
    server = build_server("127.0.0.1", 0, _FakeScorer(), _health())
    with _RunningServer(server) as running:
        host, port = running.base_url.removeprefix("http://").rsplit(":", 1)
        with socket.create_connection((host, int(port)), timeout=5) as raw_socket:
            raw_socket.sendall(b"NOT A VALID REQUEST LINE\r\n\r\n")
            response = http.client.HTTPResponse(raw_socket)
            response.begin()
            reply = json.loads(response.read())
    assert response.status == 400
    assert response.getheader("Content-Type") == "application/json"
    assert response.getheader("Connection") == "close"
    assert reply["error"]


@pytest.mark.integration
def test_invalid_json_body_is_refused():
    # Bug caught: an undecodable body reaching the scorer, or a 500 instead of a 400 that names JSON.
    scorer = _FakeScorer()
    server = build_server("127.0.0.1", 0, scorer, _health())
    with _RunningServer(server) as running:
        status, body = _request_raw(running.base_url, "/score", b"{not json")
    assert status == 400
    assert "not valid JSON" in body["error"]
    assert scorer.calls == []


@pytest.mark.integration
def test_oversized_body_is_refused_by_the_byte_limit():
    # Bug caught: reading an unbounded body into memory before refusing it, or accepting a body above
    # DECIDER_SERVER_MAX_BODY_BYTES.
    scorer = _FakeScorer()
    server = build_server("127.0.0.1", 0, scorer, _health(), max_body_bytes=64)
    with _RunningServer(server) as running:
        payload = {"query": "q", "passages": ["x" * 100]}
        status, body = _request_json(running.base_url, "/score", payload)
    assert status == 400
    assert "above the 64 byte limit" in body["error"]
    assert scorer.calls == []


@pytest.mark.integration
def test_unknown_routes_are_refused():
    # Bug caught: answering any path with /health or /score, which masks a wrong base URL in the client.
    server = build_server("127.0.0.1", 0, _FakeScorer(), _health())
    with _RunningServer(server) as running:
        get_status, get_body = _request_json(running.base_url, "/scores")
        post_status, post_body = _request_json(running.base_url, "/health", {"query": "q", "passages": ["a"]})
    assert (get_status, post_status) == (404, 404)
    assert "unknown route" in get_body["error"]
    assert "unknown route" in post_body["error"]


@pytest.mark.integration
def test_gpu_lock_serializes_calls_and_elapsed_excludes_the_lock_wait():
    # Bug caught: two model calls running on the GPU at once (no lock), or elapsed_ms covering the lock
    # wait, so the second of two queued calls reports about twice its model time.
    scorer = _FakeScorer({"a passage": 1.0}, delay_sec=0.5)
    server = build_server("127.0.0.1", 0, scorer, _health())
    with _RunningServer(server) as running:
        payload = {"query": "q", "passages": ["a passage"]}
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(_request_json, running.base_url, "/score", payload) for _call in range(2)]
            results = [future.result(timeout=10) for future in futures]
    assert scorer.max_in_flight == 1
    for status, body in results:
        assert status == 200
        assert body["scores"] == [1.0]
        assert 400 <= body["elapsed_ms"] < 900
