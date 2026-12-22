"""Decider scoring server: ``GET /health`` and ``POST /score`` for the pinned Decider checkpoint.

The server binds to 127.0.0.1 by default, so reach it through an SSH tunnel. It needs the ``[server]`` extra
and a CUDA GPU. It answers 503 while the model loads, so the client retry policy can wait for it.

``POST /score`` takes ``{"query": str, "passages": [str]}`` and returns ``{"scores": [float],
"elapsed_ms": float}``. This module holds the HTTP side: endpoints, key check and request checks. The model
behind it (loading, warmup and scoring) is in :mod:`skinnyrag.server.model`; the HTTP side sees it only through
the :class:`DeciderScorer` protocol.
"""

import hmac
import json
import logging
import threading
import time
from collections.abc import Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Protocol

from skinnyrag import defaults
from skinnyrag.clients.transport import read_api_key
from skinnyrag.errors import GpuMemoryError
from skinnyrag.server.model import GPU_MEMORY_MESSAGE, load_decider_model

__all__ = [
    "DeciderScorer",
    "DeciderServer",
    "build_server",
    "health_payload",
    "serve_decider",
]

logger = logging.getLogger(__name__)

_LOADING_MESSAGE = "the Decider model is still loading: try again in a moment"


class DeciderScorer(Protocol):
    """Scores the passages of one question. The HTTP layer depends only on this protocol."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Return one score per passage, in input order. Higher means more relevant."""
        ...


def health_payload(*, revision: str, fast: bool, fp8: bool, device: str) -> dict[str, object]:
    """Build the ``/health`` body: the identity fields the client checks, plus the fields of the benchmark server.

    :param revision: Checkpoint revision the server loaded.
    :param fast: Whether the packed fast path is in use.
    :param fp8: Whether the fast path runs its matrix products in FP8 (``--fp8``). Not a field of the benchmark
        server: it is added so a client can tell an FP8 server apart, as FP8 changes some scores.
    :param device: Name of the CUDA device.
    :return: The JSON body of ``GET /health``, in the order of the benchmark server.
    """
    return {
        "device": device,
        "model_id": defaults.DECIDER_MODEL_ID,
        "revision": revision,
        "mode": defaults.DECIDER_MODE,
        "context": True,
        "fast": bool(fast),
        "fp8": bool(fp8),
        "score": "noul logit margin true-false",
        "prompt": "context",
    }


def _validate_score_payload(payload: object) -> tuple[str, list[str]] | str:  # noqa: PLR0911 - one return per refusal
    """Check one decoded ``/score`` body, returning the query and passages or the refusal message.

    :param payload: Decoded JSON body.
    :return: The ``(query, passages)`` pair when valid, else a message that says what is wrong.
    """
    # The body must be one JSON object with both fields.
    if not isinstance(payload, dict):
        return 'expected a JSON object {"query": str, "passages": [str]}'
    if "query" not in payload:
        return 'the request body has no "query": send {"query": "...", "passages": [...]}'
    query = payload["query"]
    if not isinstance(query, str):
        return f'"query" must be a string, got {type(query).__name__}: send {{"query": "...", "passages": [...]}}'
    if "passages" not in payload:
        return 'the request body has no "passages": send {"query": "...", "passages": [...]}'
    passages = payload["passages"]
    if not isinstance(passages, list):
        return f'"passages" must be a list of strings, got {type(passages).__name__}'
    if not passages:
        return '"passages" is empty: send at least one passage'
    if len(passages) > defaults.DECIDER_INPUTS:
        return f'"passages" has {len(passages)} entries: send at most {defaults.DECIDER_INPUTS} passages in one request'

    # Every passage must be a string; name the first one that is not, by its 1-based number.
    for number, passage in enumerate(passages, 1):
        if not isinstance(passage, str):
            return f"passage {number} is not a string, got {type(passage).__name__}: every passage must be text"
    return query, list(passages)


def _count_score(server: "DeciderServer", gpu_sec: float) -> None:
    """Add one scored request to the server totals and log the GPU occupancy every 100 requests.

    :param server: The server being counted; the counters are only touched while the GPU lock is held.
    :param gpu_sec: Time of this one model call, in seconds (the lock wait is not included).
    """
    # Count occupancy from the first scored request, not from the model load.
    if server.served_requests == 0:
        server.count_started_at = time.perf_counter() - gpu_sec
    server.served_requests += 1
    server.gpu_sec += gpu_sec
    if server.served_requests % 100 == 0:
        elapsed_sec = time.perf_counter() - server.count_started_at
        logger.info(
            "requests=%s gpu_ms_mean=%.0f gpu_busy=%.0f%%",
            server.served_requests,
            server.gpu_sec / server.served_requests * 1000,
            server.gpu_sec / elapsed_sec * 100 if elapsed_sec else 0.0,
        )


class DeciderServer(ThreadingHTTPServer):
    """HTTP server that owns the scorer, the ``/health`` identity, and the one GPU lock.

    Until :meth:`mark_ready` is called, the server reports 503: ``/health`` and ``/score`` both refuse
    while the model loads.
    """

    def __init__(
        self,
        server_address: tuple[str, int],
        scorer: DeciderScorer | None,
        health: Mapping[str, object],
        *,
        max_body_bytes: int = defaults.DECIDER_SERVER_MAX_BODY_BYTES,
        api_key: str | None = None,
    ) -> None:
        """Bind the server; it is ready only when a scorer is given.

        :param server_address: ``(host, port)`` to bind; port 0 picks a free port.
        :param scorer: Scorer to serve, or ``None`` while the model loads.
        :param health: JSON body returned by ``GET /health`` once ready.
        :param max_body_bytes: Largest ``/score`` body accepted, in bytes.
        :param api_key: Bearer token every request must carry, or ``None`` to accept requests without one.
        :raises ValueError: The host is empty, the port is out of range, or the body limit is not positive.
        """
        # Refuse a bind that cannot work before opening any socket.
        host, port = server_address
        if not host:
            raise ValueError("the Decider server host is empty: give a host such as 127.0.0.1")
        if not 0 <= port <= 65535:
            raise ValueError(f"the Decider server port {port} is out of range: give a port between 0 and 65535")
        if max_body_bytes < 1:
            raise ValueError(f"max_body_bytes must be positive, got {max_body_bytes}")

        # Bind, then keep the scorer, health body and lock the handler reads.
        super().__init__(server_address, _DeciderHandler)
        self.scorer = scorer
        self.health: dict[str, object] = dict(health)
        self.max_body_bytes = max_body_bytes
        self._expected_authorization = f"Bearer {api_key}".encode() if api_key else None
        self.ready = scorer is not None
        self.gpu_lock = threading.Lock()
        self.served_requests = 0
        self.gpu_sec = 0.0
        self.count_started_at = time.perf_counter()

    def is_authorized(self, authorization: str | None) -> bool:
        """Tell whether a request carries the expected bearer token; always true when the server has no key.

        :param authorization: The ``Authorization`` header of the request, or ``None``.
        :return: Whether the request may be answered.
        """
        if self._expected_authorization is None:
            return True
        # A constant-time comparison, so the answer time does not reveal how much of the token matched.
        return hmac.compare_digest((authorization or "").encode(), self._expected_authorization)

    def mark_ready(self, scorer: DeciderScorer, health: Mapping[str, object]) -> None:
        """Publish the loaded scorer and its ``/health`` identity, in this order.

        :param scorer: The warmed-up scorer to serve.
        :param health: JSON body returned by ``GET /health`` from now on.
        """
        # Scorer and health are stored before the ready flag, so a ready answer always has both.
        self.scorer = scorer
        self.health = dict(health)
        self.ready = True

    def handle_error(self, request: object, client_address: object) -> None:
        """Log a broken connection at debug level instead of printing a traceback.

        :param request: The failed request socket.
        :param client_address: Address of the client.
        """
        logger.debug("Decider server connection from %s failed", client_address, exc_info=True)


class _DeciderHandler(BaseHTTPRequestHandler):
    """Answer ``GET /health`` and ``POST /score``."""

    # Keep connections open: the client reuses one per run through the tunnel.
    protocol_version = "HTTP/1.1"
    # The version of a request line that cannot be parsed. With the default, HTTP/0.9, Python 3.11 and 3.12 send
    # the error without a status line or headers.
    default_request_version = "HTTP/1.1"
    # Headers and body leave in two writes; with Nagle's algorithm and delayed ACKs each reply waited
    # about 40 ms in the benchmark runs. Disabling it keeps the reply time a network round trip.
    disable_nagle_algorithm = True
    # A slow client cannot hold a worker thread forever while sending headers or a body.
    timeout = 60.0
    server: DeciderServer

    def version_string(self) -> str:
        """Return only the server name, not the Python version."""
        return "skinnyrag"

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        """Return a JSON error for protocol errors instead of the default HTML page."""
        reason = message or self.responses.get(code, ("error", ""))[0]
        self._reply(code, {"error": reason}, close_connection=True)

    def _reply(self, status: int, body: Mapping[str, object], *, close_connection: bool = False) -> None:
        """Write one JSON response.

        :param status: HTTP status code.
        :param body: JSON object to send.
        :param close_connection: Close after this reply, for a refusal that leaves the request body unread.
        """
        # Encode the body once, then send the headers and the body.
        data = json.dumps(body, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if close_connection:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(data)

    def _has_get_body(self) -> bool:
        """Return whether a GET carries a body that would otherwise stay unread on the connection."""
        lengths = self.headers.get_all("Content-Length")
        if self.headers.get("Transfer-Encoding") is not None:
            return True
        return lengths is not None and lengths != ["0"]

    def _refuse_unauthorized(self) -> bool:
        """Reply 401 and close the connection when the request lacks the server's bearer token.

        :return: Whether the request was refused.
        """
        if self.server.is_authorized(self.headers.get("Authorization")):
            return False
        # The body stays unread, so the connection is closed; the message never quotes a token.
        self._reply(
            401,
            {"error": f"missing or wrong bearer token: set {defaults.DECIDER_KEY_VARIABLE} to the server key"},
            close_connection=True,
        )
        return True

    def do_GET(self) -> None:
        """Return the checkpoint identity, or 503 while the model loads."""
        if self._refuse_unauthorized():
            return
        if self._has_get_body():
            self._reply(400, {"error": "GET requests must not carry a body"}, close_connection=True)
            return
        if self.path != "/health":
            self._reply(404, {"error": "unknown route"})
            return
        if not self.server.ready:
            self._reply(503, {"error": _LOADING_MESSAGE})
            return
        self._reply(200, dict(self.server.health))

    def do_POST(self) -> None:
        """Score the passages of one question, one request at a time on the GPU."""
        if self._refuse_unauthorized():
            return
        if self.path != "/score":
            # The body stays unread, so this connection cannot be reused for the next request.
            self._reply(404, {"error": "unknown route"}, close_connection=True)
            return

        # Read and check the request body before touching the GPU.
        request_data = self._read_score_request()
        if request_data is None:
            return
        query, passages = request_data

        # Refuse scoring while the model loads, so the client retries instead of failing.
        scorer = self.server.scorer
        if not self.server.ready or scorer is None:
            self._reply(503, {"error": _LOADING_MESSAGE})
            return

        # Score under the one GPU lock so sharing runs cannot mix on the GPU. The reported time covers
        # only this model call, not the wait for the lock.
        try:
            with self.server.gpu_lock:
                started = time.perf_counter()
                scores = scorer.score(query, passages)
                elapsed_ms = (time.perf_counter() - started) * 1000
                _count_score(self.server, elapsed_ms / 1000)
        except GpuMemoryError:
            # 503 is the status the client retries, so a short memory peak costs a retry, not the run.
            logger.warning("%s", GPU_MEMORY_MESSAGE)
            self._reply(503, {"error": GPU_MEMORY_MESSAGE})
            return
        except Exception:
            # The HTTP boundary turns any unexpected model failure into a JSON 500 instead of a dropped socket.
            logger.exception("the Decider model failed to score a request")
            self._reply(500, {"error": "the Decider model failed to score the passages: check the server log"})
            return
        self._reply(200, {"scores": scores, "elapsed_ms": elapsed_ms})

    def _read_score_request(self) -> tuple[str, list[str]] | None:  # noqa: PLR0911 - one return per refusal
        """Read and check the ``/score`` body, replying with the refusal itself when it is bad.

        :return: The ``(query, passages)`` pair, or ``None`` when a refusal was already sent.
        """
        # Refuse transfer encodings and ambiguous Content-Length headers: either can desync the connection.
        if self.headers.get("Transfer-Encoding") is not None:
            self._reply(
                400,
                {"error": "Transfer-Encoding is not supported: send Content-Length and a JSON body"},
                close_connection=True,
            )
            return None
        lengths = self.headers.get_all("Content-Length")
        if not lengths:
            self._reply(
                400,
                {"error": 'missing Content-Length: send a JSON body with {"query": "...", "passages": [...]}'},
                close_connection=True,
            )
            return None
        if len(lengths) != 1:
            self._reply(400, {"error": "multiple Content-Length headers are not allowed"}, close_connection=True)
            return None
        length_text = lengths[0].strip()
        if not length_text.isdigit() or len(length_text) > 12:
            self._reply(
                400,
                {"error": f'Content-Length "{lengths[0]}" is not a whole number: send the JSON body length'},
                close_connection=True,
            )
            return None
        length = int(length_text)
        if length < 1:
            self._reply(400, {"error": 'missing request body: send {"query": "...", "passages": [...]}'})
            return None
        if length > self.server.max_body_bytes:
            self._reply(
                400,
                {
                    "error": (
                        f"request body is {length} bytes, above the {self.server.max_body_bytes} byte limit: "
                        "send fewer or shorter passages"
                    )
                },
                close_connection=True,
            )
            return None

        # Decode the JSON body, then check its fields with messages that name the wrong field.
        try:
            payload: object = json.loads(self.rfile.read(length))
        except (UnicodeDecodeError, ValueError):
            self._reply(400, {"error": 'the request body is not valid JSON: send {"query": "...", "passages": [...]}'})
            return None
        validated = _validate_score_payload(payload)
        if isinstance(validated, str):
            self._reply(400, {"error": validated})
            return None
        return validated

    def log_message(self, format: str, *args: object) -> None:
        """Silence the per-request access log; the occupancy lines replace it."""
        return


def build_server(
    host: str,
    port: int,
    scorer: DeciderScorer | None = None,
    health: Mapping[str, object] | None = None,
    *,
    max_body_bytes: int = defaults.DECIDER_SERVER_MAX_BODY_BYTES,
    api_key: str | None = None,
) -> DeciderServer:
    """Bind a Decider server without loading a model.

    :param host: Interface to bind, for example ``"127.0.0.1"``.
    :param port: TCP port; 0 picks a free port.
    :param scorer: Scorer to serve, or ``None`` to start in the loading state (503).
    :param health: ``/health`` body; ``None`` uses the pinned identity with ``DECIDER_FAST``.
    :param max_body_bytes: Largest ``/score`` body accepted, in bytes.
    :param api_key: Bearer token every request must carry, or ``None`` for none.
    :return: A bound server, ready when a scorer was given, still loading when not.
    """
    # The default health body is the pinned identity, until a loaded model replaces it.
    health_body = (
        dict(health)
        if health is not None
        else health_payload(revision=defaults.DECIDER_REVISION, fast=defaults.DECIDER_FAST, fp8=False, device="unknown")
    )
    return DeciderServer((host, port), scorer, health_body, max_body_bytes=max_body_bytes, api_key=api_key)


def serve_decider(
    host: str = defaults.DECIDER_SERVER_HOST,
    port: int = defaults.DECIDER_SERVER_PORT,
    *,
    fast: bool = defaults.DECIDER_FAST,
    fp8: bool = False,
    checkpoint_path: Path | None = None,
    revision: str = defaults.DECIDER_REVISION,
) -> None:
    """Serve the Decider on one host and port until stopped with Ctrl-C.

    The server listens and answers 503 while the model loads and warms up. Once warm, ``/health`` reports
    the loaded checkpoint and ``/score`` scores requests. When ``SKINNYRAG_DECIDER_API_KEY`` is set, every
    request must carry it as a bearer token, the same variable the client sends.

    :param host: Interface to bind (default: 127.0.0.1, reachable through an SSH tunnel).
    :param port: TCP port (default: 8200).
    :param fast: Use the packed fast path. ``False`` uses the reference path.
    :param fp8: Use FP8 matmuls in the fast path (needs an Ada or newer GPU).
    :param checkpoint_path: Local checkpoint folder, or ``None`` to load the pinned revision from Hugging Face.
    :param revision: Checkpoint revision to load and to report in ``/health``.
    :raises ImportError: An optional package is missing; the message names the extra to install.
    :raises ValueError: A setting is invalid (see :func:`load_decider_model`).
    """
    # Read the optional key, and warn when the server is reachable from other machines without one.
    api_key = read_api_key(defaults.DECIDER_KEY_VARIABLE, required=False)
    if api_key is None and host not in {"127.0.0.1", "localhost", "::1"}:
        logger.warning(
            "the Decider server listens on %s with no key: anyone who can reach it can use the GPU; "
            "set %s, or bind to 127.0.0.1 and use an SSH tunnel",
            host,
            defaults.DECIDER_KEY_VARIABLE,
        )

    # Listen first, so a client that starts now gets 503 and retries instead of a refused connection.
    server = build_server(host, port, api_key=api_key)
    thread = threading.Thread(target=server.serve_forever, name="skinnyrag-decider-http", daemon=True)
    thread.start()
    try:
        # Load and warm the model while the server above already answers /health with 503.
        logger.info("loading Decider %s at revision %s", defaults.DECIDER_MODEL_ID, revision)
        model = load_decider_model(checkpoint_path, revision=revision, fast=fast, fp8=fp8)
        server.mark_ready(model, health_payload(revision=revision, fast=fast, fp8=fp8, device=model.device_name))
    except BaseException:
        # A model that fails to load must not leave a 503 server behind.
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        raise

    # Report the real bound port (port 0 picked one), then wait here until stopped.
    bound_host, bound_port = server.server_address[:2]
    logger.info("serving Decider on http://%s:%s (fast=%s, fp8=%s)", bound_host, bound_port, fast, fp8)
    try:
        while thread.is_alive():
            thread.join(timeout=0.5)
    except KeyboardInterrupt:
        logger.info("stopping the Decider server")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
