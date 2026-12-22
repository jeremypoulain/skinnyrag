"""Local fakes for tests: embedding and Decider HTTP servers on 127.0.0.1, plus in-memory protocol fakes.

The embedding fake answers all four route payload shapes (vLLM ``/v2/embed`` and the three
``/embeddings`` routes) with deterministic unit vectors derived from a text hash, so a text
always gets the same vector. With ``bag_of_words=True`` it instead counts the words of the
text, so texts that share words have similar vectors. It records every request, and can be
told to fail, to answer with a daily-quota 429, to gzip bodies, or to return ``data`` rows
in reverse index order.
"""

import gzip
import hashlib
import json
import math
import os
import re
import threading
import time
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Self
from urllib.parse import urlparse

import numpy as np
import pytest

from skinnyrag import defaults
from skinnyrag.clients.embeddings import EmbeddingStats
from skinnyrag.errors import StoreError
from skinnyrag.indexing.chunking import ChunkingSettings
from skinnyrag.retrieval.store import IndexManifest, MilvusStore
from skinnyrag.types import FloatMatrix, GeneratedText, Passage, SearchHit, TokenUsage

_WORD_PATTERN = re.compile(r"[a-z0-9]+")


def fake_vector(text: str, dimension: int) -> np.ndarray:
    """Return one deterministic unit vector for a text.

    :param text: Text to turn into a vector.
    :param dimension: Vector length.
    :return: Unit float32 vector derived from one seeded generator per text.
    """
    # Seed one generator from the text hash, so the same text always gets the same vector.
    seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")
    generator = np.random.default_rng(seed)

    # Draw the vector and scale it to unit length.
    vector = generator.standard_normal(dimension)
    norm = float(np.sqrt(np.dot(vector, vector)))
    return (vector / norm).astype(np.float32)


def bag_of_words_vector(text: str, dimension: int) -> np.ndarray:
    """Return a unit vector that counts the words of a text.

    Each lower-cased word adds one to a slot chosen by a hash of the word.
    Texts that share words then have similar vectors.

    :param text: Text to turn into a vector.
    :param dimension: Number of slots in the vector.
    :return: Unit float32 vector, or a zero vector when the text has no word.
    """
    # Put each word in the slot its hash chooses, counted as many times as the word appears.
    counts = np.zeros(dimension, dtype=np.float64)
    for word in _WORD_PATTERN.findall(text.casefold()):
        slot = int.from_bytes(hashlib.sha256(word.encode("utf-8")).digest()[:8], "little") % dimension
        counts[slot] += 1.0

    # Scale the counts to unit length, so cosine search compares word mixes and not text lengths alone.
    norm = float(np.sqrt(np.dot(counts, counts)))
    if norm == 0.0:
        return counts.astype(np.float32)
    return (counts / norm).astype(np.float32)


def pinned_tokenizer_path() -> Path | None:
    """Return the pinned tokenizer file when it is present, or ``None`` when it is not.

    :return: The tokenizer file from the environment variable, the Hugging Face cache, or ``None``.
    """
    # A path given in the environment wins when it names an existing file.
    environment_path = os.environ.get(defaults.TOKENIZER_PATH_VARIABLE)
    if environment_path and Path(environment_path).is_file():
        return Path(environment_path)

    # Otherwise look in each Hugging Face cache root, in the order the chunker searches them.
    hub_roots: list[Path] = []
    hub_cache = os.environ.get("HF_HUB_CACHE")
    if hub_cache:
        hub_roots.append(Path(hub_cache))
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        hub_roots.append(Path(hf_home) / "hub")
    hub_roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    repository_folder = f"models--{defaults.CHUNK_TOKENIZER_REPO.replace('/', '--')}"
    for hub_root in hub_roots:
        candidate = hub_root / repository_folder / "snapshots" / defaults.CHUNK_TOKENIZER_REVISION / "tokenizer.json"
        if candidate.is_file():
            return candidate
    return None


def sha256_hex(data: bytes) -> str:
    """Return the SHA-256 of some bytes, in hex."""
    return hashlib.sha256(data).hexdigest()


def read_json_lines(path: Path) -> list[dict]:
    """Read one JSON object per non-blank line of a file."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def chunking_settings(
    max_tokens: int = defaults.CHUNK_MAX_TOKENS, overlap_tokens: int = defaults.CHUNK_OVERLAP_TOKENS
) -> ChunkingSettings:
    """Build chunking settings on the real tokenizer, skipping the test when the file is absent."""
    tokenizer_path = pinned_tokenizer_path()
    if tokenizer_path is None:
        pytest.skip(f"pinned tokenizer.json not found (set {defaults.TOKENIZER_PATH_VARIABLE} or download it)")
    return ChunkingSettings(max_tokens=max_tokens, overlap_tokens=overlap_tokens, tokenizer_path=tokenizer_path)


def write_six_passage_index(
    index_dir: Path, embedding_server: "FakeEmbeddingServer", dimension: int = 8, *, route: str = "nim"
) -> None:
    """Write a Milvus Lite index of six toy passages, embedded with the fake server's own vectors.

    :param index_dir: Index folder to create.
    :param embedding_server: Fake server whose vectors the passages get.
    :param dimension: Vector length of the fake server.
    :param route: Route name written to the manifest.
    """
    # Build the six toy passages, their fake-server vectors and the manifest.
    passages = [
        Passage(
            passage_id=f"p{index:02d}",
            text=f"Passage {index} about topic {index} cats",
            source_id="doc.md",
            source_version="1",
            start=0,
            end=10,
        )
        for index in range(6)
    ]
    vectors = np.vstack([embedding_server.vector_for(passage.text) for passage in passages])
    manifest = IndexManifest(
        format_version=1,
        embedding_model="test-model",
        embedding_route=route,
        dimension=dimension,
        chunk_max_tokens=384,
        chunk_overlap_tokens=64,
        passage_count=len(passages),
        skinnyrag_version="0.0.1",
    )

    # Create the index, add the passages, and finish it.
    with MilvusStore.create(index_dir, manifest) as store:
        store.add(passages, vectors)
        store.finish()


def overlap_scores(question: str, passages: list[str]) -> list[float]:
    """Score passages by shared words with the question; deterministic and easy to reason about.

    :param question: Question text.
    :param passages: Passage texts in order.
    :return: One score per passage: its number of distinct shared words.
    """
    # Collect the distinct words of the question once.
    question_words = set(_WORD_PATTERN.findall(question.casefold()))

    # Count the distinct words each passage shares with the question.
    scores: list[float] = []
    for passage in passages:
        passage_words = set(_WORD_PATTERN.findall(passage.casefold()))
        scores.append(float(len(question_words & passage_words)))
    return scores


class _BaseHandler(BaseHTTPRequestHandler):
    """Shared HTTP plumbing for the fake servers: JSON in, JSON out, silent, keep-alive."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        """Silence the default request logging."""
        return

    def _read_json(self) -> dict:
        """Read and decode the JSON request body.

        :return: The decoded JSON object, or an empty dict for an empty body.
        """
        # Read the announced number of bytes, then decode them as one JSON object.
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return {}
        decoded = json.loads(raw.decode("utf-8"))
        return decoded if isinstance(decoded, dict) else {}

    def _send_json(
        self, status: int, payload: dict, *, gzip_body: bool = False, extra_headers: dict | None = None
    ) -> None:
        """Send one JSON response with an explicit content length, so the connection stays open.

        :param status: HTTP status code.
        :param payload: JSON object to send.
        :param gzip_body: Gzip-compress the body and say so in a header.
        :param extra_headers: Additional response headers.
        """
        # Encode the payload (gzipping when asked), attach the headers, then send with a content length.
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if gzip_body:
            body = gzip.compress(body)
            headers["Content-Encoding"] = "gzip"
            # Damage the gzip body when a test asks for it (embedding server only).
            damage = getattr(self.server.fake, "gzip_damage", None)  # type: ignore[attr-defined]
            if damage == "truncated":
                body = body[: len(body) // 2]
            elif damage == "corrupt":
                body = body[:10] + b"\xff" * (len(body) - 10)
        if extra_headers:
            headers.update(extra_headers)
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _EmbeddingHandler(_BaseHandler):
    """Answer embedding requests for all four routes from the owning fake server's state."""

    def do_GET(self) -> None:
        """Answer ``GET /v1/models`` as vLLM does, with the served model names; any other path is 404."""
        server = self.server.fake  # type: ignore[attr-defined]
        if urlparse(self.path).path != "/v1/models":
            self._send_json(404, {"error": "not found"})
            return
        with server.lock:
            server.model_list_requests += 1
        self._send_json(200, {"object": "list", "data": [{"id": name} for name in server.served_models]})

    def do_POST(self) -> None:
        """Handle one embedding request, applying any programmed failure first."""
        # Record the request, then apply any programmed redirect, daily-quota or failure answer.
        server: FakeEmbeddingServer = self.server.fake  # type: ignore[attr-defined]
        path = urlparse(self.path).path
        payload = self._read_json()
        with server.lock:
            server.requests.append(
                {
                    "path": path,
                    "payload": payload,
                    "client_port": self.client_address[1],
                    "authorization": self.headers.get("Authorization"),
                }
            )
            if server.redirect_next:
                server.redirect_next = False
                self.send_response(302)
                self.send_header("Location", "/elsewhere")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if server.quota_next:
                server.quota_next = False
                self._send_json(
                    429,
                    {"error": {"message": "free-models-per-day quota exhausted"}},
                    gzip_body=server.gzip_responses,
                )
                return
            if server.fail_next > 0:
                server.fail_next -= 1
                self._send_json(
                    server.fail_status,
                    server.fail_body,
                    extra_headers={"Retry-After": "0"},
                    gzip_body=server.gzip_responses,
                )
                return

        # vLLM route: answer embeddings.float for the text parts of each input.
        if path.endswith("/v2/embed"):
            texts = [
                part["text"]
                for item in payload.get("inputs", [])
                for part in item.get("content", [])
                if part.get("type") == "text"
            ]
            vectors = [server.vector_for(str(text)).tolist() for text in texts]
            self._send_json(200, {"embeddings": {"float": vectors}}, gzip_body=server.gzip_responses)
            return

        # The other routes: answer data rows ordered by index, reversed when the test asked for it.
        if path.endswith("/embeddings"):
            texts = [str(text) for text in payload.get("input", [])]
            data = [{"index": index, "embedding": server.vector_for(text).tolist()} for index, text in enumerate(texts)]
            if server.reverse_data:
                data.reverse()
            self._send_json(200, {"data": data}, gzip_body=server.gzip_responses)
            return
        self._send_json(404, {"error": "unknown path"})


def _openrouter_decisions(payload: dict, overrides: dict[str, object]) -> dict:
    """Answer an OpenRouter ``/decisions`` request with ``p = sigmoid(overlap score)`` per passage.

    The question and passages are read back from the benchmark state text. The answers are written in reverse
    key order, so a client that reads them by position instead of by key gets the wrong scores.

    :param payload: Decoded request body.
    :param overrides: Answers to put in place of the computed ones, keyed ``p1`` to ``pN``.
    :return: The JSON answer body.
    """
    # Read the question and the numbered passages back from the state text.
    state = str(payload.get("state", ""))
    header, _, passage_block = state.partition("\n\nPassages:\n")
    question = header.removeprefix("Question: ")
    passages = [re.sub(r"^\[\d+\] ", "", part) for part in passage_block.split("\n\n")] if passage_block else []

    # Turn each overlap score into a probability, then apply the programmed overrides.
    answers: dict[str, object] = {}
    scores = overlap_scores(question, passages)
    for number in range(len(scores), 0, -1):
        answers[f"p{number}"] = {"type": "noul", "noul": 1.0 / (1.0 + math.exp(-scores[number - 1]))}
    answers.update(overrides)
    return {"model": f"{payload.get('model')}-snapshot", "answers": answers}


class _DeciderHandler(_BaseHandler):
    """Answer ``GET /health``, ``GET /models``, ``POST /score``, ``POST /decisions`` and ``POST /systemone``."""

    def do_GET(self) -> None:
        """Answer one ``/health`` or ``/models`` request from the configured identity fields."""
        # Count the health request, then answer it with the configured identity fields.
        server: FakeDeciderServer = self.server.fake  # type: ignore[attr-defined]
        if urlparse(self.path).path.endswith("/health"):
            with server.lock:
                server.health_requests += 1
            time.sleep(server.delay_sec)
            health = {
                "model_id": defaults.DECIDER_MODEL_ID,
                "revision": defaults.DECIDER_REVISION,
                "mode": defaults.DECIDER_MODE,
                "context": True,
                "fast": server.fast,
                "device": "fake-gpu",
            }
            health.update(server.health_overrides)
            self._send_json(200, health)
            return

        # The Nemotron route asks /models which model names the server serves.
        if urlparse(self.path).path.endswith("/models"):
            with server.lock:
                server.health_requests += 1
            self._send_json(200, {"object": "list", "data": [{"id": name} for name in server.served_models]})
            return

        # Any other path is unknown to this fake.
        self._send_json(404, {"error": "unknown path"})

    def do_POST(self) -> None:
        """Score one question's passages by word overlap, recording the call."""
        server: FakeDeciderServer = self.server.fake  # type: ignore[attr-defined]
        payload = self._read_json()
        with server.lock:
            server.requests.append(payload)
            server.authorization_headers.append(self.headers.get("Authorization"))
            server.in_flight += 1
            server.max_in_flight = max(server.max_in_flight, server.in_flight)
        try:
            self._answer_post(server, payload)
        finally:
            with server.lock:
                server.in_flight -= 1

    def _answer_post(self, server: "FakeDeciderServer", payload: dict) -> None:
        """Answer one /score or /decisions request after the programmed delay."""
        time.sleep(server.delay_sec)
        path = urlparse(self.path).path
        if path.endswith(("/decisions", "/systemone")):
            self._send_json(200, _openrouter_decisions(payload, server.decision_overrides))
            return
        if not path.endswith("/score"):
            self._send_json(404, {"error": "unknown path"})
            return

        # Score the passages by word overlap, then apply any programmed count change.
        passages = [str(text) for text in payload.get("passages", [])]
        scores = overlap_scores(str(payload.get("query", "")), passages)
        if server.score_count_delta < 0:
            scores = scores[: server.score_count_delta]
        elif server.score_count_delta > 0:
            scores = scores + [0.0] * server.score_count_delta
        self._send_json(200, {"scores": scores})


class FakeEmbeddingServer:
    """Fake embedding server for every route, on 127.0.0.1 with a random port."""

    def __init__(self, dimension: int = 8, *, bag_of_words: bool = False) -> None:
        """Start listening; vectors have the given dimension.

        :param dimension: Vector length.
        :param bag_of_words: Count the words of each text when true; hash each text to a random
            unit vector when false (the default, kept unchanged for the other tests).
        """
        # Start with no programmed failure and no recorded request.
        self.dimension = dimension
        self.bag_of_words = bag_of_words
        self.requests: list[dict] = []
        self.lock = threading.Lock()
        self.fail_next = 0
        self.fail_status = 503
        self.fail_body: object = {"error": "unavailable"}
        self.quota_next = False
        self.redirect_next = False
        self.gzip_responses = False
        self.gzip_damage: str | None = None  # "truncated" or "corrupt": damage every gzip body sent
        self.reverse_data = False
        self.served_models = [defaults.VLLM_SERVED_MODEL]
        self.model_list_requests = 0

        # Bind the HTTP server on a random port and start serving in a thread.
        self._http_server = ThreadingHTTPServer(("127.0.0.1", 0), _EmbeddingHandler)
        self._http_server.fake = self  # type: ignore[attr-defined]
        self._thread = threading.Thread(target=self._http_server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        """HTTP base URL of this server, without a trailing slash."""
        host, port = self._http_server.server_address[:2]
        return f"http://{host}:{port}"

    def vector_for(self, text: str) -> np.ndarray:
        """Return the vector this server gives for one wire text.

        :param text: Text exactly as sent in a payload (prefixes included on DeepInfra).
        :return: Word-count vector in bag-of-words mode, else the deterministic hash vector.
            In bag-of-words mode, prefix words such as DeepInfra's ``query:`` count like any word.
        """
        if self.bag_of_words:
            return bag_of_words_vector(text, self.dimension)
        return fake_vector(text, self.dimension)

    def close(self) -> None:
        """Stop listening and join the serving thread."""
        self._http_server.shutdown()
        self._http_server.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> Self:
        """Return the server itself."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Close the server."""
        self.close()


class FakeDeciderServer:
    """Fake Decider server on 127.0.0.1 with a random port.

    It answers the three routes: ``/health`` and ``/score`` (Decider server), ``/decisions`` (OpenRouter), and
    ``/models`` and ``/systemone`` (Nemotron Decision, same answer shape as OpenRouter).
    """

    def __init__(self, *, fast: bool = True) -> None:
        """Start listening, reporting the given ``fast`` value in /health."""
        # Start with the given fast value, no health overrides, and no recorded request.
        self.fast = fast
        self.health_overrides: dict[str, object] = {}
        self.score_count_delta = 0
        self.decision_overrides: dict[str, object] = {}
        self.served_models: list[str] = [defaults.NEMOTRON_DECISION_MODEL]
        self.requests: list[dict] = []
        self.authorization_headers: list[str | None] = []
        self.health_requests = 0
        self.delay_sec = 0.0
        self.in_flight = 0
        self.max_in_flight = 0
        self.lock = threading.Lock()

        # Bind the HTTP server on a random port and start serving in a thread.
        self._http_server = ThreadingHTTPServer(("127.0.0.1", 0), _DeciderHandler)
        self._http_server.fake = self  # type: ignore[attr-defined]
        self._thread = threading.Thread(target=self._http_server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        """HTTP base URL of this server, without a trailing slash."""
        host, port = self._http_server.server_address[:2]
        return f"http://{host}:{port}"

    def close(self) -> None:
        """Stop listening and join the serving thread."""
        self._http_server.shutdown()
        self._http_server.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> Self:
        """Return the server itself."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Close the server."""
        self.close()


class _ChatHandler(_BaseHandler):
    """Answer ``POST /chat/completions`` from the owning fake chat server's state."""

    def do_POST(self) -> None:
        """Handle one chat request, applying any programmed failure first, then a controlled answer."""
        # Record the request, then apply any programmed redirect, daily-quota or failure answer.
        server: FakeChatServer = self.server.fake  # type: ignore[attr-defined]
        path = urlparse(self.path).path
        payload = self._read_json()
        with server.lock:
            server.requests.append(payload)
            server.authorization_headers.append(self.headers.get("Authorization"))
            server.session_headers.append(self.headers.get("x-opencode-session"))
            if server.redirect_next:
                server.redirect_next = False
                self.send_response(302)
                self.send_header("Location", "/elsewhere")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if server.quota_next:
                server.quota_next = False
                self._send_json(429, {"error": {"message": "free-models-per-day quota exhausted"}})
                return
            if server.fail_next > 0:
                server.fail_next -= 1
                self._send_json(
                    server.fail_status, {"error": "unavailable"}, extra_headers={"Retry-After": server.retry_after}
                )
                return

        # Only /chat/completions is served; anything else is unknown to this fake.
        if not path.endswith("/chat/completions"):
            self._send_json(404, {"error": "unknown path"})
            return

        # Build the OpenAI-style answer from the configured fields; reasoning is reported apart, never as content.
        message: dict[str, object] = {"role": "assistant"}
        if server.reasoning_text is not None:
            message["reasoning"] = server.reasoning_text
        message["content"] = server.answer_text if server.raw_content is None else server.raw_content
        usage: dict[str, object] = {"prompt_tokens": server.input_tokens, "completion_tokens": server.output_tokens}
        if server.reasoning_tokens is not None:
            usage["completion_tokens_details"] = {"reasoning_tokens": server.reasoning_tokens}
        if server.cost_usd is not None:
            usage["cost"] = server.cost_usd
        body: dict[str, object] = {
            "id": "chatcmpl-test",
            "choices": [{"index": 0, "message": message, "finish_reason": server.finish_reason}],
            "usage": usage,
        }
        if server.served_model is not None:
            body["model"] = server.served_model
        if server.served_provider is not None:
            body["provider"] = server.served_provider
        self._send_json(200, body)


class FakeChatServer:
    """Fake chat server on 127.0.0.1 with a random port, answering ``POST /chat/completions``."""

    def __init__(self) -> None:
        """Start listening with a default non-empty answer and no programmed failure."""
        self.requests: list[dict] = []
        self.authorization_headers: list[str | None] = []
        self.session_headers: list[str | None] = []
        self.lock = threading.Lock()
        self.fail_next = 0
        self.fail_status = 503
        self.retry_after = "0"
        self.quota_next = False
        self.redirect_next = False
        self.answer_text = "The answer."
        self.raw_content: object | None = None
        self.reasoning_text: str | None = None
        self.finish_reason = "stop"
        self.input_tokens = 10
        self.output_tokens = 3
        self.reasoning_tokens: int | None = None
        self.cost_usd: float | None = None
        self.served_model: str | None = "test-chat-model"
        self.served_provider: str | None = None

        # Bind the HTTP server on a random port and start serving in a thread.
        self._http_server = ThreadingHTTPServer(("127.0.0.1", 0), _ChatHandler)
        self._http_server.fake = self  # type: ignore[attr-defined]
        self._thread = threading.Thread(target=self._http_server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        """HTTP base URL of this server, without a trailing slash."""
        host, port = self._http_server.server_address[:2]
        return f"http://{host}:{port}"

    def close(self) -> None:
        """Stop listening and join the serving thread."""
        self._http_server.shutdown()
        self._http_server.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> Self:
        """Return the server itself."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Close the server."""
        self.close()


class FakeStore:
    """In-memory VectorStore: cosine search with the benchmark tie-break (-similarity, passage_id)."""

    def __init__(self, dimension: int = 8) -> None:
        """Start empty, with vectors of the given dimension."""
        self.dimension = dimension
        self._passages: dict[str, Passage] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self.search_calls = 0
        self.passage_calls: list[list[str]] = []

    def add(self, passage: Passage, vector: np.ndarray | None = None) -> None:
        """Store one passage and its vector (a deterministic text vector by default).

        :param passage: Passage to store.
        :param vector: Its vector, or ``None`` to derive one from its text with the fake hash.
        """
        self._passages[passage.passage_id] = passage
        self._vectors[passage.passage_id] = (
            fake_vector(passage.text, self.dimension) if vector is None else np.asarray(vector, dtype=np.float32)
        )

    def search(self, vectors: FloatMatrix, limit: int) -> list[list[SearchHit]]:
        """Return cosine hits per row, sorted by ``(-similarity, passage_id)``.

        :param vectors: Query matrix, one row per search.
        :param limit: Hits per row.
        :return: One hit list per row.
        """
        # Count the call, refuse empty input, then compute cosine similarities for every stored passage.
        self.search_calls += 1
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] == 0:
            return []
        passage_ids = list(self._passages)
        if not passage_ids:
            return [[] for _ in range(matrix.shape[0])]
        stored = np.vstack([self._vectors[passage_id] for passage_id in passage_ids])
        stored_norms = np.sqrt(np.sum(stored.astype(np.float64) ** 2, axis=1))
        query_norms = np.sqrt(np.sum(matrix.astype(np.float64) ** 2, axis=1))
        similarities = (matrix.astype(np.float64) @ stored.astype(np.float64).T) / np.maximum(
            np.outer(query_norms, stored_norms), 1e-30
        )

        # Sort each row by (-similarity, passage_id) and keep only the requested limit.
        results: list[list[SearchHit]] = []
        for row in similarities:
            hits = [
                SearchHit(passage_id=passage_id, similarity=float(row[index]))
                for index, passage_id in enumerate(passage_ids)
            ]
            hits.sort(key=lambda hit: (-hit.similarity, hit.passage_id))
            results.append(hits[:limit])
        return results

    def passages(self, passage_ids: list[str]) -> list[Passage]:
        """Return passages in the order of ``passage_ids``.

        :param passage_ids: Identifiers to read.
        :return: Passages in input order.
        :raises StoreError: An identifier is unknown.
        """
        # Record the call, then look the identifiers up in input order.
        self.passage_calls.append(list(passage_ids))
        found: list[Passage] = []
        for passage_id in passage_ids:
            passage = self._passages.get(passage_id)
            if passage is None:
                raise StoreError(f"passage {passage_id!r} is not in the fake store")
            found.append(passage)
        return found


class FakeEmbedder:
    """Protocol embedder with deterministic per-text vectors and optional fixed vectors."""

    def __init__(
        self,
        dimension: int = 8,
        *,
        vectors_by_text: dict[str, np.ndarray] | None = None,
        has_cache: bool = False,
    ) -> None:
        """Start counting calls; fixed vectors win over the deterministic hash vector.

        :param dimension: Vector length.
        :param vectors_by_text: Exact vectors for specific texts (questions, passages, requeries).
        :param has_cache: Whether this fake advertises a cache, for ``embed_ahead`` checks.
        """
        # Store fixed vectors by text, then start with empty counters and no recorded calls.
        self._dimension = dimension
        self._vectors_by_text = {
            text: np.asarray(vector, dtype=np.float32) for text, vector in (vectors_by_text or {}).items()
        }
        self.has_cache = has_cache
        self._stats: dict[str, int] = {"cache_hits": 0, "requests": 0, "texts": 0}
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    @property
    def dimension(self) -> int:
        """Vector length."""
        return self._dimension

    def stats(self) -> EmbeddingStats:
        """Return the call counters, like ``EmbeddingClient.stats``."""
        return EmbeddingStats(**self._stats)

    def vector_for(self, text: str) -> np.ndarray:
        """Return the vector this embedder gives for one text.

        :param text: Text to embed.
        :return: Its fixed vector when registered, else the deterministic hash vector.
        """
        fixed = self._vectors_by_text.get(text)
        return fake_vector(text, self._dimension) if fixed is None else fixed.copy()

    def _embed(self, texts: list[str], role: str) -> FloatMatrix:
        """Embed texts in one role, recording the call and its counters.

        :param texts: Texts to embed.
        :param role: ``"query"`` or ``"passage"``.
        :return: One vector per text, in input order.
        """
        # Record the call and its counters, then return one vector per text.
        self.calls.append((role, tuple(texts)))
        if texts:
            self._stats["requests"] += 1
            self._stats["texts"] += len(texts)
            return np.ascontiguousarray(np.vstack([self.vector_for(text) for text in texts]), dtype=np.float32)
        return np.empty((0, self._dimension), dtype=np.float32)

    def embed_queries(self, texts: list[str]) -> FloatMatrix:
        """Embed texts in the query role.

        :param texts: Query or requery texts.
        :return: One vector per text.
        """
        return self._embed(list(texts), "query")

    def embed_passages(self, texts: list[str]) -> FloatMatrix:
        """Embed texts in the passage role.

        :param texts: Passage texts.
        :return: One vector per text.
        """
        return self._embed(list(texts), "passage")


class FakeDecider:
    """Protocol Decider: word-overlap scores by default, fixed scores by passage text when given."""

    def __init__(self, score_by_text: dict[str, float] | None = None) -> None:
        """Start recording calls; texts in ``score_by_text`` get their fixed score.

        :param score_by_text: Fixed score per passage text.
        """
        self._score_by_text = dict(score_by_text or {})
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def score(self, question: str, passages: list[str]) -> list[float]:
        """Return one score per passage, in input order.

        :param question: Question text.
        :param passages: Passage texts in pool order.
        :return: Scores, fixed where registered and overlap-based elsewhere.
        """
        # Record the call, then score by overlap with fixed scores where registered.
        self.calls.append((question, tuple(passages)))
        overlap = overlap_scores(question, list(passages))
        return [self._score_by_text.get(text, overlap[index]) for index, text in enumerate(passages)]


class FakeGenerator:
    """Protocol Generator: returns a fixed :class:`GeneratedText`, recording each call."""

    def __init__(
        self,
        *,
        text: str = "The answer.",
        finish_reason: str = "stop",
        usage: TokenUsage | None = None,
        cited_passages: tuple[int, ...] = (),
        citation_error: bool = False,
    ) -> None:
        """Start recording calls; every call returns the configured answer.

        :param text: Answer text.
        :param finish_reason: Provider finish reason.
        :param usage: Token usage, or a default of 10 input and 3 output tokens.
        :param cited_passages: Positions of the cited passages in the list given to :meth:`generate`.
        :param citation_error: Citation error flag returned with the answer.
        """
        self.text = text
        self.provider = "openrouter"
        self.model = "test-model"
        self.finish_reason = finish_reason
        self.usage = usage if usage is not None else TokenUsage(10, 3)
        self.cited_passages = cited_passages
        self.citation_error = citation_error
        self.calls: list[tuple[str, tuple[Passage, ...]]] = []

    def generate(self, question: str, passages: Sequence[Passage]) -> GeneratedText:
        """Return the configured answer, recording the question and the passages given.

        :param question: Question text.
        :param passages: Passages in rank order.
        :return: The configured generated text.
        """
        self.calls.append((question, tuple(passages)))
        return GeneratedText(
            text=self.text,
            provider=self.provider,
            model=self.model,
            usage=self.usage,
            finish_reason=self.finish_reason,
            cited_passages=self.cited_passages,
            citation_error=self.citation_error,
        )
