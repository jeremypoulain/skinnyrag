"""Embeddings through local vLLM, hosted routes (NIM, DeepInfra, OpenRouter, OpenCode Go) or any OpenAI-style server.

A route fixes the **wire protocol**: request path, payload shape, role prefixes and the cache namespace rule.
The request and answer shapes of the routes are in :mod:`skinnyrag.clients.embedding_routes`; this module
holds the settings, the cache keys and the client (batching, cache, retries). The endpoint, model, dimension and
key variable are **defaults** of the route, taken from :mod:`skinnyrag.defaults`, and every one can be
overridden in :class:`EmbedderSettings` to experiment with another model or server.

With the defaults, the cache keys are those of the benchmark runs, so their vectors are found again. With an
overridden model or dimension, both are hashed into the namespace, so vectors of different models never
share a cache entry. The ``opencode_go`` and ``openai_compatible`` routes always hash the model and the dimension,
and each role namespace also hashes the instruction of that role.

How texts are sent:
- the cache is read first, and only the misses are sent;
- misses go in batches of at most ``batch_size`` texts and ``max_request_bytes`` bytes;
- batches run on ``parallel_requests`` workers, each with its own kept-alive connection;
- each finished batch is written to the cache at once, so an interrupted indexing run resumes for free.
"""

import hashlib
import json
import logging
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from types import TracebackType
from typing import Self

import numpy as np

from skinnyrag import defaults
from skinnyrag.clients.cache import CacheSettings, CacheTable, SqliteCache
from skinnyrag.clients.embedding_routes import (
    EmbeddingRoute,
    build_payload,
    check_unit_norm,
    parse_vectors,
    transport_base_url,
)
from skinnyrag.clients.transport import HttpSettings, JsonHttpClient, RetryPolicy, read_api_key
from skinnyrag.errors import CacheMissError, ConfigurationError
from skinnyrag.parallel import map_until_failure
from skinnyrag.types import FloatMatrix, InputRole

__all__ = ["EmbedderSettings", "EmbeddingClient", "EmbeddingStats", "cache_namespace"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class EmbedderSettings:
    r"""Settings of one embedding client. ``None`` means the route default.

    :param route: Wire protocol.
    :param base_url: Endpoint. Required for vLLM.
    :param model: Model name sent to the server. Another model than the default leaves the benchmark
        configuration: its vectors get their own cache namespace.
    :param dimension: Vector length (default 4096). Must match the model, and the index it searches.
    :param api_key_variable: Environment variable of the key.
        ``None`` uses the route default: the route key variable, or no key for vLLM and local servers.
        A variable named here must be set. ``""`` sends no key, for an endpoint that needs none.
    :param batch_size: Most texts per request.
    :param max_request_bytes: Most bytes of text per request, so long passages do not make oversized bodies.
    :param parallel_requests: Requests in flight at once.
    :param timeout_sec: Socket timeout per request.
    :param retry: Retry policy.
    :param cache: Vector cache, or ``None`` for no cache.
    :param requests_per_minute: Most requests started per minute by this client, for a free tier with a rate
        limit (NIM, for example); ``None`` sends without waiting.
    :param query_instruction: Text put in front of each question and requery text, for models that expect one,
        such as ``"Instruct: Given a question, retrieve passages that answer the question\nQuery:"`` for
        Qwen3-Embedding. Only for the ``opencode_go`` and ``openai_compatible`` routes: the four benchmark routes
        have their own format.
    :param passage_instruction: Text put in front of each passage, for models that expect one, such as
        ``"title: none | text: "`` for EmbeddingGemma 2. Same two routes only.
    """

    route: EmbeddingRoute
    base_url: str | None = None
    model: str | None = None
    dimension: int = defaults.EMBEDDING_DIMENSION
    api_key_variable: str | None = None
    batch_size: int = defaults.EMBEDDING_BATCH_SIZE
    max_request_bytes: int = defaults.EMBEDDING_MAX_REQUEST_BYTES
    parallel_requests: int | None = None
    timeout_sec: float = defaults.EMBEDDING_TIMEOUT_SEC
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    cache: CacheSettings | None = None
    requests_per_minute: int | None = None
    query_instruction: str = ""
    passage_instruction: str = ""

    def __post_init__(self) -> None:
        """Refuse a missing URL or model, an instruction on a benchmark route, and sizes below 1."""
        # The route must be one of the four protocols.
        if not isinstance(self.route, EmbeddingRoute):
            raise TypeError(f"route must be an EmbeddingRoute, got {type(self.route).__name__}")

        # The local vLLM route has no default endpoint, so its URL is always required.
        if self.route is EmbeddingRoute.VLLM and not self.base_url:
            raise ValueError(
                "the vllm route needs an explicit base_url: "
                "give the local vLLM server URL, for example EmbedderSettings(route=EmbeddingRoute.VLLM, base_url='http://localhost:8000/v1')"
            )

        # Any OpenAI-compatible server has no default endpoint and no default model.
        if self.route is EmbeddingRoute.OPENAI_COMPATIBLE and not (self.base_url and self.model):
            raise ValueError(
                "the openai_compatible route needs base_url and model: for example "
                "EmbedderSettings(route=EmbeddingRoute.OPENAI_COMPATIBLE, base_url='http://127.0.0.1:8080/v1', "
                "model='Qwen/Qwen3-Embedding-0.6B', dimension=1024)"
            )

        # The four benchmark routes have their own query format, so an instruction there would be ignored.
        if (self.query_instruction or self.passage_instruction) and self.route.spec.serves_benchmark_model:
            raise ValueError(
                f"the {self.route.name.casefold()} route has its own query and passage format: query_instruction and "
                "passage_instruction apply only to the opencode_go and openai_compatible routes"
            )

        # A base URL or model name that is given must not be empty.
        if self.base_url is not None and not self.base_url:
            raise ValueError("base_url must not be empty: give the endpoint URL or leave it None for the route default")
        if self.model is not None and not self.model:
            raise ValueError("model must not be empty: give a model name or leave it None for the route default")

        # Sizes, timeouts and the worker count must allow at least one request to run.
        if type(self.dimension) is not int or self.dimension < 1:
            raise ValueError(f"dimension must be a positive integer, got {self.dimension}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {self.batch_size}")
        if self.max_request_bytes < 1:
            raise ValueError(f"max_request_bytes must be at least 1, got {self.max_request_bytes}")
        if self.parallel_requests is not None and self.parallel_requests < 1:
            raise ValueError(f"parallel_requests must be at least 1 or None, got {self.parallel_requests}")
        if self.timeout_sec <= 0:
            raise ValueError(f"timeout_sec must be positive, got {self.timeout_sec}")
        if self.requests_per_minute is not None and self.requests_per_minute < 1:
            raise ValueError(f"requests_per_minute must be at least 1 or None, got {self.requests_per_minute}")

    @property
    def uses_benchmark_model(self) -> bool:
        """``True`` on a benchmark route with its default model and dimension, so the benchmark cache keys apply."""
        # The routes of other models never use the benchmark cache keys.
        if not self.route.spec.serves_benchmark_model:
            return False

        # A missing model name resolves to the route default in the client.
        model_is_default = self.model is None or self.model == self.route.spec.default_model
        return model_is_default and self.dimension == defaults.EMBEDDING_DIMENSION


def cache_namespace(settings: EmbedderSettings, base_url: str, role: InputRole) -> bytes:
    """Compute the cache namespace of one client and role.

    With the benchmark model, exactly the same bytes as in the benchmark runs: the OpenRouter namespace is
    ``sha256(json.dumps(fields, sort_keys=True))`` over the fields below, with ``base_url`` set to
    ``defaults.OPENROUTER_BASE_URL``; other routes return ``sha256(namespace_tag + openrouter_namespace +
    base_url)``. An OpenRouter client with another endpoint hashes its URL after the namespace too. With
    another model or dimension, ``model`` and ``dimension`` are also hashed in. On the ``opencode_go`` and
    ``openai_compatible`` routes, each role namespace also hashes the instruction of that role, so a new instruction
    never reads vectors made with another one.

    :param settings: Client settings.
    :param base_url: Endpoint actually used.
    :param role: ``"query"`` or ``"passage"``.
    :return: 32-byte namespace. A cache key is ``sha256(namespace + text)``.
    """
    # Start with the document fields hashed into the benchmark OpenRouter cache keys.
    fields: dict[str, object] = {
        "model_id": defaults.EMBEDDING_MODEL_ID,
        "checkpoint_revision": "api-alias",
        "dimension": defaults.EMBEDDING_DIMENSION,
        "normalize": True,
        "metric": defaults.INDEX_METRIC,
        "document_template": "{content}",
        "title_policy": "first_h1_else_none",
        "doc_max_tokens": defaults.EMBEDDING_MAX_TOKENS,
        "truncate_dim": None,
        "backend": "hosted",
        "provider": "openrouter_nemotron",
        "served_model": defaults.OPENROUTER_SERVED_MODEL,
    }

    # The query role hashes the query fields instead of the document fields.
    if role == "query":
        del fields["document_template"]
        del fields["title_policy"]
        del fields["doc_max_tokens"]
        fields["query_template"] = "{query}"
        fields["query_max_tokens"] = defaults.EMBEDDING_MAX_TOKENS

    # Another model or dimension gets its own namespace, so its vectors never mix with benchmark vectors.
    if not settings.uses_benchmark_model:
        fields["model"] = settings.model or settings.route.spec.default_model
        fields["dimension"] = settings.dimension

    # On the other-model routes, the vectors of a role depend on the instruction put in front of its texts.
    if not settings.route.spec.serves_benchmark_model:
        if role == "query":
            fields["query_instruction"] = settings.query_instruction
        else:
            fields["passage_instruction"] = settings.passage_instruction

    # Set the common request-format fields hashed for every role and model.
    fields["request_format"] = "openrouter_nemotron"
    fields["base_url"] = defaults.OPENROUTER_BASE_URL
    fields["route_provider"] = "nvidia"
    fields["input_type"] = role

    # Hash the fields with sorted keys, exactly the same bytes as in the benchmark runs, then wrap per route.
    openrouter_namespace = hashlib.sha256(json.dumps(fields, sort_keys=True).encode("utf-8")).digest()
    namespace_tag = settings.route.spec.namespace_tag
    if namespace_tag is None:
        if base_url == defaults.OPENROUTER_BASE_URL:
            return openrouter_namespace
        return hashlib.sha256(openrouter_namespace + base_url.encode("utf-8")).digest()
    return hashlib.sha256(namespace_tag + openrouter_namespace + base_url.encode("utf-8")).digest()


@dataclass(frozen=True, slots=True)
class EmbeddingStats:
    """Counters of one embedding client since it was created.

    :param cache_hits: Texts found in the cache, so not sent.
    :param requests: HTTP requests sent (one per batch).
    :param texts: Texts asked for, cached or not.
    """

    cache_hits: int
    requests: int
    texts: int

    def __post_init__(self) -> None:
        """Refuse negative counters."""
        if any(type(count) is not int or count < 0 for count in (self.cache_hits, self.requests, self.texts)):
            raise ValueError("embedding stats counters must be non-negative integers")


def _split_batches(texts: Sequence[str], batch_size: int, max_request_bytes: int) -> list[list[str]]:
    """Split texts into batches of at most ``batch_size`` texts and ``max_request_bytes`` bytes.

    :param texts: Texts to send, in order.
    :param batch_size: Most texts per batch.
    :param max_request_bytes: Most UTF-8 bytes of text per batch; one long text still goes alone.
    :return: Batches in input order.
    """
    # Grow one batch until the next text would pass the count or the byte budget.
    batches: list[list[str]] = []
    current: list[str] = []
    current_bytes = 0
    for text in texts:
        text_bytes = len(text.encode("utf-8"))
        if current and (len(current) >= batch_size or current_bytes + text_bytes > max_request_bytes):
            batches.append(current)
            current = []
            current_bytes = 0
        current.append(text)
        current_bytes += text_bytes
    if current:
        batches.append(current)
    return batches


@dataclass(frozen=True, slots=True)
class _BatchJob:
    """One batch of cache misses to send: the client, route data and texts it needs.

    :param http: HTTP client bound to the route endpoint.
    :param route: Wire protocol of the batch.
    :param model: Model name sent in the payload.
    :param dimension: Vector length expected in the answer.
    :param texts: Batch texts, in order.
    :param role: Embedding role of the batch.
    :param cache: Vector cache to write, or ``None``.
    :param namespace: Cache namespace of this client and role.
    :param instruction: Text put in front of each text of this role, or ``""``.
    """

    http: JsonHttpClient
    route: EmbeddingRoute
    model: str
    dimension: int
    texts: tuple[str, ...]
    role: InputRole
    cache: SqliteCache | None
    namespace: bytes
    instruction: str


def _embed_batch(job: _BatchJob) -> FloatMatrix:
    """Send one batch of cache misses in one request, store its vectors, and return them.

    :param job: Everything the batch needs, as one record for the worker pool.
    :return: One vector per text, in input order.
    """
    # Build the route payload (patching the NIM dimension here), send it, and parse the vectors in order.
    payload = build_payload(job.route, job.model, job.texts, job.role, job.instruction)
    if job.route is EmbeddingRoute.NIM and job.dimension != defaults.EMBEDDING_DIMENSION:
        payload["dimensions"] = job.dimension
    response = job.http.post(job.route.spec.path, payload)
    vectors = parse_vectors(job.route, response, len(job.texts), job.dimension)

    # Store this finished batch at once, so an interrupted run resumes from the cache.
    if job.cache is not None and not job.cache.read_only:
        items = [
            (
                hashlib.sha256(job.namespace + text.encode("utf-8")).digest(),
                vectors[row_index].astype("<f4", copy=False).tobytes(),
            )
            for row_index, text in enumerate(job.texts)
        ]
        job.cache.put_many(items)
    return vectors


def _check_embedding_texts(texts: Sequence[str], prefix_bytes: int = 0) -> None:
    """Refuse empty texts and texts too long to fit the model token limit, by a UTF-8 byte bound.

    :param texts: Texts about to be embedded.
    :param prefix_bytes: UTF-8 bytes of the query instruction sent in front of each text.
    :raises TypeError: A text is not a string.
    :raises ValueError: A text is empty, or longer than the byte bound for the token limit.
    """
    # Every token takes at least one byte of UTF-8, so the byte count bounds the token count.
    special_token_margin = 16
    byte_budget = defaults.EMBEDDING_MAX_TOKENS - special_token_margin - prefix_bytes
    for text in texts:
        if not isinstance(text, str):
            raise TypeError(f"embedding texts must be strings, got {type(text).__name__}")
        if not text.strip():
            raise ValueError("embedding text is empty: give a non-empty question or passage text")
        if len(text.encode("utf-8")) > byte_budget:
            raise ValueError("embedding text may exceed the model token limit: shorten the passage or question")


class EmbeddingClient:
    """Embedding client for one route. Implements :class:`~skinnyrag.types.Embedder`.

    Built once per :class:`~skinnyrag.chain.SkinnyRAG` and reused for every question. The two cache
    namespaces (query and passage) are computed once here. The worker pool starts on first use.
    """

    def __init__(self, settings: EmbedderSettings, *, http: JsonHttpClient | None = None) -> None:
        """Resolve the defaults, read the API key, and prepare the HTTP client and cache.

        :param settings: Client settings.
        :param http: HTTP client to use instead of building one from ``HttpSettings``; tests pass a client
            bound to a fake server.
        :raises ConfigurationError: The key variable is named but unset.
        """
        # Keep the settings and start open, with no worker pool; the pool is created on first parallel use.
        self._settings = settings
        self._executor: ThreadPoolExecutor | None = None
        self._state_lock = threading.Lock()
        self._closed = False

        # Resolve the endpoint, model and worker count actually used, from the settings or route defaults.
        spec = settings.route.spec
        base_url: str | None = settings.base_url or spec.default_base_url
        if base_url is None and http is not None:
            candidate = getattr(getattr(http, "_settings", None), "base_url", None)
            if isinstance(candidate, str):
                base_url = candidate
        if base_url is None:
            raise ConfigurationError(
                "no embedding endpoint: give EmbedderSettings.base_url, for example the local vLLM URL"
            )
        self._model = settings.model or spec.default_model
        self._parallel_requests = (
            settings.parallel_requests if settings.parallel_requests is not None else spec.default_parallel_requests
        )

        # Prepare the HTTP client and read the API key now, unless the caller owns the client.
        self._owns_http = http is None
        if http is None:
            if settings.api_key_variable == "":
                key_variable: str | None = None
            elif settings.api_key_variable is None:
                key_variable = spec.default_key_variable
            else:
                key_variable = settings.api_key_variable
            built_http = JsonHttpClient(
                HttpSettings(
                    base_url=transport_base_url(settings.route, base_url),
                    route=f"embeddings/{settings.route.name.casefold()}",
                    timeout_sec=settings.timeout_sec,
                    retry=settings.retry,
                    pool_size=self._parallel_requests,
                    requests_per_minute=settings.requests_per_minute,
                ),
                api_key=(
                    None
                    if settings.cache is not None and settings.cache.mode == "read_only"
                    else read_api_key(key_variable)
                ),
            )
            http = built_http
        self._http = http

        # Prepare the cache (one kept connection, opened lazily) and both role namespaces, computed once.
        self._cache = SqliteCache(settings.cache, CacheTable.EMBEDDINGS) if settings.cache is not None else None
        self._namespaces: dict[InputRole, bytes] = {
            "query": cache_namespace(settings, base_url, "query"),
            "passage": cache_namespace(settings, base_url, "passage"),
        }

        # Counters returned by stats(); SkinnyRAG.embed_ahead reports their change over one call.
        self._stats: dict[str, int] = {"cache_hits": 0, "requests": 0, "texts": 0}

    @property
    def dimension(self) -> int:
        """Vector length."""
        return self._settings.dimension

    @property
    def has_cache(self) -> bool:
        """Whether this client writes or reads a vector cache, which ``embed_ahead`` can fill."""
        return self._settings.cache is not None

    def stats(self) -> EmbeddingStats:
        """Return the counters since this client was created: cache hits, HTTP requests and texts asked for."""
        with self._state_lock:
            return EmbeddingStats(
                cache_hits=self._stats["cache_hits"], requests=self._stats["requests"], texts=self._stats["texts"]
            )

    def embed_queries(self, texts: Sequence[str]) -> FloatMatrix:
        """Embed questions or requery texts in the query role; the 3 requery texts go in one request.

        :param texts: Texts to embed, in order.
        :return: One vector per text, in input order.
        :raises CacheMissError: Cache-only mode and a text is not cached.
        :raises ValueError: A text is empty or longer than the model limit, or the client is closed.
        """
        return self._embed(texts, "query")

    def embed_passages(self, texts: Sequence[str]) -> FloatMatrix:
        """Embed passages in the passage role, in parallel batches, writing each batch to the cache.

        :param texts: Texts to embed, in order.
        :return: One vector per text, in input order.
        :raises CacheMissError: Cache-only mode and a text is not cached.
        :raises ValueError: A text is empty or longer than the model limit, or the client is closed.
        """
        return self._embed(texts, "passage")

    def _instruction(self, role: InputRole) -> str:
        """Return the instruction put in front of the texts of one role, or ``""``."""
        if role == "query":
            return self._settings.query_instruction
        return self._settings.passage_instruction

    def _get_executor(self) -> ThreadPoolExecutor:
        """Create the worker pool on first parallel use.

        :return: The shared executor, shut down by :meth:`close`.
        """
        with self._state_lock:
            if self._closed:
                raise ValueError("this EmbeddingClient is closed: create a new one to embed again")
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=self._parallel_requests, thread_name_prefix="skinnyrag-embed"
                )
            return self._executor

    def _decode_cached_vector(self, stored: bytes | str) -> FloatMatrix:
        """Decode and check one cached little-endian float32 vector.

        :param stored: Value read from the embeddings cache table.
        :return: One vector as a one-row matrix view copied into a writable array.
        :raises ValueError: The stored bytes are not one finite vector of the configured dimension.
        """
        # Decode the packed bytes; a text value or a wrong length is a corrupt cache entry.
        if not isinstance(stored, (bytes, bytearray)):
            raise ValueError("invalid embedding cache entry: expected packed float32 bytes")
        if len(stored) != self._settings.dimension * 4:
            raise ValueError(
                f"invalid embedding cache entry: {len(stored)} bytes for dimension "
                f"{self._settings.dimension}; delete this cache entry and embed the text again"
            )
        vector = np.array(np.frombuffer(stored, dtype="<f4"), dtype=np.float32)

        # Check the values are finite and, at the benchmark dimension, form a unit vector.
        if not bool(np.all(np.isfinite(vector))):
            raise ValueError("embedding cache entry has NaN or infinite values: delete it and embed again")
        norm = float(np.sqrt(np.dot(vector.astype(np.float64), vector.astype(np.float64))))
        check_unit_norm(
            np.array([[norm]], dtype=np.float64),
            self._settings.dimension,
            "embedding cache entry is not a unit vector: delete it and embed again",
        )
        return vector.reshape(1, self._settings.dimension)

    def _read_cache(self, unique_keys: list[bytes]) -> tuple[dict[bytes, FloatMatrix], set[bytes]]:
        """Read every unique key from the cache, decoding the hits.

        :param unique_keys: Cache keys in first-appearance order.
        :return: Decoded vectors by key, and the subset of keys that were hits.
        """
        # No cache configured means no hits and every text is a miss.
        vectors_by_key: dict[bytes, FloatMatrix] = {}
        hit_keys: set[bytes] = set()
        if self._cache is None:
            return vectors_by_key, hit_keys

        # Read and decode every cache hit, key by key.
        stored_values = self._cache.get_many(unique_keys)
        for key, stored in zip(unique_keys, stored_values, strict=True):
            if stored is not None:
                vectors_by_key[key] = self._decode_cached_vector(stored)
                hit_keys.add(key)
        return vectors_by_key, hit_keys

    def _fetch_misses(
        self,
        miss_texts: list[str],
        role: InputRole,
        namespace: bytes,
        keys: Sequence[bytes],
        hit_keys: set[bytes],
    ) -> FloatMatrix:
        """Send cache misses in batched requests, in parallel batches when configured.

        :param miss_texts: Unique miss texts, in first-appearance order.
        :param role: Embedding role of the misses.
        :param namespace: Cache namespace of this client and role.
        :param keys: Cache key per input text, for the debug log.
        :param hit_keys: Keys already served from the cache, for the debug log.
        :return: One fetched vector per miss text, in input order.
        """
        # Split the misses by count and bytes, count the requests, and log the batch plan.
        batches = _split_batches(miss_texts, self._settings.batch_size, self._settings.max_request_bytes)
        with self._state_lock:
            self._stats["requests"] += len(batches)
        logger.debug(
            "embeddings/%s %s: %s texts, %s cache hits, %s batches",
            self._settings.route.name.casefold(),
            role,
            len(keys),
            sum(1 for key in keys if key in hit_keys),
            len(batches),
        )

        # Build one job record per batch, carrying the client, route data, namespace and cache.
        jobs = [
            _BatchJob(
                http=self._http,
                route=self._settings.route,
                model=self._model,
                dimension=self._settings.dimension,
                texts=tuple(batch),
                role=role,
                cache=self._cache,
                namespace=namespace,
                instruction=self._instruction(role),
            )
            for batch in batches
        ]

        # Run the batches in parallel when asked, then stack their rows in batch order.
        if self._parallel_requests > 1 and len(jobs) > 1:
            batch_results = map_until_failure(self._get_executor(), _embed_batch, jobs)
        else:
            batch_results = [_embed_batch(job) for job in jobs]
        if not batch_results:
            return np.empty((0, self._settings.dimension), dtype=np.float32)
        return np.ascontiguousarray(np.vstack(batch_results), dtype=np.float32)

    def _embed(self, texts: Sequence[str], role: InputRole) -> FloatMatrix:
        """Embed texts in one role: cache first, then batched requests for the misses only.

        :param texts: Texts to embed, in order; duplicates share one cache entry and one request row.
        :param role: ``"query"`` or ``"passage"``.
        :return: One vector per text, in input order, as one float32 array.
        """
        # A closed client refuses every call, even one the cache could answer.
        if self._closed:
            raise ValueError("this EmbeddingClient is closed: create a new one to embed again")

        # An empty batch needs no cache lookup and no request.
        if len(texts) == 0:
            return np.empty((0, self._settings.dimension), dtype=np.float32)

        # Refuse empty texts and texts too long to fit the model token limit, by a byte bound.
        _check_embedding_texts(texts, len(self._instruction(role).encode("utf-8")))

        # Compute one cache key per text, keeping first-appearance order for the unique keys.
        namespace = self._namespaces[role]
        keys = [hashlib.sha256(namespace + text.encode("utf-8")).digest() for text in texts]
        unique_keys = list(dict.fromkeys(keys))
        text_by_key: dict[bytes, str] = {}
        for key, text in zip(keys, texts, strict=True):
            text_by_key.setdefault(key, text)

        # Look every unique key up in the cache before sending anything.
        vectors_by_key, hit_keys = self._read_cache(unique_keys)

        # Send only the misses, in batches of batch_size texts and max_request_bytes bytes.
        miss_keys = [key for key in unique_keys if key not in vectors_by_key]
        if miss_keys:
            if self._cache is not None and self._cache.read_only:
                raise CacheMissError(
                    f"embedding cache miss in cache-only mode: {len(miss_keys)} text(s) are not cached "
                    f"for route {self._settings.route.name.casefold()} in role {role}: "
                    "run once without cache-only mode to fill the cache"
                )
            miss_texts = [text_by_key[key] for key in miss_keys]
            fetched = self._fetch_misses(miss_texts, role, namespace, keys, hit_keys)
            for miss_key, row_index in zip(miss_keys, range(len(miss_keys)), strict=True):
                vectors_by_key[miss_key] = fetched[row_index : row_index + 1]

        # Assemble the result in input order into one preallocated float32 array.
        result = np.empty((len(texts), self._settings.dimension), dtype=np.float32)
        for row_index, key in enumerate(keys):
            result[row_index] = vectors_by_key[key][0]
        with self._state_lock:
            self._stats["texts"] += len(texts)
            self._stats["cache_hits"] += sum(1 for key in keys if key in hit_keys)
        return np.ascontiguousarray(result, dtype=np.float32)

    def close(self) -> None:
        """Stop the worker pool and close the connections and the cache. Later calls raise ``ValueError``."""
        # Mark the client closed, then stop workers first, so no batch is writing to the cache while it closes.
        with self._state_lock:
            self._closed = True
            executor = self._executor
            self._executor = None
        try:
            if executor is not None:
                executor.shutdown(wait=True)
        finally:
            with ExitStack() as stack:
                if self._owns_http:
                    stack.callback(self._http.close)
                if self._cache is not None:
                    stack.callback(self._cache.close)

    def __enter__(self) -> Self:
        """Return the client itself."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the client."""
        self.close()
