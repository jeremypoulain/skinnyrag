"""Embeddings client: frozen cache namespaces, settings, batching, cache-first reads."""

import hashlib

import numpy as np
import pytest

from fakes import FakeEmbeddingServer
from skinnyrag import defaults
from skinnyrag.clients.cache import CacheSettings, CacheTable, SqliteCache
from skinnyrag.clients.embedding_routes import EmbeddingRoute
from skinnyrag.clients.embeddings import EmbedderSettings, EmbeddingClient, cache_namespace
from skinnyrag.clients.transport import RetryPolicy
from skinnyrag.errors import CacheMissError

DIMENSION = 8


def _settings_for(route: EmbeddingRoute, server: FakeEmbeddingServer, **overrides: object) -> EmbedderSettings:
    """Build settings bound to one fake server, at the fake's dimension."""
    values: dict[str, object] = {
        "route": route,
        "base_url": server.base_url,
        "dimension": DIMENSION,
        "api_key_variable": "",
        "retry": RetryPolicy(max_attempts=2, base_delay_sec=0.0, max_delay_sec=0.0),
    }
    values.update(overrides)
    return EmbedderSettings(**values)  # type: ignore[arg-type]


# --- Payloads: one exact shape per route, as the benchmark runs send them. ---


@pytest.mark.parametrize(
    ("route", "base_url", "role", "expected_hex"),
    [
        (
            EmbeddingRoute.OPENROUTER,
            defaults.OPENROUTER_BASE_URL,
            "query",
            "97dfd9b161b126ca84a697559be3397db3c456266a1654daa65cad95b020860f",
        ),
        (
            EmbeddingRoute.OPENROUTER,
            defaults.OPENROUTER_BASE_URL,
            "passage",
            "5a718bf0472b4947d4b8314092607d4a90647797c49e569b7b13e293541a8f9d",
        ),
        (
            EmbeddingRoute.NIM,
            defaults.NIM_BASE_URL,
            "query",
            "0970a9eac204a207e45bd132b39befc000afae4e1685f440204f6f06484de4cb",
        ),
        (
            EmbeddingRoute.NIM,
            defaults.NIM_BASE_URL,
            "passage",
            "7a767665babbe9957b7931c06681782992a221a6f0d8f8b7e036991bdcab37ab",
        ),
        (
            EmbeddingRoute.DEEPINFRA,
            defaults.DEEPINFRA_BASE_URL,
            "query",
            "4b6f81f7202b31293da26994e15cbb2440d7a08d0527da7ee425dad9771539a5",
        ),
        (
            EmbeddingRoute.DEEPINFRA,
            defaults.DEEPINFRA_BASE_URL,
            "passage",
            "1ec84212c4b5bda660467bd2246fc9ef067651260f6c50d041c6bb97f5c96c1c",
        ),
        (
            EmbeddingRoute.VLLM,
            "http://127.0.0.1:8000/v1",
            "query",
            "7712adcee2f6443d7626080a3c09538193212a81e9dfc5fd2159bfed4cfeeafe",
        ),
        (
            EmbeddingRoute.VLLM,
            "http://127.0.0.1:8000/v1",
            "passage",
            "5dda745098fda79ca418b79e99213a83063a5e9e2df28283ab3453efc043291e",
        ),
    ],
)
def test_cache_namespace_matches_the_benchmark_bytes(route, base_url, role, expected_hex):
    # Bug caught: any field, separator or wrapping change silently orphaning the frozen caches.
    settings = EmbedderSettings(route=route, base_url=base_url)
    assert cache_namespace(settings, base_url, role).hex() == expected_hex


def test_a_non_default_model_or_dimension_gets_its_own_namespace():
    # Bug caught: an experiment model silently reusing benchmark vectors from the shared cache file.
    benchmark = EmbedderSettings(route=EmbeddingRoute.NIM)
    other_model = EmbedderSettings(route=EmbeddingRoute.NIM, model="another/model")
    other_dimension = EmbedderSettings(route=EmbeddingRoute.NIM, dimension=512)
    base = cache_namespace(benchmark, defaults.NIM_BASE_URL, "query")
    assert cache_namespace(other_model, defaults.NIM_BASE_URL, "query") != base
    assert cache_namespace(other_dimension, defaults.NIM_BASE_URL, "query") != base


# --- Settings validation. ---


@pytest.mark.parametrize(
    ("overrides", "pattern"),
    [
        ({"batch_size": 0}, "batch_size"),
        ({"dimension": 0}, "dimension"),
        ({"max_request_bytes": 0}, "max_request_bytes"),
        ({"parallel_requests": 0}, "parallel_requests"),
        ({"requests_per_minute": 0}, "requests_per_minute"),
        ({"timeout_sec": 0.0}, "timeout_sec"),
    ],
)
def test_embedder_settings_refuse_sizes_below_one(overrides, pattern):
    # Bug caught: a zero batch size or timeout surfacing later as a confusing network failure.
    with pytest.raises(ValueError, match=pattern):
        EmbedderSettings(route=EmbeddingRoute.NIM, **overrides)


def test_openrouter_with_another_base_url_gets_its_own_cache_namespace():
    # Bug caught: a proxy mirror of OpenRouter sharing the frozen benchmark cache entries.
    benchmark = EmbedderSettings(route=EmbeddingRoute.OPENROUTER)
    mirror_url = "https://mirror.example/v1"
    mirror = EmbedderSettings(route=EmbeddingRoute.OPENROUTER, base_url=mirror_url)

    default_namespace = cache_namespace(benchmark, defaults.OPENROUTER_BASE_URL, "query")
    assert cache_namespace(mirror, mirror_url, "query") != default_namespace


@pytest.mark.parametrize(
    ("field", "changed_role", "other_role"),
    [
        ("query_instruction", "query", "passage"),
        ("passage_instruction", "passage", "query"),
    ],
)
def test_a_new_instruction_gets_a_new_namespace_for_its_role_only(field, changed_role, other_role):
    # Bug caught: texts embedded with one instruction read back vectors cached with another; or a new query
    # instruction forcing the whole corpus to be embedded again, though the passages did not change.
    first = EmbedderSettings(route=EmbeddingRoute.OPENCODE_GO, **{field: "a: "})  # type: ignore[arg-type]
    second = EmbedderSettings(route=EmbeddingRoute.OPENCODE_GO, **{field: "b: "})  # type: ignore[arg-type]
    url = defaults.OPENCODE_GO_BASE_URL
    assert cache_namespace(first, url, changed_role) != cache_namespace(second, url, changed_role)
    assert cache_namespace(first, url, other_role) == cache_namespace(second, url, other_role)


@pytest.mark.parametrize(
    ("overrides", "pattern"),
    [
        ({"route": EmbeddingRoute.OPENAI_COMPATIBLE, "base_url": "http://127.0.0.1:8080/v1"}, "base_url and model"),
        ({"route": EmbeddingRoute.OPENAI_COMPATIBLE, "model": "m"}, "base_url and model"),
        ({"route": EmbeddingRoute.NIM, "query_instruction": "Instruct: a\nQuery:"}, "own query and passage format"),
        ({"route": EmbeddingRoute.VLLM, "base_url": "http://x/v1", "passage_instruction": "t: "}, "own query and"),
    ],
)
def test_embedder_settings_refuse_a_missing_endpoint_or_a_misplaced_instruction(overrides, pattern):
    # Bug caught: an OpenAI-compatible client with no server or no model, or an instruction silently dropped by a
    # benchmark route that never sends it.
    with pytest.raises(ValueError, match=pattern):
        EmbedderSettings(**overrides)  # type: ignore[arg-type]


def test_vllm_settings_require_a_base_url():
    # Bug caught: building a vLLM client against the NIM default endpoint by accident.
    with pytest.raises(ValueError, match="base_url"):
        EmbedderSettings(route=EmbeddingRoute.VLLM)


@pytest.mark.integration
@pytest.mark.parametrize("route", list(EmbeddingRoute))
def test_client_embeds_each_route_in_one_batched_request(route):
    # Bug caught: one request per text, a wrong path, or a payload the route rejects.
    # The other-model routes also check that the instruction reaches the wire.
    other_model = not route.spec.serves_benchmark_model
    overrides: dict[str, object] = (
        {"model": "test-model", "query_instruction": "Instruct: a\nQuery:"} if other_model else {}
    )
    with FakeEmbeddingServer(dimension=DIMENSION) as server:
        settings = _settings_for(route, server, **overrides)
        client = EmbeddingClient(settings)
        try:
            vectors = client.embed_queries(["first question", "second question"])
        finally:
            client.close()
        assert vectors.shape == (2, DIMENSION)
        assert vectors.dtype == np.float32
        assert len(server.requests) == 1
        assert server.requests[0]["path"] == route.spec.path
        for row, text in enumerate(("first question", "second question")):
            wire_text = text
            if route is EmbeddingRoute.DEEPINFRA:
                wire_text = f"query: {text}"
            if other_model:
                wire_text = f"Instruct: a\nQuery:{text}"
            assert np.allclose(vectors[row], server.vector_for(wire_text), atol=1e-6)


@pytest.mark.integration
def test_each_role_gets_its_own_instruction_on_the_wire():
    # Bug caught: the query instruction sent with the passages or the reverse, so the index and the questions
    # are embedded with the wrong prompts.
    with FakeEmbeddingServer(dimension=DIMENSION) as server:
        settings = _settings_for(
            EmbeddingRoute.OPENAI_COMPATIBLE,
            server,
            model="test-model",
            query_instruction="query: ",
            passage_instruction="title: none | text: ",
        )
        with EmbeddingClient(settings) as client:
            client.embed_queries(["cats"])
            client.embed_passages(["dogs"])

    assert [request["payload"]["input"] for request in server.requests] == [
        ["query: cats"],
        ["title: none | text: dogs"],
    ]


@pytest.mark.integration
def test_vllm_requests_drop_the_v1_suffix_but_the_cache_namespace_keeps_it(tmp_path):
    # Bug caught: posting to /v1/v2/embed, or hashing the stripped URL so the benchmark vLLM cache misses.
    cache = CacheSettings(tmp_path / "embeddings.sqlite3")
    with FakeEmbeddingServer(dimension=DIMENSION) as server:
        settings = _settings_for(EmbeddingRoute.VLLM, server, base_url=f"{server.base_url}/v1", cache=cache)
        client = EmbeddingClient(settings)
        try:
            client.embed_queries(["vllm question"])
        finally:
            client.close()
        assert [request["path"] for request in server.requests] == ["/v2/embed"]
    namespace = cache_namespace(settings, f"{server.base_url}/v1", "query")
    store = SqliteCache(cache, CacheTable.EMBEDDINGS)
    try:
        assert store.get_many([hashlib.sha256(namespace + b"vllm question").digest()])[0] is not None
    finally:
        store.close()


@pytest.mark.integration
def test_client_batches_by_count_and_by_bytes():
    # Bug caught: a batch over the byte budget (real passage texts make oversized bodies), or out-of-order rows.
    with FakeEmbeddingServer(dimension=DIMENSION) as server:
        # One request at a time, so the server sees the batches in order (parallel order is tested below).
        settings = _settings_for(EmbeddingRoute.NIM, server, batch_size=64, max_request_bytes=8, parallel_requests=1)
        client = EmbeddingClient(settings)
        try:
            vectors = client.embed_passages(["aaaa", "bb", "cc", "dd"])
        finally:
            client.close()
        sent = [request["payload"]["input"] for request in server.requests]
        assert sent == [["aaaa", "bb", "cc"], ["dd"]]
        for row, text in enumerate(("aaaa", "bb", "cc", "dd")):
            assert np.allclose(vectors[row], server.vector_for(text), atol=1e-6)


@pytest.mark.integration
def test_client_deduplicates_repeated_texts():
    # Bug caught: sending the same text twice in one call and desynchronising rows.
    with FakeEmbeddingServer(dimension=DIMENSION) as server:
        client = EmbeddingClient(_settings_for(EmbeddingRoute.NIM, server))
        try:
            vectors = client.embed_queries(["same", "same", "other"])
        finally:
            client.close()
        assert server.requests[0]["payload"]["input"] == ["same", "other"]
        assert np.allclose(vectors[0], vectors[1])


@pytest.mark.integration
def test_client_sends_parallel_batches_and_keeps_order_with_shuffled_rows():
    # Bug caught: parallel batches reassembled in completion order, or data rows trusted over indexes.
    with FakeEmbeddingServer(dimension=DIMENSION) as server:
        server.reverse_data = True
        settings = _settings_for(EmbeddingRoute.NIM, server, batch_size=2, parallel_requests=2)
        client = EmbeddingClient(settings)
        try:
            texts = [f"text {index}" for index in range(6)]
            vectors = client.embed_passages(texts)
        finally:
            client.close()
        assert len(server.requests) == 3
        for row, text in enumerate(texts):
            assert np.allclose(vectors[row], server.vector_for(text), atol=1e-6)


@pytest.mark.integration
def test_cache_first_then_cache_only_without_any_network(tmp_path):
    # Bug caught: re-sending cached texts, or cache-only mode opening a connection or demanding a key.
    cache_path = tmp_path / "embeddings.sqlite3"
    cache = CacheSettings(cache_path)
    with FakeEmbeddingServer(dimension=DIMENSION) as server:
        server_url = server.base_url
        client = EmbeddingClient(_settings_for(EmbeddingRoute.NIM, server, cache=cache))
        try:
            first = client.embed_queries(["cached question"])
            assert len(server.requests) == 1
            second = client.embed_queries(["cached question"])
            assert len(server.requests) == 1
            assert np.allclose(first, second)
        finally:
            client.close()
    # The server is stopped now: a read-only client with the same endpoint string (same cache
    # namespace) must answer from the cache alone, opening no connection and reading no key.
    read_only = EmbedderSettings(
        route=EmbeddingRoute.NIM,
        base_url=server_url,
        dimension=DIMENSION,
        cache=CacheSettings(cache_path, mode="read_only"),
    )
    offline = EmbeddingClient(read_only)
    try:
        cached_vectors = offline.embed_queries(["cached question"])
        assert np.allclose(cached_vectors, first)
    finally:
        offline.close()


@pytest.mark.integration
def test_cache_only_miss_raises_without_sending_any_request(tmp_path):
    # Bug caught: cache-only mode spending a paid request on a miss instead of failing fast.
    with FakeEmbeddingServer(dimension=DIMENSION) as server:
        cache = CacheSettings(tmp_path / "empty.sqlite3", mode="read_only")
        client = EmbeddingClient(_settings_for(EmbeddingRoute.NIM, server, cache=cache))
        try:
            with pytest.raises(CacheMissError, match="cache-only"):
                client.embed_queries(["never cached"])
        finally:
            client.close()
        assert server.requests == []


def test_client_refuses_empty_and_oversized_texts_before_sending():
    # Bug caught: sending an empty text, or a text the model must refuse, wasting a request.
    settings = EmbedderSettings(
        route=EmbeddingRoute.VLLM, base_url="http://127.0.0.1:1/v1", dimension=DIMENSION, api_key_variable=""
    )
    client = EmbeddingClient(settings)
    try:
        with pytest.raises(ValueError, match="empty"):
            client.embed_queries(["fine", " "])
        with pytest.raises(ValueError, match="token limit"):
            client.embed_queries(["x" * 40_000])
    finally:
        client.close()


@pytest.mark.integration
def test_a_closed_client_refuses_even_a_cached_text(tmp_path):
    # Bug caught: the cache and the worker pool coming back after close(), so a closed client keeps answering.
    with FakeEmbeddingServer(dimension=DIMENSION) as server:
        settings = _settings_for(EmbeddingRoute.NIM, server, cache=CacheSettings(tmp_path / "embeddings.sqlite3"))
        client = EmbeddingClient(settings)
        client.embed_queries(["cached question"])
        client.close()
        with pytest.raises(ValueError, match="closed"):
            client.embed_queries(["cached question"])
