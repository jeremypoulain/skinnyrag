"""Endpoint text to settings: Decider URLs by path, route names, and the model name read from a vLLM embedder."""

import pytest

from fakes import FakeEmbeddingServer
from skinnyrag import defaults
from skinnyrag.clients.cache import CacheSettings
from skinnyrag.clients.decider import DeciderRoute
from skinnyrag.clients.embedding_routes import EmbeddingRoute
from skinnyrag.endpoints import decider_settings_from_text, embedder_settings_from_text
from skinnyrag.errors import ConfigurationError

NVFP4_EMBEDDER = "nvidia/Nemotron-3.5-Embed-8B-NVFP4"


@pytest.mark.parametrize(
    ("text", "route", "base_url"),
    [
        (" OpenRouter ", DeciderRoute.OPENROUTER, None),
        ("http://127.0.0.1:8200/", DeciderRoute.SERVER, "http://127.0.0.1:8200"),
        ("http://127.0.0.1:8300/v1/", DeciderRoute.NEMOTRON, "http://127.0.0.1:8300/v1"),
        ("https://integrate.api.nvidia.com/v1", DeciderRoute.NEMOTRON, "https://integrate.api.nvidia.com/v1"),
    ],
)
def test_decider_text_names_a_route_or_a_server_by_its_url_path(text, route, base_url):
    # Bug caught: 'openrouter' taken as a server URL, a final slash that breaks the request path,
    # or a vLLM /v1 URL sent to the serve-decider route (its /health and /score don't exist there).
    settings = decider_settings_from_text(text)
    assert (settings.route, settings.base_url) == (route, base_url)


@pytest.mark.parametrize(
    ("read_text", "text", "message"),
    [
        (embedder_settings_from_text, "nimm", "unknown embedder 'nimm'"),
        (decider_settings_from_text, "nemotron", "unknown Decider 'nemotron'"),
        (decider_settings_from_text, " ", "unknown Decider ''"),
    ],
)
def test_text_that_is_neither_a_url_nor_a_route_name_is_refused(read_text, text, message):
    # Bug caught: a typo such as 'nimm', or the removed name 'nemotron', taken as a route with no endpoint or as
    # a server address, so the run fails later with a vague connection error.
    with pytest.raises(ValueError, match=message):
        read_text(text)


@pytest.mark.integration
@pytest.mark.parametrize(("served", "benchmark_keys"), [(defaults.VLLM_SERVED_MODEL, True), (NVFP4_EMBEDDER, False)])
def test_a_vllm_url_reads_the_served_model_and_keeps_the_benchmark_cache_keys_for_bf16(served, benchmark_keys):
    # Bug caught: the NVFP4 embedder sent under the BF16 name (vLLM refuses every request), or the BF16 server
    # read by name getting new cache keys, so the cached benchmark vectors are no longer found.
    with FakeEmbeddingServer() as server:
        server.served_models = [served]
        settings = embedder_settings_from_text(server.base_url + "/v1")
    assert settings.route is EmbeddingRoute.VLLM
    assert settings.model == served
    assert settings.uses_benchmark_model is benchmark_keys


@pytest.mark.integration
@pytest.mark.parametrize("cache_only", [False, True])
def test_a_given_model_or_a_cache_only_run_sends_no_model_request(tmp_path, cache_only):
    # Bug caught: a cache-only replay that needs the vLLM server again (it is gone after the rental), or a
    # model name given by the user replaced by the served one.
    with FakeEmbeddingServer() as server:
        server.served_models = [NVFP4_EMBEDDER]
        cache = CacheSettings(tmp_path / "vectors.sqlite3", mode="read_only" if cache_only else "read_write")
        model = None if cache_only else "my-model"
        settings = embedder_settings_from_text(server.base_url, model=model, cache=cache)
        assert server.model_list_requests == 0
    assert settings.model == model


@pytest.mark.integration
def test_a_vllm_server_with_several_models_asks_for_the_model_name():
    # Bug caught: the first listed model taken silently, so vectors are made by a model the user didn't choose.
    with FakeEmbeddingServer() as server:
        server.served_models = ["model-a", "model-b"]
        with pytest.raises(ConfigurationError, match="give the model name, with --embedder-model"):
            embedder_settings_from_text(server.base_url)
