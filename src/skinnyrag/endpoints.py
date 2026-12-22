"""Turn the endpoint a user gives (a URL or a route name) into embedder and Decider settings.

The Python API (``SkinnyRAG.open``, ``SkinnyRAG.build``) and the CLI both use these functions, so a URL means the
same thing everywhere:

- **Embedder.** A URL is a local vLLM server. When no model name is given, the model is the one the server
  serves, read once from ``GET /v1/models``. A route name (``vllm``, ``nim``, ``deepinfra``, ``openrouter``,
  ``opencode_go``) uses that route's default endpoint. ``openai_compatible`` needs an endpoint and a model name.
- **Decider.** A URL whose path ends with ``/v1`` is an OpenAI-style server of Nemotron 3.5 Decision (vLLM or
  NIM): the Nemotron route of the NVFP4 setup. Any other URL is a ``skinnyrag serve-decider`` server, which has
  no ``/v1`` path. The name ``openrouter`` selects the free Decider hosted on OpenRouter.
"""

import logging
from collections.abc import Mapping
from urllib.parse import urlsplit

from skinnyrag import defaults
from skinnyrag.clients.cache import CacheSettings
from skinnyrag.clients.decider import DeciderRoute, DeciderSettings
from skinnyrag.clients.embedding_routes import EmbeddingRoute
from skinnyrag.clients.embeddings import EmbedderSettings
from skinnyrag.clients.transport import HttpSettings, JsonHttpClient
from skinnyrag.errors import ConfigurationError

__all__ = [
    "decider_settings_from_text",
    "embedder_settings_from_text",
    "resolve_decider",
    "resolve_embedder",
    "served_model_name",
]

logger = logging.getLogger(__name__)

MODEL_LIST_TIMEOUT_SEC = 30.0
"""Socket timeout of the one ``GET /v1/models`` request that reads the model name of a vLLM embedder."""


def resolve_embedder(value: str | EmbedderSettings) -> EmbedderSettings:
    """Turn the ``embedder`` argument of the Python API into settings.

    :param value: A vLLM server URL, a route name, or ready-made settings (passed through as they are).
    :return: Embedder settings to build the client from.
    :raises TypeError: The value is neither text nor settings.
    """
    if isinstance(value, EmbedderSettings):
        return value
    if not isinstance(value, str):
        raise TypeError(f"embedder must be a URL, a route name or EmbedderSettings, got {type(value).__name__}")
    return embedder_settings_from_text(value)


def embedder_settings_from_text(
    text: str,
    *,
    base_url: str | None = None,
    model: str | None = None,
    dimension: int = defaults.EMBEDDING_DIMENSION,
    cache: CacheSettings | None = None,
    requests_per_minute: int | None = None,
) -> EmbedderSettings:
    """Turn an embedder URL or route name into settings.

    :param text: A vLLM server URL such as ``http://127.0.0.1:8001/v1``, or a route name.
    :param base_url: Endpoint of a named route, in place of its default; ignored when ``text`` is a URL.
    :param model: Model name; ``None`` reads it from a vLLM server, or uses the route default.
    :param dimension: Vector length.
    :param cache: Vector cache, or ``None``.
    :param requests_per_minute: Most requests started per minute, or ``None``.
    :return: Embedder settings to build the client from.
    :raises ValueError: The text is neither a URL nor a known route name.
    :raises ConfigurationError: The vLLM server serves no model, or several.
    """
    # A URL is a local vLLM server; a route name uses its default endpoint unless base_url replaces it.
    cleaned = text.strip()
    endpoint: str | None
    if "://" in cleaned:
        route, endpoint = EmbeddingRoute.VLLM, cleaned.rstrip("/")
    else:
        try:
            route = EmbeddingRoute.from_name(cleaned)
        except ValueError:
            raise ValueError(
                f"unknown embedder {text!r}: give a vLLM server URL such as 'http://127.0.0.1:8000/v1', "
                "or a route name ('vllm', 'nim', 'deepinfra', 'openrouter', 'opencode_go' or 'openai_compatible')"
            ) from None
        endpoint = base_url.strip().rstrip("/") if base_url else None

    # vLLM serves one model under a name chosen at start-up: read it, so the NVFP4 embedder needs no model
    # name. A cache-only run sends no request, so it keeps the given name or the route default.
    cache_only = cache is not None and cache.mode == "read_only"
    if route is EmbeddingRoute.VLLM and model is None and endpoint is not None and not cache_only:
        model = served_model_name(endpoint)
    return EmbedderSettings(
        route=route,
        base_url=endpoint,
        model=model,
        dimension=dimension,
        cache=cache,
        requests_per_minute=requests_per_minute,
    )


def served_model_name(base_url: str) -> str:
    """Read the one model name a vLLM server serves, from ``GET /v1/models``.

    :param base_url: The server URL, with or without the final ``/v1``.
    :return: The served model name, for example ``nvidia/Nemotron-3.5-Embed-8B-NVFP4``.
    :raises ConfigurationError: The answer has no model list, or it lists no model or several.
    :raises ServiceError: The server can't be reached.
    """
    # Ask the OpenAI-style model list: {"data": [{"id": ...}, ...]}.
    api_url = base_url.removesuffix("/v1") + "/v1"
    settings = HttpSettings(base_url=api_url, route="embeddings/vllm", timeout_sec=MODEL_LIST_TIMEOUT_SEC)
    with JsonHttpClient(settings, api_key=None) as client:
        answer = client.get("/models")
    entries = answer.get("data") if isinstance(answer, Mapping) else None
    if not isinstance(entries, list):
        raise ConfigurationError(f"{api_url}/models has no model list: check that the URL names a vLLM server")
    served = sorted(str(entry["id"]) for entry in entries if isinstance(entry, Mapping) and "id" in entry)

    # One served model is the normal vLLM case; otherwise the user has to choose.
    if len(served) != 1:
        raise ConfigurationError(
            f"the vLLM server at {base_url} serves {served}: give the model name, with --embedder-model or "
            "EmbedderSettings(model=...)"
        )
    logger.info("the embedder at %s serves %s", base_url, served[0])
    return served[0]


def resolve_decider(value: str | DeciderSettings) -> DeciderSettings:
    """Turn the ``decider`` argument of the Python API into settings.

    :param value: A server URL, ``openrouter``, or ready-made settings (passed through as they are).
    :return: Decider settings to build the client from.
    :raises TypeError: The value is neither text nor settings.
    """
    if isinstance(value, DeciderSettings):
        return value
    if not isinstance(value, str):
        raise TypeError(f"decider must be a URL, 'openrouter' or DeciderSettings, got {type(value).__name__}")
    return decider_settings_from_text(value)


def decider_settings_from_text(text: str) -> DeciderSettings:
    """Turn a Decider URL, or the name ``openrouter``, into settings.

    :param text: ``openrouter`` (any case), or a URL. A URL whose path ends with ``/v1`` is a Nemotron 3.5
        Decision server; any other URL is a ``skinnyrag serve-decider`` server.
    :return: Decider settings, with the defaults for every other field.
    :raises ValueError: The text is empty, or it is neither ``openrouter`` nor a URL.
    """
    # The hosted free Decider is the only route given by name.
    cleaned = text.strip()
    if cleaned.casefold() == DeciderRoute.OPENROUTER.name.casefold():
        return DeciderSettings(route=DeciderRoute.OPENROUTER)

    # Anything else must be a URL, so a typo is not sent requests as a server address.
    if "://" not in cleaned:
        raise ValueError(
            f"unknown Decider {cleaned!r}: give a Decider URL (ending with /v1 for Nemotron 3.5 Decision, for "
            "example http://127.0.0.1:8300/v1) or 'openrouter'"
        )

    # A URL loses its final slash so paths join cleanly; its path tells the two server kinds apart.
    url = cleaned.rstrip("/")
    if urlsplit(url).path.endswith("/v1"):
        return DeciderSettings(route=DeciderRoute.NEMOTRON, base_url=url)
    return DeciderSettings(base_url=url)
