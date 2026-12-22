"""The embedding routes and their wire shapes: the benchmark routes, OpenCode Go and any OpenAI-compatible server.

A route is one way to reach an embedding model. Each one has its request path, its payload shape and its answer
shape. The four benchmark routes (vLLM, NVIDIA NIM, DeepInfra and OpenRouter) serve the benchmark model, and their
shapes are copied exactly from the benchmark runs. The other two serve other models, such as Qwen3-Embedding: they
put the instruction of the role in front of each text, and the client scales every vector they return to length 1.
:class:`~skinnyrag.clients.embeddings.EmbeddingClient` sends the payloads that :func:`build_payload` builds and
reads the answers with :func:`parse_vectors`.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from skinnyrag import defaults
from skinnyrag.types import FloatMatrix, InputRole

__all__ = [
    "EmbeddingRoute",
    "RouteSpec",
    "build_payload",
    "check_unit_norm",
    "parse_vectors",
    "transport_base_url",
]


@dataclass(frozen=True, slots=True)
class RouteSpec:
    """Protocol data and defaults of one embedding route.

    :param path: Request path appended to the base URL; part of the protocol.
    :param default_base_url: Endpoint when the settings give none; ``None`` for vLLM, whose URL is always given.
    :param default_key_variable: Environment variable of the API key; ``None`` when no key is needed.
    :param default_model: Model name sent in the payload when the settings give none.
    :param namespace_tag: Prefix that wraps the OpenRouter namespace; ``None`` for OpenRouter itself.
    :param default_parallel_requests: Requests in flight at once when the settings give none.
    :param serves_benchmark_model: ``True`` for the four routes of the benchmark model, whose payloads and cache keys
        are frozen. ``False`` for the routes of other models, which take a query instruction.
    """

    path: str
    default_base_url: str | None
    default_key_variable: str | None
    default_model: str
    namespace_tag: bytes | None
    default_parallel_requests: int
    serves_benchmark_model: bool


class EmbeddingRoute(Enum):
    """The embedding protocols, each with its :class:`RouteSpec`.

    Payloads and response parsing are chosen with ``match`` on the route in :func:`build_payload` and
    :func:`parse_vectors`; there is no subclass per route.
    """

    VLLM = RouteSpec(
        path="/v2/embed",
        default_base_url=None,
        default_key_variable=None,
        default_model=defaults.VLLM_SERVED_MODEL,
        namespace_tag=defaults.VLLM_NAMESPACE_TAG,
        default_parallel_requests=defaults.VLLM_PARALLEL_REQUESTS,
        serves_benchmark_model=True,
    )
    NIM = RouteSpec(
        path="/embeddings",
        default_base_url=defaults.NIM_BASE_URL,
        default_key_variable=defaults.NIM_KEY_VARIABLE,
        default_model=defaults.NIM_SERVED_MODEL,
        namespace_tag=defaults.NIM_NAMESPACE_TAG,
        default_parallel_requests=defaults.NIM_PARALLEL_REQUESTS,
        serves_benchmark_model=True,
    )
    DEEPINFRA = RouteSpec(
        path="/embeddings",
        default_base_url=defaults.DEEPINFRA_BASE_URL,
        default_key_variable=defaults.DEEPINFRA_KEY_VARIABLE,
        default_model=defaults.DEEPINFRA_SERVED_MODEL,
        namespace_tag=defaults.DEEPINFRA_NAMESPACE_TAG,
        default_parallel_requests=defaults.DEEPINFRA_PARALLEL_REQUESTS,
        serves_benchmark_model=True,
    )
    OPENROUTER = RouteSpec(
        path="/embeddings",
        default_base_url=defaults.OPENROUTER_BASE_URL,
        default_key_variable=defaults.OPENROUTER_KEY_VARIABLE,
        default_model=defaults.OPENROUTER_SERVED_MODEL,
        namespace_tag=None,
        default_parallel_requests=defaults.OPENROUTER_PARALLEL_REQUESTS,
        serves_benchmark_model=True,
    )
    OPENCODE_GO = RouteSpec(
        path="/embeddings",
        default_base_url=defaults.OPENCODE_GO_BASE_URL,
        default_key_variable=defaults.OPENCODE_GO_KEY_VARIABLE,
        default_model=defaults.OPENCODE_GO_EMBEDDING_MODEL,
        namespace_tag=defaults.OPENCODE_GO_NAMESPACE_TAG,
        default_parallel_requests=defaults.OPENCODE_GO_EMBEDDING_PARALLEL_REQUESTS,
        serves_benchmark_model=False,
    )
    OPENAI_COMPATIBLE = RouteSpec(
        path="/embeddings",
        default_base_url=None,
        default_key_variable=None,
        default_model="",
        namespace_tag=defaults.OPENAI_COMPATIBLE_NAMESPACE_TAG,
        default_parallel_requests=defaults.OPENAI_COMPATIBLE_PARALLEL_REQUESTS,
        serves_benchmark_model=False,
    )

    @property
    def spec(self) -> RouteSpec:
        """Protocol data and defaults of this route."""
        spec: RouteSpec = self.value
        return spec

    @classmethod
    def from_name(cls, name: str) -> "EmbeddingRoute":
        """Return the route of this name, such as ``nim`` or ``openai_compatible`` (CLI and settings).

        :param name: Route name, matched without regard to case.
        :return: The named route.
        :raises ValueError: Unknown name; the message lists every name.
        """
        # Route names are the lower-case member names, matched without regard to case.
        routes_by_name = {route.name.casefold(): route for route in cls}
        route = routes_by_name.get(name.strip().casefold())
        if route is None:
            known_names = ", ".join(repr(known) for known in routes_by_name)
            raise ValueError(f"unknown embedding route {name!r}: use one of {known_names}")
        return route


def build_payload(
    route: EmbeddingRoute, model: str, texts: Sequence[str], role: InputRole, instruction: str = ""
) -> dict[str, object]:
    """Build the JSON body of one batch. The four benchmark routes send exactly what the benchmark runs sent.

    - vLLM ``/v2/embed``: ``input_type`` query or document, content parts, ``embedding_types: [float]``,
      ``truncate: NONE``.
    - NIM: ``input_type`` query or passage, ``dimensions``, ``encoding_format: float``.
    - DeepInfra: ``query: `` or ``passage: `` text prefix, no ``input_type``, no ``dimensions``.
    - OpenRouter: ``input_type``, ``provider: {order: [nvidia], allow_fallbacks: false}``.
    - OpenCode Go and OpenAI-compatible: the instruction of the role in front of each text, ``encoding_format: float``.

    :param route: Wire protocol of the batch.
    :param model: Model name sent in the payload.
    :param texts: Texts to embed, in order.
    :param role: ``"query"`` or ``"passage"``.
    :param instruction: Text put in front of each text of this role, on the OpenCode Go and OpenAI-compatible
        routes only. The other routes ignore it.
    :return: The JSON body to send, as a dictionary.
    """
    # Each route keeps its exact payload shape, as in the benchmark runs.
    match route:
        case EmbeddingRoute.VLLM:
            input_type = "query" if role == "query" else "document"
            return {
                "model": model,
                "input_type": input_type,
                "inputs": [{"content": [{"type": "text", "text": text}]} for text in texts],
                "embedding_types": ["float"],
                "truncate": "NONE",
            }
        case EmbeddingRoute.NIM:
            return {
                "model": model,
                "input": list(texts),
                "input_type": role,
                "encoding_format": "float",
                "dimensions": defaults.EMBEDDING_DIMENSION,
            }
        case EmbeddingRoute.DEEPINFRA:
            prefix = "query: " if role == "query" else "passage: "
            return {
                "model": model,
                "input": [prefix + text for text in texts],
                "encoding_format": "float",
            }
        case EmbeddingRoute.OPENROUTER:
            return {
                "model": model,
                "input": list(texts),
                "input_type": role,
                "encoding_format": "float",
                "provider": {"order": ["nvidia"], "allow_fallbacks": False},
            }
        case EmbeddingRoute.OPENCODE_GO | EmbeddingRoute.OPENAI_COMPATIBLE:
            return {
                "model": model,
                "input": [instruction + text for text in texts],
                "encoding_format": "float",
            }


def _ordered_rows(route: EmbeddingRoute, response: object, expected_count: int) -> list[object]:
    """Read the raw vector rows of one response in input order, refusing a wrong shape.

    :param route: Wire protocol of the response.
    :param response: Decoded JSON response.
    :param expected_count: Number of texts that were sent.
    :return: Raw rows, one per text, in input order.
    :raises TypeError: The response shape, count or indexes are wrong.
    """
    # Refuse anything that is not a JSON object of the expected shape, then read rows in input order.
    if not isinstance(response, Mapping):
        raise TypeError(
            "invalid embeddings response: expected a JSON object: "
            "check that the base URL, route and model match the server"
        )

    # vLLM answers embeddings.float: take its rows in order.
    if route is EmbeddingRoute.VLLM:
        embeddings = response.get("embeddings")
        if not isinstance(embeddings, Mapping):
            raise TypeError(
                "invalid vLLM embeddings response: check that the base URL, route and model match the server"
            )
        rows = embeddings.get("float")
        if not isinstance(rows, list) or len(rows) != expected_count:
            raise TypeError(
                "invalid vLLM embeddings response: check that the base URL, route and model match the server"
            )
        return list(rows)

    # The other routes answer data rows ordered by index: rebuild the input order and refuse gaps.
    data = response.get("data")
    if not isinstance(data, list) or len(data) != expected_count:
        raise TypeError("invalid embeddings response: check that the base URL, route and model match the server")
    by_index: dict[object, object] = {}
    for item in data:
        if not isinstance(item, Mapping) or not isinstance(item.get("embedding"), list):
            raise TypeError("invalid embeddings response: check that the base URL, route and model match the server")
        by_index[item.get("index")] = item["embedding"]
    if set(by_index) != set(range(expected_count)):
        raise TypeError(
            "embeddings response indexes are incomplete: check that the base URL, route and model match the server"
        )
    return [by_index[index] for index in range(expected_count)]


def check_unit_norm(norms: FloatMatrix, dimension: int, message: str) -> None:
    """Refuse vectors at the benchmark dimension (4096) whose length is not 1 within tolerance.

    :param norms: Length of each vector, as a one-column array.
    :param dimension: Vector length of the model that made the vectors.
    :param message: Error message for a vector whose length is not 1.
    :raises ValueError: A vector at the benchmark dimension has length 0, or not 1 within tolerance.
    """
    # Only vectors at the benchmark dimension are checked here; other sizes keep their server lengths.
    if dimension != defaults.EMBEDDING_DIMENSION:
        return
    if bool(np.any(norms == 0)) or bool(np.any(np.abs(norms - 1.0) > defaults.EMBEDDING_NORM_TOLERANCE)):
        raise ValueError(message)


def parse_vectors(route: EmbeddingRoute, response: object, expected_count: int, dimension: int) -> FloatMatrix:
    """Read a response into a ``(n, dimension)`` float32 array, checking count, order, size and finiteness.

    vLLM answers ``embeddings.float``; the other routes answer ``data[*].embedding`` ordered by
    ``data[*].index``. On the four benchmark routes, vectors at the benchmark dimension (4096) must have unit
    length. On the other routes, every vector is scaled to length 1, so the inner product of the index is the
    cosine.

    :param route: Wire protocol of the response.
    :param response: Decoded JSON response.
    :param expected_count: Number of texts that were sent.
    :param dimension: Vector length expected in the answer.
    :return: One float32 vector per text, in input order.
    :raises ValueError: A vector is not a finite number, has the wrong size, has length 0, or is not a unit vector.
    """
    # Read the raw rows in input order first; shape checks on the array follow below.
    ordered_rows = _ordered_rows(route, response, expected_count)

    # Convert every row in one vectorised step, then check size, finiteness and length at the benchmark dimension.
    try:
        vectors = np.array(ordered_rows, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "embedding response has non-numeric or ragged vectors: "
            "check that the base URL, route and model match the server"
        ) from error
    if vectors.shape != (expected_count, dimension):
        raise ValueError(
            f"embedding response has shape {vectors.shape}, expected ({expected_count}, {dimension}): "
            "the server must return one vector of the configured dimension per text"
        )
    if expected_count and not bool(np.all(np.isfinite(vectors))):
        raise ValueError("embedding response has NaN or infinite values: refuse this server answer")
    if not expected_count:
        return np.ascontiguousarray(vectors, dtype=np.float32)
    norms = np.sqrt(np.sum(vectors.astype(np.float64) ** 2, axis=1)).reshape(-1, 1)

    # The routes of other models may not return unit vectors: scale each one to length 1.
    if not route.spec.serves_benchmark_model:
        if bool(np.any(norms == 0)):
            raise ValueError("embedding response has a vector of length 0: refuse this server answer")
        return np.ascontiguousarray(vectors / norms, dtype=np.float32)
    check_unit_norm(norms, dimension, "embedding must have nonzero unit norm: refuse this server answer")
    return np.ascontiguousarray(vectors, dtype=np.float32)


def transport_base_url(route: EmbeddingRoute, base_url: str) -> str:
    """Return the URL the HTTP client calls; the cache namespace keeps the URL as given.

    vLLM serves ``/v2/embed`` at the server root, so a trailing ``/v1`` is removed for the requests only.
    The benchmark runs hash the URL with ``/v1`` into the cache namespace, so cached vectors stay valid.
    """
    if route is EmbeddingRoute.VLLM:
        return base_url.removesuffix("/v1")
    return base_url
