"""Client of the decision model, through a Decider server, OpenRouter, or a Nemotron Decision server.

A Decider server (self-hosted or hosted) answers ``GET /health``, which checks the checkpoint, and
``POST /score``, which scores the passages of one question together, in one context. Its cache keys are those
of the benchmark runs, so frozen Decider scores are found again.

OpenRouter serves the same model through ``POST /decisions``. The client sends the request the benchmark server
builds (one numbered state, one yes-or-no question per passage) and turns each probability ``p`` of "yes" back
into the benchmark score, the margin ``log(p / (1 - p))``. OpenRouter scores get their own cache keys: they come
from a dated snapshot of the model, not from the pinned revision of the benchmark runs.

The Nemotron route sends the same request to ``POST /systemone`` of a vLLM server or of the NVIDIA NIM API that
serves Nemotron 3.5 Decision, with the fast attention layout of the NVFP4 runs. Its answer has the same shape as
the OpenRouter answer, and its scores are cached under their own keys too.
"""

import hashlib
import json
import logging
import math
import threading
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from enum import Enum
from types import TracebackType
from typing import Self

from skinnyrag import defaults
from skinnyrag.clients.cache import CacheSettings, CacheTable, SqliteCache
from skinnyrag.clients.transport import HttpSettings, JsonHttpClient, RetryPolicy, read_api_key
from skinnyrag.decider_request import context_decision_request
from skinnyrag.errors import CacheMissError, ConfigurationError

__all__ = [
    "DeciderClient",
    "DeciderRoute",
    "DeciderRouteSpec",
    "DeciderSettings",
    "decider_cache_key",
    "decider_cache_metadata",
    "nemotron_decision_request",
    "openrouter_decision_request",
]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DeciderRouteSpec:
    """Protocol data and defaults of one Decider route.

    :param default_base_url: Endpoint when the settings give none; ``None`` when the URL must be given.
    :param default_key_variable: Environment variable of the API key when the settings name none; ``None`` when
        no key is needed.
    :param default_model: Model name sent in each request; ``None`` when the request names no model.
    :param checks_health: Whether the endpoint can be asked which model it serves: ``/health`` on a Decider
        server, ``/models`` on a Nemotron Decision server.
    :param key_optional: Whether the default key variable may be unset. A self-hosted Decider server needs no
        key; a hosted one reads it from the same variable.
    """

    default_base_url: str | None
    default_key_variable: str | None
    default_model: str | None
    checks_health: bool
    key_optional: bool


class DeciderRoute(Enum):
    """The three ways to reach a decision model, each with its :class:`DeciderRouteSpec`.

    ``SERVER`` is a Decider server with ``/health`` and ``/score``: the self-hosted GPU server of the benchmark runs,
    or a hosted endpoint that speaks the same protocol. ``OPENROUTER`` is OpenRouter's ``/decisions``.
    ``NEMOTRON`` is ``/systemone`` of a server for Nemotron 3.5 Decision: a local vLLM server
    (``http://127.0.0.1:8300/v1``) or the NIM API (``https://integrate.api.nvidia.com/v1``). Its URL is always
    given; the key in ``NVIDIA_NIM_API_KEY`` is sent when that variable is set, and a local server needs none.
    """

    SERVER = DeciderRouteSpec(
        default_base_url=None,
        default_key_variable=defaults.DECIDER_KEY_VARIABLE,
        default_model=None,
        checks_health=True,
        key_optional=True,
    )
    OPENROUTER = DeciderRouteSpec(
        default_base_url=defaults.OPENROUTER_BASE_URL,
        default_key_variable=defaults.OPENROUTER_KEY_VARIABLE,
        default_model=defaults.DECIDER_OPENROUTER_MODEL,
        checks_health=False,
        key_optional=False,
    )
    NEMOTRON = DeciderRouteSpec(
        default_base_url=None,
        default_key_variable=defaults.NIM_KEY_VARIABLE,
        default_model=defaults.NEMOTRON_DECISION_MODEL,
        checks_health=True,
        key_optional=True,
    )

    @property
    def spec(self) -> DeciderRouteSpec:
        """Protocol data and defaults of this route."""
        spec: DeciderRouteSpec = self.value
        return spec


def _decider_retry_policy() -> RetryPolicy:
    """Return the benchmark Decider retry policy: 5 attempts, 5 s base delay, retry on 503 only."""
    return RetryPolicy(
        max_attempts=defaults.DECIDER_RETRY_MAX_ATTEMPTS,
        base_delay_sec=defaults.DECIDER_RETRY_BASE_DELAY_SEC,
        retry_statuses=defaults.DECIDER_RETRY_STATUSES,
    )


@dataclass(frozen=True, slots=True)
class DeciderSettings:
    """Settings of the Decider client.

    :param base_url: For the ``SERVER`` route, always explicit: ``http://127.0.0.1:8200`` for the self-hosted
        server, or a hosted ``https://`` endpoint. For OpenRouter, ``None`` uses the OpenRouter API URL. For
        Nemotron, always explicit, with the ``/v1`` part: ``http://127.0.0.1:8300/v1`` for a local vLLM server.
    :param api_key_variable: Environment variable of the bearer token. ``None`` uses the route default: for a
        Decider server, ``SKINNYRAG_DECIDER_API_KEY`` when it is set and no key when it is not; for OpenRouter,
        ``OPENROUTER_API_KEY``, which must be set; for Nemotron, ``NVIDIA_NIM_API_KEY`` when it is set. A
        variable named here must be set. ``""`` sends no key.
    :param fast: Fast mode of a Decider server; must match what ``/health`` reports. The other routes ignore it.
    :param timeout_sec: Socket timeout per request.
    :param retry: Retry policy. ``None`` uses the route default: the benchmark policy for a local Decider
        server (5 attempts, 5 s base delay, retry on 503 only), the general policy for a hosted HTTPS Decider
        server, OpenRouter and Nemotron (408, 429 and 5xx retries with 2 s base delay).
    :param cache: Score cache, or ``None`` for no cache.
    :param route: How the Decider is reached.
    :param model: Model name for OpenRouter or Nemotron; ``None`` uses the route default: the free Decider
        Flash v1.3 on OpenRouter, Nemotron 3.5 Decision NVFP4 on the Nemotron route.
    :param parallel_requests: Kept-alive connections, so at most this many calls are in flight at once. Keep 1
        for a self-hosted server on one GPU; raise it for a hosted endpoint, with the same value as the
        ``decider_parallel_requests`` of ``search_many``.
    :param requests_per_minute: Most calls started per minute, for a free tier with a rate limit (the free
        Decider on OpenRouter, for example); ``None`` sends without waiting.
    """

    base_url: str | None = None
    api_key_variable: str | None = None
    fast: bool = defaults.DECIDER_FAST
    timeout_sec: float = defaults.DECIDER_TIMEOUT_SEC
    retry: RetryPolicy | None = None
    cache: CacheSettings | None = None
    route: DeciderRoute = DeciderRoute.SERVER
    model: str | None = None
    parallel_requests: int = defaults.DECIDER_PARALLEL_REQUESTS
    requests_per_minute: int | None = None

    def __post_init__(self) -> None:
        """Refuse a wrong route type, an empty URL, or sizes outside their allowed range."""
        if not isinstance(self.route, DeciderRoute):
            raise ValueError(f"route must be a DeciderRoute, got {type(self.route).__name__}")
        if self.base_url is not None and (not isinstance(self.base_url, str) or not self.base_url.strip()):
            raise ValueError("base_url must be a non-empty URL string or None")
        if self.model is not None and (not isinstance(self.model, str) or not self.model.strip()):
            raise ValueError("model must be a non-empty string or None")
        if self.timeout_sec <= 0:
            raise ValueError(f"timeout_sec must be positive, got {self.timeout_sec}")
        if type(self.parallel_requests) is not int or self.parallel_requests < 1:
            raise ValueError(f"parallel_requests must be at least 1, got {self.parallel_requests}")
        if self.requests_per_minute is not None and (
            type(self.requests_per_minute) is not int or self.requests_per_minute < 1
        ):
            raise ValueError(f"requests_per_minute must be at least 1 or None, got {self.requests_per_minute}")


def decider_cache_metadata(
    fast: bool, route: DeciderRoute = DeciderRoute.SERVER, model: str | None = None
) -> dict[str, object]:
    """Return the metadata hashed into every Decider cache key, in the exact field order of the benchmark runs.

    Fields: ``model_id``, ``revision``, ``backend`` ("decider"), ``mode`` ("isolated"), ``context`` (True),
    ``fast``, ``scoring`` ("context"), ``device`` ("remote"), ``precision`` (None), ``batch_size`` (15).
    For OpenRouter, ``model_id`` is the OpenRouter model name, ``revision`` and ``fast`` are ``None`` and
    ``device`` is ``"openrouter"``, so its scores never share a key with the scores of the benchmark runs. The
    Nemotron route does the same with ``device`` ``"systemone"``, and adds a last field ``layout``: the
    attention layout changes the scores.

    :param fast: Fast mode of the server, hashed into the key of the ``SERVER`` route.
    :param route: How the Decider is reached.
    :param model: Model name of OpenRouter or Nemotron; ``None`` uses the route default. Ignored by the
        ``SERVER`` route.
    :return: The metadata dictionary, in field order.
    """
    # Field order is part of the cache key: json.dumps below keeps this insertion order.
    is_server = route is DeciderRoute.SERVER
    device_by_route = {DeciderRoute.SERVER: "remote", DeciderRoute.OPENROUTER: "openrouter"}
    metadata: dict[str, object] = {
        "model_id": defaults.DECIDER_MODEL_ID if is_server else (model or route.spec.default_model),
        "revision": defaults.DECIDER_REVISION if is_server else None,
        "backend": "decider",
        "mode": defaults.DECIDER_MODE,
        "context": True,
        "fast": fast if is_server else None,
        "scoring": "context",
        "device": device_by_route.get(route, "systemone"),
        "precision": None,
        "batch_size": defaults.DECIDER_INPUTS,
    }

    # Only the Nemotron route adds the layout, so the keys of the two other routes keep their benchmark bytes.
    if route is DeciderRoute.NEMOTRON:
        metadata["layout"] = defaults.NEMOTRON_DECISION_LAYOUT
    return metadata


def decider_cache_key(metadata: dict[str, object], question: str, passages: Sequence[str]) -> bytes:
    """Return ``sha256(json.dumps([metadata, question, passages]).encode())`` with default separators, no sort.

    :param metadata: Metadata of :func:`decider_cache_metadata`, in field order.
    :param question: Question text.
    :param passages: Passage texts in pool order.
    :return: The 32-byte cache key.
    """
    # Default json.dumps separators and no sort_keys, exactly the same bytes as in the benchmark runs.
    payload = json.dumps([metadata, question, list(passages)]).encode()
    return hashlib.sha256(payload).digest()


def _finite_scores(
    raw_scores: list[object],
    expected_count: int,
    *,
    count_message: str,
    non_numeric_message: str,
    non_finite_message: str,
) -> list[float]:
    """Convert raw scores to finite floats, refusing a wrong count or a bad value.

    :param raw_scores: Raw score values, in input order.
    :param expected_count: Number of passages that were scored.
    :param count_message: Error message for a list of the wrong length.
    :param non_numeric_message: Error message for a value that is not a number.
    :param non_finite_message: Error message for a value that is not a finite number.
    :return: One finite float per passage, in input order.
    :raises ValueError: The count is wrong, or a value is not a finite number.
    """
    # Refuse a list of the wrong length before converting any value.
    if len(raw_scores) != expected_count:
        raise ValueError(count_message)

    # Convert each value to a finite float, refusing booleans and non-numeric values.
    scores: list[float] = []
    for raw_score in raw_scores:
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            raise ValueError(non_numeric_message)
        score = float(raw_score)
        if not math.isfinite(score):
            raise ValueError(non_finite_message)
        scores.append(score)
    return scores


def openrouter_decision_request(model: str | None, question: str, passages: Sequence[str]) -> dict[str, object]:
    """Build the OpenRouter ``/decisions`` request: the model name, then the benchmark context request.

    :param model: OpenRouter model name.
    :param question: Question text.
    :param passages: Passage texts in pool order.
    :return: The JSON request body.
    """
    return {"model": model, **context_decision_request(question, passages)}


def nemotron_decision_request(model: str, question: str, passages: Sequence[str]) -> dict[str, object]:
    """Build the Nemotron ``/systemone`` request: the benchmark context request, the model, and the fast layout.

    :param model: Model name served by the Nemotron Decision server.
    :param question: Question text.
    :param passages: Passage texts in pool order.
    :return: The JSON request body.
    """
    return {
        "model": model,
        **context_decision_request(question, passages),
        "read_kwargs": {"decision_attention_layout": defaults.NEMOTRON_DECISION_LAYOUT},
    }


def _parse_probability_scores(response: object, expected_count: int, source: str, hint: str) -> list[float]:
    """Turn the ``noul`` probabilities of a ``/decisions`` or ``/systemone`` answer into scores, in passage order.

    The benchmark server returns the logit margin of "yes" over "no"; OpenRouter and Nemotron return the probability
    ``p`` of "yes", so ``log(p / (1 - p))`` gives a margin back. A probability of exactly 0 or 1 (rounded in
    transit) is moved to the nearest float inside the interval, so the score stays finite and the order is kept.

    :param response: Decoded JSON answer.
    :param expected_count: Number of passages that were sent.
    :param source: Name of the endpoint in error messages, for example ``"OpenRouter Decider"``.
    :param hint: How to fix a wrong answer, added to every error message.
    :return: One finite score per passage, in passage order.
    :raises ValueError: An answer is missing, refused, or not a probability.
    """
    # The answers are keyed p1 to pN; read them in passage order, never in the order of the JSON object.
    answers = response.get("answers") if isinstance(response, Mapping) else None
    if not isinstance(answers, Mapping):
        raise ValueError(f"{source} answer has no 'answers' object: {hint}")
    probabilities: list[object] = []
    for number in range(1, expected_count + 1):
        answer = answers.get(f"p{number}")
        if not isinstance(answer, Mapping) or answer.get("type") != "noul":
            raise ValueError(f"{source} gave no yes-or-no answer for passage {number}: {hint}")
        probabilities.append(answer.get("noul"))

    # Check each probability, keep it inside (0, 1), then turn it into the logit margin.
    checked = _finite_scores(
        probabilities,
        expected_count,
        count_message=f"{source} answered {len(probabilities)} passages, expected {expected_count}",
        non_numeric_message=f"{source} probability is not a number: {hint}",
        non_finite_message=f"{source} probability is not a finite number: {hint}",
    )
    scores: list[float] = []
    for probability in checked:
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"{source} probability {probability} is outside [0, 1]: {hint}")
        inside = min(max(probability, math.nextafter(0.0, 1.0)), math.nextafter(1.0, 0.0))
        scores.append(math.log(inside) - math.log1p(-inside))
    return scores


class DeciderClient:
    """Decider client. Implements :class:`~skinnyrag.types.Decider`.

    ``/health`` is checked once, before the first call that reaches the server, so a cache-only run
    needs no server at all.
    """

    def __init__(self, settings: DeciderSettings, *, http: JsonHttpClient | None = None) -> None:
        """Prepare the HTTP client and cache; nothing is sent here.

        :param settings: Client settings.
        :param http: HTTP client to use instead of building one; tests pass a client bound to a fake server.
        """
        # Keep the settings, resolve the endpoint and the model of the route, and refuse a missing server URL
        # or a non-positive timeout before preparing anything.
        self._health_checked = False
        self._health_lock = threading.Lock()
        self._settings = settings
        spec = settings.route.spec
        base_url = settings.base_url or spec.default_base_url
        if not base_url and settings.route is DeciderRoute.NEMOTRON:
            raise ValueError(
                "the Nemotron Decider route has no URL: give the server URL with its /v1 part, for example "
                "decider='http://127.0.0.1:8300/v1' in Python or --decider http://127.0.0.1:8300/v1 on the "
                "command line"
            )
        if not base_url:
            raise ValueError("DeciderSettings.base_url is empty: give the Decider server URL explicitly")
        if settings.timeout_sec <= 0:
            raise ValueError(f"timeout_sec must be positive, got {settings.timeout_sec}")
        if settings.parallel_requests < 1:
            raise ValueError(f"parallel_requests must be at least 1, got {settings.parallel_requests}")
        self._model = settings.model or spec.default_model or ""

        # Metadata and cache are prepared here; /health and any request wait for the first uncached call.
        self._metadata: dict[str, object] = decider_cache_metadata(settings.fast, settings.route, settings.model)
        self._cache = SqliteCache(settings.cache, CacheTable.DECIDER) if settings.cache is not None else None
        self._owns_http = http is None
        self._closed = False
        if http is None:
            # None takes the route default, which may be optional; an empty string means the endpoint needs no key.
            if settings.api_key_variable is None:
                key_variable = spec.default_key_variable
                key_required = not spec.key_optional
            else:
                key_variable = settings.api_key_variable or None
                key_required = True
            if settings.retry is not None:
                retry = settings.retry
            elif settings.route is DeciderRoute.SERVER and not base_url.casefold().startswith("https://"):
                retry = _decider_retry_policy()
            else:
                retry = RetryPolicy()

            # A cache-only client never sends, so it never needs the hosted-endpoint key.
            cache_only = settings.cache is not None and settings.cache.mode == "read_only"
            http = JsonHttpClient(
                HttpSettings(
                    base_url=base_url,
                    route=f"decider/{settings.route.name.casefold()}",
                    timeout_sec=settings.timeout_sec,
                    retry=retry,
                    pool_size=settings.parallel_requests,
                    requests_per_minute=settings.requests_per_minute,
                ),
                api_key=None if cache_only else read_api_key(key_variable, required=key_required),
            )
        self._http = http

    def check_health(self) -> None:
        """Check the identity of the server before the first call.

        A Decider server must report the expected ``model_id``, ``revision``, ``mode``, ``context`` and ``fast``
        in ``/health``. A Nemotron Decision server must list the model in ``/models``.

        :raises ConfigurationError: A field differs, or the model is not served; the message says how to fix
            it. Or the route has no such check: OpenRouter does not report a checkpoint.
        """
        # OpenRouter has no health endpoint, so there is no checkpoint to compare.
        if not self._settings.route.spec.checks_health:
            raise ConfigurationError(
                "the OpenRouter Decider route has no /health check: it serves a dated snapshot of the model, "
                "so its scores are cached apart from the benchmark scores"
            )
        if self._settings.route is DeciderRoute.NEMOTRON:
            self._check_served_model()
            return

        # Ask the server once per explicit call; the lazy path below calls this only when unchecked.
        health = self._http.get("/health")
        if not isinstance(health, Mapping):
            raise ConfigurationError(
                "the Decider server /health answer is not a JSON object: "
                "check that the base URL names the Decider server"
            )

        # Compare every reported field with the expected server identity.
        expected: dict[str, object] = {
            "model_id": defaults.DECIDER_MODEL_ID,
            "revision": defaults.DECIDER_REVISION,
            "mode": defaults.DECIDER_MODE,
            "context": True,
            "fast": self._settings.fast,
        }
        for field_name, expected_value in expected.items():
            actual = health.get(field_name)
            if actual != expected_value:
                raise ConfigurationError(self._health_mismatch_message(field_name, actual, expected_value))

        # A server started with --fp8 is allowed, but its scores differ from the benchmark scores on some questions.
        # A server that does not report the field (an older or hosted one) is taken as not FP8.
        if health.get("fp8") is True:
            logger.warning(
                "the Decider server runs with --fp8: about 1% of questions get another R@5 than with the "
                "benchmark scores, and each call is slower on an RTX 4090; restart it without --fp8 to reproduce "
                "the benchmark runs"
            )

        # Mark the server as checked, so later calls skip this /health request.
        self._health_checked = True
        logger.debug("decider health OK (fast=%s)", self._settings.fast)

    def _check_served_model(self) -> None:
        """Check that ``GET /models`` of the Nemotron Decision server lists the model this client sends.

        :raises ConfigurationError: The answer is not a model list, or the model is not in it.
        """
        # Read the OpenAI-style model list: {"data": [{"id": ...}, ...]}.
        answer = self._http.get("/models")
        entries = answer.get("data") if isinstance(answer, Mapping) else None
        if not isinstance(entries, list):
            raise ConfigurationError(
                "the Nemotron Decision server /models answer has no model list: "
                "check that the URL ends with /v1 and names a vLLM or NIM server"
            )
        served = sorted(str(entry.get("id")) for entry in entries if isinstance(entry, Mapping))

        # The served name must match the model name sent in each request, or every call would fail.
        if self._model not in served:
            raise ConfigurationError(
                f"the Nemotron Decision server serves {served}, not {self._model!r}: start vLLM with "
                f"--served-model-name {self._model}, or give the served name with --decider-model"
            )
        self._health_checked = True
        logger.debug("nemotron decision server serves %s", self._model)

    def _health_mismatch_message(self, field_name: str, actual: object, expected_value: object) -> str:
        """Explain one /health field mismatch and how to restart the server to fix it.

        :param field_name: The field whose value differs.
        :param actual: Value the server reported.
        :param expected_value: Value this client requires.
        :return: An error message naming the field and the restart command.
        """
        # The fast flag gets the exact restart hint, because it is the usual mismatch.
        if field_name == "fast":
            wanted = "in fast mode" if expected_value is True else "without fast mode"
            return (
                f"the Decider server reports fast={actual}: restart it {wanted} "
                f"so /health reports fast={str(expected_value).lower()}"
            )
        return (
            f"the Decider server reports {field_name}={actual!r}, expected {expected_value!r}: "
            "restart the Decider server with the pinned Decider checkpoint "
            f"{defaults.DECIDER_MODEL_ID} at revision {defaults.DECIDER_REVISION}"
        )

    def _ensure_health(self) -> None:
        """Run the /health check once, before the first call that reaches a Decider server.

        Several threads can make their first call together; the lock lets only one of them send ``/health``.
        """
        if not self._settings.route.spec.checks_health or self._health_checked:
            return
        with self._health_lock:
            if not self._health_checked:
                self.check_health()

    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        """Score at most 15 passages of one question in one call, in input order.

        :param question: Question text.
        :param passages: Passage texts in pool order, at most 15.
        :return: One score per passage, in input order.
        :raises ValueError: More than 15 passages, no passage, or the client is closed.
        :raises CacheMissError: Cache-only mode and this exact question and passage list is not cached.
        """
        # A closed client refuses every call, even one the cache could answer.
        if self._closed:
            raise ValueError("this DeciderClient is closed: create a new one to score again")

        # Refuse an empty call and a call over the server context capacity before any cache or network step.
        passage_texts = list(passages)
        if not passage_texts:
            raise ValueError("Decider scoring needs at least one passage: give the first pool passages")
        if len(passage_texts) > defaults.DECIDER_INPUTS:
            raise ValueError(
                f"Decider context scoring takes at most {defaults.DECIDER_INPUTS} passages in one request; "
                f"got {len(passage_texts)}: lower the number of Decider inputs in ChainSettings"
            )

        # A cache hit returns without contacting the server, and a cache-only miss stops here.
        cache_key: bytes | None = None
        if self._cache is not None:
            cache_key = decider_cache_key(self._metadata, question, passage_texts)
            cached = self._cache.get_many([cache_key])[0]
            if cached is not None:
                return self._parse_cached_scores(cached, len(passage_texts))
            if self._cache.read_only:
                raise CacheMissError(
                    "Decider cache miss in cache-only mode: no cached score for this exact question "
                    "and ordered passage list, and no Decider server was contacted: "
                    "run once without cache-only mode to fill the cache"
                )

        # Check the server identity once, then score every passage in one context call.
        self._ensure_health()
        if self._settings.route is DeciderRoute.OPENROUTER:
            response = self._http.post("/decisions", openrouter_decision_request(self._model, question, passage_texts))
            scores = _parse_probability_scores(
                response,
                len(passage_texts),
                "OpenRouter Decider",
                "check that the model is a Decider model on OpenRouter",
            )
        elif self._settings.route is DeciderRoute.NEMOTRON:
            response = self._http.post("/systemone", nemotron_decision_request(self._model, question, passage_texts))
            scores = _parse_probability_scores(
                response,
                len(passage_texts),
                "Nemotron Decision server",
                "check that the server runs Nemotron 3.5 Decision with the /v1/systemone endpoint",
            )
        else:
            response = self._http.post("/score", {"query": question, "passages": passage_texts})
            scores = self._parse_scores(response, len(passage_texts))

        # Store the scores under the same key, so a later run needs no server.
        if self._cache is not None and cache_key is not None:
            self._cache.put_many([(cache_key, json.dumps(scores, allow_nan=False))])
        return scores

    def _parse_scores(self, response: object, expected_count: int) -> list[float]:
        """Read and check the ``scores`` list of a /score answer.

        :param response: Decoded JSON answer of the Decider server.
        :param expected_count: Number of passages that were sent.
        :return: One finite float per passage, in input order.
        :raises ValueError: The answer is not a list of that many finite numbers.
        """
        # Check that the answer is a JSON object, then check its scores.
        if not isinstance(response, Mapping):
            raise ValueError(
                "Decider server answer is not a JSON object: check that the base URL names the Decider server"
            )
        raw_scores = response.get("scores")
        count_message = (
            f"Decider server returned a wrong number of scores: expected {expected_count}: "
            "check that the base URL names the Decider server"
        )
        if not isinstance(raw_scores, list):
            raise ValueError(count_message)
        return _finite_scores(
            raw_scores,
            expected_count,
            count_message=count_message,
            non_numeric_message="Decider server returned a score that is not a number: "
            "check that the base URL names the Decider server",
            non_finite_message="Decider server returned a score that is not a finite number: "
            "check that the base URL names the Decider server",
        )

    def _parse_cached_scores(self, cached: bytes | str, expected_count: int) -> list[float]:
        """Read and check a cached JSON list of Decider scores.

        :param cached: Stored TEXT value of the cache entry.
        :param expected_count: Number of passages that were sent.
        :return: One finite float per passage, in input order.
        :raises ValueError: The cached value is not a list of that many finite numbers.
        """
        # The cache stores JSON text; anything else is a corrupt entry.
        fix_hint = "delete this cache entry and run again without cache-only mode"
        if not isinstance(cached, str):
            raise ValueError(f"invalid Decider cache entry: expected JSON text: {fix_hint}")
        try:
            parsed: object = json.loads(cached)
        except ValueError:
            raise ValueError(f"invalid Decider cache entry: expected a JSON list of scores: {fix_hint}") from None
        if not isinstance(parsed, list):
            raise ValueError(f"invalid Decider cache entry: wrong number of scores: {fix_hint}")
        return _finite_scores(
            parsed,
            expected_count,
            count_message=f"invalid Decider cache entry: wrong number of scores: {fix_hint}",
            non_numeric_message=f"invalid Decider cache entry: score is not a number: {fix_hint}",
            non_finite_message=f"invalid Decider cache entry: score is not a finite number: {fix_hint}",
        )

    def close(self) -> None:
        """Close the connection and the cache. Later calls raise ``ValueError``."""
        # Mark the client closed; an injected HTTP client belongs to the caller, so only an owned one is closed.
        self._closed = True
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
