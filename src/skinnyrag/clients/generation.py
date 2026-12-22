"""Chat client for the generation stage: OpenRouter, OpenCode Go, or any server with an OpenAI-style chat API.

Every provider speaks the OpenAI chat-completions protocol: ``POST {base_url}/chat/completions``, with a bearer
key when the provider needs one. A provider is a small :class:`ChatProvider` record, looked up in
:data:`CHAT_PROVIDERS`; there is no class per provider:

- ``openrouter`` and ``opencode_go`` have a fixed endpoint and read their key from a fixed variable, so a key
  is only ever sent to the provider it belongs to;
- ``openai_compatible`` is any other server (Z.AI, DeepInfra, Together, a local vLLM or SGLang server...): the
  settings give its URL, and the name of the variable that holds its key, or no key at all.

 The client sends one request per question, reuses one
kept-alive connection and retries 408, 429 and 5xx answers, as the embedding and Decider clients do.

The messages of each prompt version are built by :func:`skinnyrag.prompts.build_messages`. The answer
cache stores each raw answer under a key built only from what is sent, so the same request is never paid
twice (see :func:`answer_cache_key`).
"""

import hashlib
import json
import logging
import math
import uuid
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from types import TracebackType
from typing import Literal, Self, TypeAlias

from skinnyrag import defaults
from skinnyrag.answers import read_citations
from skinnyrag.clients.cache import CacheSettings, CacheTable, SqliteCache
from skinnyrag.clients.transport import HttpSettings, JsonHttpClient, RetryPolicy, read_api_key
from skinnyrag.errors import CacheMissError, ConfigurationError, ServiceError
from skinnyrag.prompts import build_messages
from skinnyrag.types import GeneratedText, Passage, TokenUsage

__all__ = [
    "CHAT_PROVIDERS",
    "ChatClient",
    "ChatProvider",
    "ChatProviderName",
    "GeneratorSettings",
    "answer_cache_key",
    "chat_provider_from_name",
]

logger = logging.getLogger(__name__)

_PROVIDER_NAMES = "'openrouter', 'opencode_go' or 'openai_compatible'"

ChatProviderName: TypeAlias = Literal["openrouter", "opencode_go", "openai_compatible"]
"""Name of a chat provider: OpenRouter, OpenCode Go, or any other server with an OpenAI-style chat API."""

ReasoningEffort: TypeAlias = Literal["none", "low", "medium", "high"]
"""Reasoning effort sent to a provider: ``"none"`` disables thinking, the others raise it."""

ReasoningStyle: TypeAlias = Literal["openrouter", "openai"]
"""Wire format of the reasoning control: OpenRouter's ``reasoning`` object, or OpenAI's top-level field."""


@dataclass(frozen=True, slots=True)
class ChatProvider:
    """Protocol data and defaults of one chat provider.

    :param name: Lower-case provider name.
    :param base_url: Endpoint root, taken from :mod:`skinnyrag.defaults`; ``None`` when the settings give it.
    :param key_variable: Environment variable of the API key; ``None`` when the settings name it.
    :param reasoning_style: Wire format of the reasoning control, so each provider gets its own shape.
    :param session_header: Header that carries one session id per client, or ``None``. OpenCode Go refuses a chat
        request without ``x-opencode-session`` (HTTP 400 ``MissingSessionID``).
    """

    name: ChatProviderName
    base_url: str | None
    key_variable: str | None
    reasoning_style: ReasoningStyle
    session_header: str | None = None


CHAT_PROVIDERS: Mapping[ChatProviderName, ChatProvider] = {
    "openrouter": ChatProvider(
        "openrouter", defaults.OPENROUTER_BASE_URL, defaults.OPENROUTER_KEY_VARIABLE, "openrouter"
    ),
    "opencode_go": ChatProvider(
        "opencode_go",
        defaults.OPENCODE_GO_BASE_URL,
        defaults.OPENCODE_GO_KEY_VARIABLE,
        "openai",
        session_header=defaults.OPENCODE_GO_SESSION_HEADER,
    ),
    "openai_compatible": ChatProvider("openai_compatible", None, None, "openai"),
}


def chat_provider_from_name(name: str) -> ChatProviderName:
    """Return a chat provider name (``openrouter``, ``opencode_go`` or ``openai_compatible``), in any case.

    :param name: Provider name, as given on the command line or in settings.
    :return: The provider name, in lower case.
    :raises ValueError: Unknown name; the message lists the names.
    """
    for provider_name in CHAT_PROVIDERS:
        if name.strip().casefold() == provider_name:
            return provider_name
    raise ValueError(f"unknown chat provider {name!r}: use {_PROVIDER_NAMES}")


@dataclass(frozen=True, slots=True)
class GeneratorSettings:
    """Settings of one chat client. ``model`` is required; there is no default model.

    :param provider: Chat provider name. ``openai_compatible`` is any server with an OpenAI-style chat API.
    :param model: Model name sent to the provider.
    :param base_url: URL of an ``openai_compatible`` server, for example ``https://api.z.ai/api/paas/v4``; required
        for it, and refused for ``openrouter`` and ``opencode_go``, whose endpoints are fixed.
    :param key_variable: For ``openai_compatible`` only: the environment variable that holds the key of that server,
        for example ``"ZAI_API_KEY"``. ``None`` sends no key, as for a local server. ``openrouter`` and
        ``opencode_go`` always read their own variable.
    :param max_tokens: Most answer tokens the model may write.
    :param temperature: Sampling temperature; 0 is greedy decoding.
    :param passages: Ranked passages shown to the reader.
    :param timeout_sec: Socket timeout per request.
    :param retry: Retry policy.
    :param cache: Answer cache, or ``None`` for no cache.
    :param prompt_version: Prompt file in ``skinnyrag/prompts/``; it enters the answer cache key.
    :param min_score: When set, :meth:`~skinnyrag.chain.SkinnyRAG.answer` abstains without a call if the highest
        Decider score among the passages shown is below it. No default: a good value depends on the corpus.
    :param reasoning_effort: ``"none"`` disables thinking, ``"low"``, ``"medium"`` or ``"high"`` raises it,
        or ``None`` to send nothing (the provider default).
    :param provider_routing: OpenRouter only: the upstream providers to use, in order, with no fallback to
        another one (for example ``("openai",)``), so every answer of a run comes from the same provider.
        ``None`` lets OpenRouter choose.
    """

    provider: ChatProviderName
    model: str
    base_url: str | None = None
    key_variable: str | None = None
    max_tokens: int = defaults.GENERATION_MAX_TOKENS
    temperature: float = defaults.GENERATION_TEMPERATURE
    passages: int = defaults.READER_PASSAGES
    timeout_sec: float = defaults.GENERATION_TIMEOUT_SEC
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    cache: CacheSettings | None = None
    prompt_version: str = defaults.RAG_PROMPT_VERSION
    reasoning_effort: ReasoningEffort | None = None
    min_score: float | None = None
    provider_routing: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        """Refuse an unknown provider, an empty model, and sizes or values outside their allowed range."""
        if self.provider not in CHAT_PROVIDERS:
            raise ValueError(f"unknown chat provider {self.provider!r}: use {_PROVIDER_NAMES}")
        if not self.model.strip():
            raise ValueError("model must be a non-empty string: give the model name served by the provider")
        if self.base_url is not None and not self.base_url.strip():
            raise ValueError("base_url must be a non-empty URL string or None")
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError(f"max_tokens must be a positive integer, got {self.max_tokens}")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError(f"temperature must be a finite non-negative number, got {self.temperature}")
        if type(self.passages) is not int or self.passages < 1:
            raise ValueError(f"passages must be a positive integer, got {self.passages}")
        if self.timeout_sec <= 0:
            raise ValueError(f"timeout_sec must be positive, got {self.timeout_sec}")
        if not self.prompt_version.strip():
            raise ValueError("prompt_version must be a non-empty string")
        if self.reasoning_effort is not None and self.reasoning_effort not in ("none", "low", "medium", "high"):
            raise ValueError(
                f"reasoning_effort must be 'none', 'low', 'medium', 'high' or None, got {self.reasoning_effort!r}"
            )
        if self.min_score is not None and (isinstance(self.min_score, bool) or not math.isfinite(self.min_score)):
            raise ValueError(f"min_score must be a finite number or None, got {self.min_score!r}")
        self._check_provider_options()

    @property
    def endpoint(self) -> str:
        """The URL the client calls: ``base_url`` for ``openai_compatible``, else the provider's fixed endpoint."""
        if self.base_url is not None:
            return self.base_url
        fixed_url = CHAT_PROVIDERS[self.provider].base_url
        if fixed_url is None:
            raise ConfigurationError(f"{self.provider} needs a base_url")
        return fixed_url

    def _check_provider_options(self) -> None:
        """Refuse an option the chosen provider cannot honour.

        ``openai_compatible`` needs a URL. The named providers have a fixed URL and key variable, so that their
        key is never sent to another server. Thinking can't be turned off on opencode_go, and provider routing
        is an OpenRouter feature.
        """
        # A server of any other provider is named by its URL, and its key by its own variable.
        if self.provider == "openai_compatible":
            if self.base_url is None:
                raise ConfigurationError(
                    "openai_compatible needs the server URL: give base_url (CLI: --provider-url), "
                    "for example http://127.0.0.1:30000/v1"
                )
        elif self.base_url is not None or self.key_variable is not None:
            raise ConfigurationError(
                f"{self.provider} has a fixed endpoint and key variable ({CHAT_PROVIDERS[self.provider].key_variable}),"
                " so base_url and key_variable don't apply: to call another server, use provider='openai_compatible'"
                " (CLI: --provider openai_compatible --provider-url URL [--provider-key-env VARIABLE])"
            )
        if self.key_variable is not None and not self.key_variable.strip():
            raise ValueError("key_variable must be the name of an environment variable, or None for no key")

        # Two options only some providers honour.
        if self.reasoning_effort == "none" and self.provider == "opencode_go":
            raise ConfigurationError(
                "reasoning_effort='none' cannot disable thinking on opencode_go: "
                "use reasoning_effort=None, or use the openrouter provider to disable thinking"
            )
        if self.provider_routing is None:
            return
        if not self.provider_routing or not all(
            isinstance(name, str) and name.strip() for name in self.provider_routing
        ):
            raise ValueError(
                "provider_routing must be a non-empty tuple of provider names, such as ('openai',), or None"
            )
        if self.provider != "openrouter":
            raise ConfigurationError(
                f"provider_routing applies to openrouter only, not to {self.provider}: leave it out"
            )


def answer_cache_key(settings: GeneratorSettings, base_url: str, messages: Sequence[Mapping[str, str]]) -> bytes:
    """Return the answer cache key: a SHA-256 over only what is sent to the provider.

    The key holds the provider name, the base URL, the model, the prompt version, the exact messages (roles and
    texts, with the question and passages as shown), ``max_tokens``, ``temperature`` and ``reasoning_effort``.
    When ``provider_routing`` is set, its list is added at the end, because another upstream provider may answer
    differently; without it, the key is unchanged. The key never holds the run, the split, the query id,
    ``min_score``, timeouts or retry settings, so two rows that show the same passages share one answer.

    :param settings: Client settings; only the fields above are read.
    :param base_url: Endpoint actually used.
    :param messages: Exact chat messages sent to the provider, in order.
    :return: The 32-byte cache key.
    """
    # Default json.dumps separators, no sort: the list order is the key, exactly as the fields are listed.
    fields: list[object] = [
        settings.provider,
        base_url,
        settings.model,
        settings.prompt_version,
        [[message["role"], message["content"]] for message in messages],
        settings.max_tokens,
        settings.temperature,
        settings.reasoning_effort,
    ]
    if settings.provider_routing is not None:
        fields.append(list(settings.provider_routing))
    return hashlib.sha256(json.dumps(fields).encode()).digest()


def _token_count(value: object) -> int | None:
    """Return a non-negative token count, or ``None`` when the provider reports none or a bad value."""
    if type(value) is int and value >= 0:
        return value
    return None


def _cost_usd(value: object) -> float | None:
    """Return a non-negative cost in US dollars, or ``None`` when the provider reports none or a bad value."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    cost = float(value)
    if not math.isfinite(cost) or cost < 0:
        return None
    return cost


def _reasoning_payload(reasoning_effort: ReasoningEffort | None, style: ReasoningStyle) -> tuple[str, object] | None:
    """Return the ``(field, value)`` to add to the payload, or ``None`` to send nothing.

    OpenRouter takes a ``reasoning`` object (``{"enabled": False}`` to disable, ``{"effort": ...}`` to raise
    the effort); the OpenAI style takes a top-level ``reasoning_effort`` string.
    """
    if reasoning_effort is None:
        return None
    if style == "openrouter":
        if reasoning_effort == "none":
            return ("reasoning", {"enabled": False})
        return ("reasoning", {"effort": reasoning_effort})
    return ("reasoning_effort", reasoning_effort)


def _optional_string(value: object) -> str | None:
    """Return ``value`` when it is a non-empty string, else ``None``."""
    if isinstance(value, str) and value:
        return value
    return None


def _encode_answer(generated: GeneratedText) -> str:
    """Encode one generated answer as the JSON TEXT value of the answers cache table."""
    return json.dumps(
        {
            "text": generated.text,
            "model": generated.model,
            "served_model": generated.served_model,
            "served_provider": generated.served_provider,
            "usage": {
                "input_tokens": generated.usage.input_tokens,
                "output_tokens": generated.usage.output_tokens,
                "reasoning_tokens": generated.usage.reasoning_tokens,
                "cost_usd": generated.usage.cost_usd,
            },
            "finish_reason": generated.finish_reason,
        }
    )


def _decode_answer(cached: bytes | str, provider: str) -> GeneratedText:
    """Read and check a cached answer, rebuilding the :class:`GeneratedText` with the client's provider.

    :param cached: Stored TEXT value of the answers cache entry.
    :param provider: Provider name of the client reading the cache, so it is not stored per entry.
    :return: The stored answer.
    :raises ValueError: The cached value is not a valid answer record.
    """
    # The cache stores JSON text; anything else is a corrupt entry.
    fix_hint = "delete this cache entry and run again without cache-only mode"
    if not isinstance(cached, str):
        raise ValueError(f"invalid answer cache entry: expected JSON text: {fix_hint}")
    try:
        record: object = json.loads(cached)
    except ValueError:
        raise ValueError(f"invalid answer cache entry: expected a JSON object: {fix_hint}") from None
    if not isinstance(record, Mapping):
        raise ValueError(f"invalid answer cache entry: expected a JSON object: {fix_hint}")

    # Every required field must be present and of the right type.
    text = record.get("text")
    model = record.get("model")
    finish_reason = record.get("finish_reason")
    usage = record.get("usage")
    if not isinstance(text, str) or not isinstance(model, str) or not isinstance(finish_reason, str):
        raise ValueError(f"invalid answer cache entry: missing text, model or finish_reason: {fix_hint}")
    if not isinstance(usage, Mapping):
        raise ValueError(f"invalid answer cache entry: missing usage: {fix_hint}")
    return GeneratedText(
        text=text,
        provider=provider,
        model=model,
        usage=TokenUsage(
            _token_count(usage.get("input_tokens")),
            _token_count(usage.get("output_tokens")),
            _token_count(usage.get("reasoning_tokens")),
            _cost_usd(usage.get("cost_usd")),
        ),
        finish_reason=finish_reason,
        served_model=_optional_string(record.get("served_model")),
        served_provider=_optional_string(record.get("served_provider")),
    )


class ChatClient:
    """Chat client for one provider. Implements :class:`~skinnyrag.types.Generator`.

    Built once per :class:`~skinnyrag.chain.SkinnyRAG` and reused for every question. The reader prompt is
    filled per question from the configured ``prompt_version``.
    """

    def __init__(self, settings: GeneratorSettings, *, http: JsonHttpClient | None = None) -> None:
        """Resolve the provider defaults, read the API key, and prepare the HTTP client and cache.

        :param settings: Client settings.
        :param http: HTTP client to use instead of building one; tests pass a client bound to a fake server.
        :raises ConfigurationError: The key variable is unset and the cache is not read-only.
        """
        # Keep the settings, the endpoint and the key variable: fixed for a named provider, from the settings
        # for openai_compatible (where no variable means no key).
        self._settings = settings
        spec = CHAT_PROVIDERS[settings.provider]
        self._route = f"generation/{settings.provider}"
        self._base_url = settings.endpoint
        key_variable = settings.key_variable if settings.provider == "openai_compatible" else spec.key_variable

        # Prepare the HTTP client and read the API key now, unless the caller owns the client.
        self._owns_http = http is None
        if http is None:
            # A cache-only client never sends, so it never needs the key.
            cache_only = settings.cache is not None and settings.cache.mode == "read_only"
            # A provider that routes by session gets one stable id for the life of this client (one run).
            session: tuple[tuple[str, str], ...] = ()
            if spec.session_header is not None:
                session = ((spec.session_header, f"skinnyrag-{uuid.uuid4()}"),)
            http = JsonHttpClient(
                HttpSettings(
                    base_url=self._base_url,
                    route=self._route,
                    timeout_sec=settings.timeout_sec,
                    retry=settings.retry,
                    pool_size=1,
                    extra_headers=session,
                ),
                api_key=None if cache_only else read_api_key(key_variable),
            )
        self._http = http

        # Prepare the answer cache (one kept connection, opened lazily).
        self._cache = SqliteCache(settings.cache, CacheTable.ANSWERS) if settings.cache is not None else None
        self._closed = False

    @property
    def provider(self) -> str:
        """Provider name, for example ``"openrouter"``."""
        return self._settings.provider

    @property
    def model(self) -> str:
        """Model name requested from the provider."""
        return self._settings.model

    @property
    def settings(self) -> GeneratorSettings:
        """Settings of this client."""
        return self._settings

    @property
    def endpoint(self) -> str:
        """The URL this client calls; run files record it, without credentials or query string."""
        return self._settings.endpoint

    @property
    def prompt_version(self) -> str:
        """Prompt this client writes its messages with. The chain reads it through ``ReaderOptions``."""
        return self._settings.prompt_version

    @property
    def passages(self) -> int:
        """Number of best passages the chain gives this client."""
        return self._settings.passages

    @property
    def min_score(self) -> float | None:
        """Best Decider score below which the chain abstains without calling this client."""
        return self._settings.min_score

    def generate(self, question: str, passages: Sequence[Passage]) -> GeneratedText:
        """Answer the question from the passages in one chat-completions request, cached when configured.

        :param question: Question text.
        :param passages: Passages in rank order; their texts fill the reader prompt.
        :return: The generated answer.
        :raises CacheMissError: Cache-only mode and this exact call is not cached.
        :raises ServiceError: The provider answered an empty answer; raise ``max_tokens`` or lower
            ``reasoning_effort``.
        :raises ValueError: The client is closed.
        """
        # A closed client refuses every call, even one the cache could answer.
        if self._closed:
            raise ValueError("this ChatClient is closed: create a new one to generate again")

        # Build the messages; a cited-answer prompt with no passage left abstains with no call.
        messages, blocks = build_messages(self._settings.prompt_version, question, passages)
        if not messages:
            return self._local_abstention()

        # Look the call up in the cache; a miss in cache-only mode stops before any request.
        cache_key = answer_cache_key(self._settings, self._base_url, messages)
        if self._cache is not None:
            cached = self._cache.get_many([cache_key])[0]
            if cached is not None:
                return read_citations(_decode_answer(cached, self.provider), blocks)
            if self._cache.read_only:
                raise CacheMissError(
                    "answer cache miss in cache-only mode: no cached answer for this provider, model, "
                    "prompt version, message and settings: run once without cache-only mode to fill the cache"
                )

        # Build the chat-completions payload; the reasoning field is sent only when reasoning_effort is set.
        payload: dict[str, object] = {
            "model": self._settings.model,
            "messages": messages,
            "temperature": self._settings.temperature,
            "max_tokens": self._settings.max_tokens,
        }
        reasoning = _reasoning_payload(
            self._settings.reasoning_effort, CHAT_PROVIDERS[self._settings.provider].reasoning_style
        )
        if reasoning is not None:
            field, value = reasoning
            payload[field] = value

        # A pinned OpenRouter route: only these upstream providers, in order, and no fallback to another one.
        if self._settings.provider_routing is not None:
            payload["provider"] = {"order": list(self._settings.provider_routing), "allow_fallbacks": False}

        # Send the request, store the raw answer under the same key, then read its citations.
        generated = self._parse_response(self._http.post("/chat/completions", payload))
        if self._cache is not None:
            self._cache.put_many([(cache_key, _encode_answer(generated))])
        return read_citations(generated, blocks)

    def _local_abstention(self) -> GeneratedText:
        """Return the abstention sentence without any call, because no passage is left to show."""
        return GeneratedText(
            text=defaults.ABSTENTION_TEXT,
            provider=self.provider,
            model=self._settings.model,
            usage=TokenUsage(0, 0, 0, 0.0),
            finish_reason="local_abstention",
            abstained=True,
        )

    def _parse_response(self, response: object) -> GeneratedText:
        """Read a chat-completions answer into a :class:`GeneratedText`, checking its shape.

        The answer is the raw ``message.content``; thinking text (``message.reasoning``) is never returned.
        A truncated answer (``finish_reason == "length"``) is returned and logged at WARNING, never cut.
        An empty answer raises :class:`~skinnyrag.errors.ServiceError`, because it means the token budget was
        spent on thinking, not on the answer.

        :param response: Decoded JSON answer of the provider.
        :return: The generated answer, with the raw reply text kept for later parsing.
        :raises ValueError: The answer has no choices, message or finish reason.
        :raises ServiceError: The answer text is empty.
        """
        # Check the top-level shape: one choices list with at least one choice.
        if not isinstance(response, Mapping):
            raise ValueError(
                f"{self._route} answer is not a JSON object: check that the base URL names a chat provider"
            )
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError(f"{self._route} answer has no choices: check that the base URL names a chat provider")
        choice = choices[0]
        if not isinstance(choice, Mapping):
            raise ValueError(f"{self._route} answer choice is not a JSON object")
        finish_reason = choice.get("finish_reason")
        if not isinstance(finish_reason, str) or not finish_reason:
            raise ValueError(f"{self._route} answer has no finish_reason")

        # The answer is message.content only, kept raw; thinking text in message.reasoning is never the answer.
        # A content that is neither a string nor null (for example a list of parts) is refused, never str()'d.
        message = choice.get("message")
        content_value = message.get("content") if isinstance(message, Mapping) else None
        if content_value is None:
            content = ""
        elif not isinstance(content_value, str):
            raise ValueError(f"{self._route} answer content is not text: check that the base URL names a chat provider")
        else:
            content = content_value
        if not content.strip():
            raise ServiceError(
                f"{self._route} returned an empty answer (all max_tokens may have gone to reasoning): "
                "raise max_tokens or lower reasoning_effort, then run again",
                route=self._route,
                status=200,
            )

        # Read the usage fields the provider reports; missing ones stay None.
        usage = response.get("usage")
        input_tokens: int | None = None
        output_tokens: int | None = None
        reasoning_tokens: int | None = None
        cost_usd: float | None = None
        if isinstance(usage, Mapping):
            input_tokens = _token_count(usage.get("prompt_tokens"))
            output_tokens = _token_count(usage.get("completion_tokens"))
            details = usage.get("completion_tokens_details")
            if isinstance(details, Mapping):
                reasoning_tokens = _token_count(details.get("reasoning_tokens"))
            cost_usd = _cost_usd(usage.get("cost"))

        # A truncated answer is returned and flagged, never silently cut.
        if finish_reason == "length":
            logger.warning(
                "%s answer for model %r was cut by max_tokens=%s: raise max_tokens or lower reasoning_effort",
                self._route,
                self._settings.model,
                self._settings.max_tokens,
            )
        return GeneratedText(
            text=content,
            provider=self.provider,
            model=self._settings.model,
            usage=TokenUsage(input_tokens, output_tokens, reasoning_tokens, cost_usd),
            finish_reason=finish_reason,
            served_model=_optional_string(response.get("model")),
            served_provider=_optional_string(response.get("provider")),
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
