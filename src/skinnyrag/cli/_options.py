"""Command-line options shared by several commands: embedders, Decider, caches, and opening the chain."""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

from skinnyrag import defaults
from skinnyrag.chain import SkinnyRAG
from skinnyrag.clients.cache import CacheSettings
from skinnyrag.clients.decider import DeciderRoute, DeciderSettings
from skinnyrag.clients.embeddings import EmbedderSettings
from skinnyrag.clients.generation import GeneratorSettings, chat_provider_from_name
from skinnyrag.endpoints import decider_settings_from_text, embedder_settings_from_text
from skinnyrag.errors import StoreError

__all__ = [
    "EmbedderChoice",
    "add_embedder_arguments",
    "add_endpoint_arguments",
    "add_generation_arguments",
    "cache_settings",
    "decider_settings",
    "embedder_settings",
    "generator_settings",
    "open_rag",
    "write_lines",
]


def add_embedder_arguments(subparser: argparse.ArgumentParser) -> None:
    """Add the embedder options shared by ``search``, ``run``, ``ask`` and ``index``.

    :param subparser: The subparser to extend.
    """
    # A URL means local vLLM; a route name uses the route default endpoint, or --embedder-url.
    group = subparser.add_argument_group("embedder", "The model that turns texts into vectors. --embedder is required.")
    group.add_argument(
        "--embedder",
        metavar="URL_OR_ROUTE",
        default=None,
        help="required: the URL of a vLLM server, for example http://127.0.0.1:8001/v1, or a route: nim, "
        "deepinfra, openrouter, opencode_go, or openai_compatible (any OpenAI-style /embeddings server, with "
        "--embedder-url and --embedder-model). Search an index with the embedder that built it",
    )
    group.add_argument(
        "--embedder-url",
        metavar="URL",
        default=None,
        help="the endpoint of openai_compatible, or another endpoint for a hosted route, for example a proxy",
    )
    group.add_argument(
        "--embedder-model",
        metavar="NAME",
        default=None,
        help="model name (default: the one the vLLM server reports, or the model of the route). With --cache-only, "
        "give it when the vectors come from another model than the BF16 one",
    )
    group.add_argument(
        "--embedder-dimension",
        metavar="N",
        type=int,
        default=None,
        help=f"vector length (default: {defaults.EMBEDDING_DIMENSION})",
    )
    group.add_argument(
        "--embedder-requests-per-minute",
        metavar="N",
        type=int,
        default=None,
        help="most embedding requests per minute, for a free tier with a rate limit (default: no limit)",
    )
    group.add_argument(
        "--embedder-key-env",
        metavar="VARIABLE",
        default=None,
        help="environment variable that holds the embedder key, for example DEEPINFRA_API_KEY with openai_compatible "
        "(default: the key of the route; openai_compatible sends no key)",
    )
    group.add_argument(
        "--embedder-query-instruction",
        metavar="TEXT",
        default="",
        help="text put in front of each question and requery text, for opencode_go and openai_compatible. Qwen3-"
        "Embedding expects \"Instruct: <task>\\nQuery:\"; in bash, write it as $'Instruct: ...\\nQuery:'. "
        "Passages are sent without it",
    )
    group.add_argument(
        "--embedder-passage-instruction",
        metavar="TEXT",
        default="",
        help="text put in front of each passage, for opencode_go and openai_compatible, for example "
        '"title: none | text: " for EmbeddingGemma 2. Only index uses it: a search embeds no passage',
    )


def add_endpoint_arguments(subparser: argparse.ArgumentParser) -> None:
    """Add the embedder, Decider and cache options shared by ``search``, ``run`` and ``ask``.

    :param subparser: The subparser to extend.
    """
    # The question embedder and the Decider come first: every search needs both.
    add_embedder_arguments(subparser)
    decider_group = subparser.add_argument_group(
        "decider", "The decision model that ranks the passages. --decider is required, except with run --embed-ahead."
    )
    decider_group.add_argument(
        "--decider",
        metavar="URL_OR_ROUTE",
        default=None,
        help="required: a URL that ends with /v1 is a Nemotron 3.5 Decision server (for example "
        "http://127.0.0.1:8300/v1), any other URL is a serve-decider server (for example http://127.0.0.1:8200), "
        "and openrouter is the free hosted Decider",
    )
    decider_group.add_argument(
        "--decider-url",
        metavar="URL",
        default=None,
        help="another endpoint for --decider openrouter, for example a proxy",
    )
    decider_group.add_argument(
        "--decider-model",
        metavar="NAME",
        default=None,
        help="model name for openrouter or a Nemotron /v1 URL, for example on NIM (default: the model of the route)",
    )
    decider_group.add_argument(
        "--decider-requests-per-minute",
        metavar="N",
        type=int,
        default=None,
        help="most Decider calls per minute, for a free tier with a rate limit (default: no limit)",
    )
    subparser.add_argument(
        "--top-k",
        metavar="N",
        type=int,
        default=defaults.DEFAULT_TOP_K,
        help="passages returned per question (default: %(default)s)",
    )

    # Cache files: the embedding cache is shared by question and requery embedders unless split explicitly.
    cache_group = subparser.add_argument_group(
        "caches", "Optional SQLite files, created when missing. A repeated request is read from them, not sent again."
    )
    cache_group.add_argument(
        "--cache",
        "--embedding-cache",
        dest="embedding_cache",
        metavar="FILE",
        default=None,
        help="cache of the embedding vectors; skinnyrag index accepts the same file",
    )
    cache_group.add_argument("--decider-cache", metavar="FILE", default=None, help="cache of the Decider scores")
    cache_group.add_argument(
        "--cache-only",
        action="store_true",
        help="make every cache given read-only: a miss is an error, not a call. A stage without a cache still calls",
    )

    # A second embedder for the requery texts is rare, so its options come last.
    requery_group = subparser.add_argument_group(
        "requery embedder", "Rarely needed: another endpoint for the second search. By default it uses --embedder."
    )
    requery_group.add_argument(
        "--requery-embedder", metavar="URL_OR_ROUTE", default=None, help="URL or route name (default: --embedder)"
    )
    requery_group.add_argument(
        "--requery-embedder-url", metavar="URL", default=None, help="another endpoint for a hosted route"
    )
    requery_group.add_argument("--requery-embedder-model", metavar="NAME", default=None, help="model name")
    requery_group.add_argument(
        "--requery-embedder-dimension", metavar="N", type=int, default=None, help="vector length"
    )
    requery_group.add_argument(
        "--requery-embedder-requests-per-minute",
        metavar="N",
        type=int,
        default=None,
        help="most requests per minute (needs --requery-embedder)",
    )
    requery_group.add_argument(
        "--requery-embedding-cache",
        metavar="FILE",
        default=None,
        help="cache of the requery vectors (default: --embedding-cache; needs --requery-embedder)",
    )


def add_generation_arguments(subparser: argparse.ArgumentParser, description: str) -> None:
    """Add the chat provider, model, prompt and answer cache options shared by ``ask`` and ``run --generate``.

    :param subparser: The subparser to extend.
    :param description: When the command needs these options, shown above them in the help.
    """
    group = subparser.add_argument_group("answer generation", description)
    group.add_argument(
        "--provider",
        metavar="NAME",
        default=None,
        help="chat provider: openrouter, opencode_go, or openai_compatible for any other server with an OpenAI-style "
        "chat API (then give --provider-url)",
    )
    group.add_argument(
        "--model", metavar="NAME", default=None, help="model name at the provider, for example openai/gpt-4o-mini"
    )
    group.add_argument(
        "--provider-url",
        metavar="URL",
        default=None,
        help="openai_compatible only: the server URL, for example https://api.z.ai/api/paas/v4",
    )
    group.add_argument(
        "--provider-key-env",
        metavar="VARIABLE",
        default=None,
        help="openai_compatible only: the environment variable that holds the key of that server, for example "
        "ZAI_API_KEY (default: send no key, as for a local server)",
    )
    group.add_argument(
        "--answer-cache", metavar="FILE", default=None, help="SQLite cache of the answers, so none is paid for twice"
    )
    group.add_argument(
        "--max-tokens",
        metavar="N",
        type=int,
        default=defaults.GENERATION_MAX_TOKENS,
        help="most tokens the model may write, reasoning included (default: %(default)s)",
    )
    group.add_argument(
        "--prompt-version",
        metavar="NAME",
        default=defaults.RAG_PROMPT_VERSION,
        help="rag_v1 (an answer with citations) or reader_v1 (a short answer, for benchmarks); docs/generation.md "
        "lists the other benchmark prompts (default: %(default)s)",
    )
    group.add_argument(
        "--reasoning-effort",
        choices=["none", "low", "medium", "high"],
        default=None,
        help="none turns reasoning off; low, medium and high raise it (default: the choice of the model)",
    )
    group.add_argument(
        "--provider-order",
        metavar="NAMES",
        default=None,
        help="openrouter only: upstream providers to use, comma-separated, with no fallback (for example openai)",
    )


def cache_settings(path_value: str | None, cache_only: bool) -> CacheSettings | None:
    """Build cache settings from a CLI path: read-only in cache-only mode.

    :param path_value: Cache file given on the command line, or ``None``.
    :param cache_only: Whether ``--cache-only`` was given.
    :return: Cache settings, or ``None`` for no cache.
    """
    if path_value is None:
        return None
    return CacheSettings(Path(path_value), mode="read_only" if cache_only else "read_write")


@dataclass(frozen=True, slots=True)
class EmbedderChoice:
    """The command-line options of one embedder, as given: ``--<label>`` and its overrides.

    :param value: URL, route name, or ``None``.
    :param url: Endpoint override from ``--<label>-url``.
    :param model: Model override, or ``None``.
    :param dimension: Dimension override, or ``None``.
    :param requests_per_minute: Rate limit from ``--<label>-requests-per-minute``, or ``None``.
    :param key_variable: Key variable from ``--<label>-key-env``, or ``None`` for the route default.
    :param query_instruction: Text from ``--<label>-query-instruction``, or ``""``.
    :param passage_instruction: Text from ``--<label>-passage-instruction``, or ``""``.
    """

    value: str | None
    url: str | None
    model: str | None
    dimension: int | None
    requests_per_minute: int | None
    key_variable: str | None = None
    query_instruction: str = ""
    passage_instruction: str = ""


def embedder_settings(choice: EmbedderChoice, cache: CacheSettings | None, *, label: str) -> EmbedderSettings | None:
    """Resolve one embedder CLI choice (URL, route name, overrides) into settings.

    :param choice: The options given for this embedder.
    :param cache: Cache settings for this embedder, or ``None``.
    :param label: Option prefix used in error messages (``embedder`` or ``requery-embedder``).
    :return: Settings, or ``None`` when nothing was given for this embedder.
    :raises ValueError: An unknown route name, or overrides without a route or URL.
    """
    # Nothing given at all means "not configured" (only valid for the requery embedder).
    value, url, model, dimension = choice.value, choice.url, choice.model, choice.dimension
    if value is None and url is None and model is None and dimension is None:
        if choice.requests_per_minute is not None:
            raise ValueError(f"--{label}-requests-per-minute needs --{label} <url-or-route>")
        return None
    resolved_dimension = dimension if dimension is not None else defaults.EMBEDDING_DIMENSION

    # --<label> is a URL or a route name; --<label>-url gives the endpoint of a route name, or the URL alone.
    if value is not None and "://" in value and url is not None:
        raise ValueError(f"--{label}-url applies to a route name, not to a URL given with --{label}: give one endpoint")
    if value is None and url is None:
        raise ValueError(f"--{label}-model/--{label}-dimension need --{label} <url-or-route> or --{label}-url <url>")
    settings = embedder_settings_from_text(
        value if value is not None else str(url),
        base_url=url,
        model=model,
        dimension=resolved_dimension,
        cache=cache,
        requests_per_minute=choice.requests_per_minute,
    )

    # The key variable and the query instruction apply to every route kind, so they are set last.
    return replace(
        settings,
        api_key_variable=choice.key_variable,
        query_instruction=choice.query_instruction,
        passage_instruction=choice.passage_instruction,
    )


def open_rag(
    arguments: argparse.Namespace,
    decider_parallel_requests: int = defaults.DECIDER_PARALLEL_REQUESTS,
    *,
    generator: GeneratorSettings | None = None,
) -> SkinnyRAG:
    """Open the chain from parsed CLI arguments.

    :param arguments: Parsed ``search``, ``run`` or ``ask`` arguments.
    :param decider_parallel_requests: Decider connections to keep open; ``run`` passes its option, ``search``
        and ``ask`` send one call.
    :param generator: Generation settings for ``ask``; ``None`` leaves the chain without a generator.
    :return: An open SkinnyRAG that owns its clients; close it or use it as a context manager.
    :raises ValueError: A required endpoint or cache path is missing, or a route name is unknown.
    """
    # Cache-only mode reads the caches that are given. With none given, it would only make live calls.
    # Only embeddings in cache-only mode is the second phase of the two-phase rental flow (after --embed-ahead).
    answer_cache_given = getattr(arguments, "answer_cache", None)
    if arguments.cache_only and not (
        arguments.embedding_cache or arguments.requery_embedding_cache or arguments.decider_cache or answer_cache_given
    ):
        raise ValueError(
            "--cache-only needs at least one cache to read: give --embedding-cache, "
            "--requery-embedding-cache, --decider-cache or --answer-cache"
        )

    # The embedding cache is shared by question and requery embedders unless a separate file is given.
    embedding_cache = cache_settings(arguments.embedding_cache, arguments.cache_only)
    requery_cache_path = arguments.requery_embedding_cache or arguments.embedding_cache
    requery_cache = cache_settings(requery_cache_path, arguments.cache_only)

    # Resolve both embedders and the Decider from the command line.
    embedder = embedder_settings(
        EmbedderChoice(
            arguments.embedder,
            arguments.embedder_url,
            arguments.embedder_model,
            arguments.embedder_dimension,
            arguments.embedder_requests_per_minute,
            arguments.embedder_key_env,
            arguments.embedder_query_instruction,
            arguments.embedder_passage_instruction,
        ),
        embedding_cache,
        label="embedder",
    )
    if embedder is None:
        raise ValueError("--embedder <url-or-route> is required: give a local vLLM URL or a route name")
    requery_embedder = embedder_settings(
        EmbedderChoice(
            arguments.requery_embedder,
            arguments.requery_embedder_url,
            arguments.requery_embedder_model,
            arguments.requery_embedder_dimension,
            arguments.requery_embedder_requests_per_minute,
        ),
        requery_cache,
        label="requery-embedder",
    )
    # A separate requery cache needs a separate requery embedder; else the requery texts use --embedding-cache.
    if arguments.requery_embedding_cache and requery_embedder is None:
        raise ValueError(
            "--requery-embedding-cache needs --requery-embedder <url-or-route>: without it, the requery texts go "
            "through --embedder and its --embedding-cache"
        )
    decider = decider_settings(arguments, decider_parallel_requests)

    # Check the index before the clients are built: they read the API keys, and a missing key would hide it.
    _require_index_dir(arguments.index_dir)
    return SkinnyRAG.open(
        arguments.index_dir, embedder=embedder, decider=decider, requery_embedder=requery_embedder, generator=generator
    )


def decider_settings(arguments: argparse.Namespace, decider_parallel_requests: int) -> DeciderSettings:
    """Resolve the Decider from the command line, or a placeholder for ``run --embed-ahead``.

    :param arguments: Parsed ``search`` or ``run`` arguments.
    :param decider_parallel_requests: Decider connections to keep open.
    :return: The Decider settings.
    :raises ValueError: ``--decider`` is missing.
    """
    # Embed-ahead makes no Decider call, so it needs neither --decider nor its key nor its cache. The client
    # below is built but never sends a request; it opens no connection until its first call.
    if getattr(arguments, "embed_ahead", False):
        return DeciderSettings(base_url="http://127.0.0.1:9", parallel_requests=1)

    # Every other command scores with the Decider given on the command line.
    decider_cache = cache_settings(arguments.decider_cache, arguments.cache_only)
    if not arguments.decider:
        raise ValueError(
            "--decider is required: give a Decider URL (ending with /v1 for Nemotron 3.5 Decision) or 'openrouter'"
        )
    if "://" in arguments.decider and arguments.decider_url:
        raise ValueError("--decider-url applies to --decider openrouter only: give the URL as --decider")
    settings = decider_settings_from_text(arguments.decider)

    # A server URL already names its endpoint and model; the URL and model flags serve the named routes only.
    if settings.route is DeciderRoute.SERVER and (arguments.decider_url or arguments.decider_model):
        raise ValueError(
            "--decider-url and --decider-model don't apply to a serve-decider server: give its URL as --decider"
        )
    return replace(
        settings,
        base_url=arguments.decider_url.rstrip("/") if arguments.decider_url else settings.base_url,
        model=arguments.decider_model or settings.model,
        cache=decider_cache,
        parallel_requests=decider_parallel_requests,
        requests_per_minute=arguments.decider_requests_per_minute,
    )


def generator_settings(arguments: argparse.Namespace) -> GeneratorSettings:
    """Resolve the generation provider and model from the parsed ``ask`` or ``run --generate`` arguments.

    :param arguments: Parsed ``ask`` or ``run`` arguments; ``run`` has no ``--min-score``.
    :return: Generator settings to build the chat client from.
    :raises ValueError: ``--cache-only`` without ``--answer-cache``, which would send paid chat calls.
    """
    # Cache-only promises no live call: without an answer cache, every answer would be a paid request.
    if arguments.cache_only and arguments.answer_cache is None:
        raise ValueError(
            "--cache-only with an answer needs --answer-cache <file>: without it, every answer would be a "
            "live, paid call"
        )
    return GeneratorSettings(
        provider=chat_provider_from_name(arguments.provider),
        model=arguments.model,
        base_url=arguments.provider_url,
        key_variable=arguments.provider_key_env,
        max_tokens=arguments.max_tokens,
        prompt_version=arguments.prompt_version,
        reasoning_effort=arguments.reasoning_effort,
        min_score=getattr(arguments, "min_score", None),
        provider_routing=_provider_order(arguments.provider_order),
        cache=cache_settings(arguments.answer_cache, arguments.cache_only),
    )


def _provider_order(value: str | None) -> tuple[str, ...] | None:
    """Split a comma-separated ``--provider-order`` value into provider names, or return ``None``."""
    if value is None:
        return None
    return tuple(name.strip() for name in value.split(","))


def _require_index_dir(index_dir: str) -> None:
    """Check that the index directory exists, so this error comes before any missing API key.

    :param index_dir: Index directory given on the command line.
    :raises StoreError: The directory doesn't exist.
    """
    if not Path(index_dir).is_dir():
        raise StoreError(f"index directory {index_dir} does not exist: build it first with skinnyrag index")


def write_lines(path: Path, lines: list[str]) -> None:
    """Write text lines to a file, creating its parent directory.

    :param path: Destination file.
    :param lines: Lines without trailing newlines.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
