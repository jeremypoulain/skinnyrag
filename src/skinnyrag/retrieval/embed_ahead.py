"""Fill the embedding caches ahead of a run, with no Decider call: the work behind ``SkinnyRAG.embed_ahead``.

The seeds are the 3 best passages of the dense search, so every text a run embeds (the questions and the requery
texts) is known before any Decider call. A later run with the embedding caches in read-only mode then needs only
the Decider. This is how the benchmark runs split their two phases.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from skinnyrag.errors import ConfigurationError
from skinnyrag.retrieval.pipeline import RetrievalPipeline
from skinnyrag.types import Embedder

__all__ = ["EmbedAheadReport", "embed_ahead"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class EmbedAheadReport:
    """What :meth:`SkinnyRAG.embed_ahead <skinnyrag.chain.SkinnyRAG.embed_ahead>` did.

    :param questions: Questions processed.
    :param texts: Texts embedded or found in the cache (questions plus requery texts).
    :param cache_hits: Texts already in the cache.
    :param requests: Embedding requests sent.
    """

    questions: int
    texts: int
    cache_hits: int
    requests: int

    def __post_init__(self) -> None:
        """Refuse negative counters."""
        if any(
            type(count) is not int or count < 0
            for count in (self.questions, self.texts, self.cache_hits, self.requests)
        ):
            raise ValueError("embed-ahead report counters must be non-negative integers")


def embed_ahead(
    pipeline: RetrievalPipeline,
    embedder: Embedder,
    requery_embedder: Embedder,
    questions: list[str],
    chunk_size: int,
) -> EmbedAheadReport:
    """Embed the questions and their requery texts chunk by chunk, so both embedding caches hold them.

    :param pipeline: The pipeline of the chain; it embeds the questions and runs the dense search.
    :param embedder: The question embedder of the same chain.
    :param requery_embedder: The requery embedder of the same chain, possibly the same object.
    :param questions: Questions to warm the caches for, already checked.
    :param chunk_size: Questions processed together; bounds memory.
    :return: How many questions and texts were processed, with cache hits and requests sent.
    :raises ConfigurationError: An embedder has no cache configured.
    """
    # Both embedders must warm a cache; a shared embedder is checked and counted once.
    unique_embedders = _embedders_with_cache(embedder, requery_embedder)
    snapshots_before = {id(unique): _stats_snapshot(unique) for unique in unique_embedders}

    # Per chunk: embed the questions, run the dense search, then embed every requery text. No Decider call.
    texts_total = 0
    for start in range(0, len(questions), chunk_size):
        chunk = questions[start : start + chunk_size]
        flat_requery_texts = pipeline.requery_texts(chunk)
        if flat_requery_texts:
            requery_embedder.embed_queries(flat_requery_texts)
        texts_total += len(chunk) + len(flat_requery_texts)
        logger.info("embed_ahead: %s/%s questions done", start + len(chunk), len(questions))

    # Report cache hits and requests from the embedders' own counters over this call.
    cache_hits_total, requests_total = _stats_since(unique_embedders, snapshots_before)
    return EmbedAheadReport(
        questions=len(questions),
        texts=texts_total,
        cache_hits=cache_hits_total,
        requests=requests_total,
    )


def _embedders_with_cache(embedder: Embedder, requery_embedder: Embedder) -> list[Embedder]:
    """Return the question embedder and, when it is another object, the requery embedder.

    :param embedder: Question embedder.
    :param requery_embedder: Requery embedder, possibly the same object.
    :return: Each different embedder once, so a shared embedder is checked and counted once.
    :raises ConfigurationError: One of them has no cache, so embed_ahead would store nothing.
    """
    # Collect each different embedder once.
    unique_embedders: list[Embedder] = [embedder]
    if requery_embedder is not embedder:
        unique_embedders.append(requery_embedder)

    # Refuse an embedder with no cache, because warming it would store nothing.
    for unique_embedder in unique_embedders:
        if not _has_cache(unique_embedder):
            raise ConfigurationError(
                "embed_ahead needs an embedding cache: give the embedder a CacheSettings "
                "(for example CacheSettings(path)) so the vectors are stored for a later cache-only run"
            )
    return unique_embedders


def _stats_since(embedders: Sequence[Embedder], snapshots_before: dict[int, dict[str, int]]) -> tuple[int, int]:
    """Add up the cache hits and requests of each embedder since its earlier snapshot.

    :param embedders: Embedders to read, each once.
    :param snapshots_before: Counters of each embedder, by ``id``, taken before the work.
    :return: Cache hits and requests sent since the snapshots.
    """
    cache_hits_total = 0
    requests_total = 0
    for embedder in embedders:
        before = snapshots_before[id(embedder)]
        after = _stats_snapshot(embedder)
        cache_hits_total += after["cache_hits"] - before["cache_hits"]
        requests_total += after["requests"] - before["requests"]
    return cache_hits_total, requests_total


def _stats_snapshot(embedder: Embedder) -> dict[str, int]:
    """Read the counters an embedder keeps for ``embed_ahead`` reporting.

    :param embedder: Embedder to read, normally an ``EmbeddingClient``.
    :return: Counters with ``cache_hits``, ``requests`` and ``texts`` keys, zero when the embedder has no ``stats()``.
    """
    # stats() is not part of the Embedder protocol: a custom embedder without it reports zero.
    stats_method = getattr(embedder, "stats", None)
    if not callable(stats_method):
        return {"cache_hits": 0, "requests": 0, "texts": 0}
    stats = stats_method()
    return {"cache_hits": stats.cache_hits, "requests": stats.requests, "texts": stats.texts}


def _has_cache(embedder: Embedder) -> bool:
    """Tell whether an embedder fills a cache that ``embed_ahead`` can warm.

    :param embedder: Embedder to check.
    :return: The ``has_cache`` value of the embedder. A custom embedder without that property is assumed
        to own its cache, so ``embed_ahead`` still runs on it.
    :raises TypeError: ``has_cache`` is not a bool.
    """
    # has_cache is not part of the Embedder protocol; EmbeddingClient and the test fakes define it.
    advertised = getattr(embedder, "has_cache", True)
    if not isinstance(advertised, bool):
        raise TypeError(f"embedder.has_cache must be a bool, got {type(advertised).__name__}")
    return advertised
