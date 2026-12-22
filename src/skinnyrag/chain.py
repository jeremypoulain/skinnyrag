"""The SkinnyRAG chain: dense search, MDR requery and one Decider call.

Work per question, all batched:
1 embedding request (question) -> 1 vector search -> 1 passage read (3 seed passages) -> 1 embedding request
(3 requery texts) -> 1 vector search (3 vectors) -> 1 passage read (the rest of the first 15 passages of
the pool and the top k) -> 1 Decider call. With warm caches, every network step is skipped.
Generation is an optional extra stage after retrieval: :meth:`SkinnyRAG.answer` runs the search, then one
chat call to a configured generator.
"""

import logging
import time
from collections.abc import Iterable, Sequence
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from types import TracebackType
from typing import Self

from skinnyrag import defaults
from skinnyrag.answers import AnswerContext, ReaderOptions
from skinnyrag.clients.decider import DeciderClient, DeciderSettings
from skinnyrag.clients.embeddings import EmbedderSettings, EmbeddingClient
from skinnyrag.clients.generation import ChatClient, GeneratorSettings
from skinnyrag.endpoints import resolve_decider, resolve_embedder
from skinnyrag.errors import ConfigurationError
from skinnyrag.indexing.build import IndexSettings, build_index
from skinnyrag.indexing.chunking import ChunkingSettings
from skinnyrag.prompts import build_messages
from skinnyrag.retrieval.embed_ahead import EmbedAheadReport, embed_ahead
from skinnyrag.retrieval.pipeline import ChainSettings, RetrievalPipeline, StageClock
from skinnyrag.retrieval.store import IndexManifest, MilvusStore
from skinnyrag.types import (
    Answer,
    Decider,
    Document,
    Embedder,
    GeneratedText,
    Generator,
    Hit,
    Passage,
    SearchResult,
    TokenUsage,
    VectorStore,
)

__all__ = ["ChainSettings", "EmbedAheadReport", "SkinnyRAG"]

logger = logging.getLogger(__name__)


def _require_question(question: str) -> None:
    """Refuse an empty question before any embedding or search work.

    :param question: Question text as given.
    :raises ValueError: The question is not a non-empty string.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string: give the question text to search for")


def _require_top_k(top_k: int, pool_size: int) -> None:
    """Refuse a result count outside the pool.

    :param top_k: Requested number of hits.
    :param pool_size: Pool size of the chain settings.
    :raises ValueError: ``top_k`` is below 1 or above the pool size.
    """
    if type(top_k) is not int or top_k < 1 or top_k > pool_size:
        raise ValueError(f"top_k must be between 1 and the pool size ({pool_size}), got {top_k}")


def _check_dimensions(store: VectorStore, embedder: Embedder, requery_embedder: Embedder) -> None:
    """Refuse embedders whose vector lengths differ from each other or from the index.

    :param store: Vector index; its dimension is checked when it states one.
    :param embedder: Question embedder.
    :param requery_embedder: Requery embedder.
    :raises ValueError: Two of the vector lengths differ.
    """
    # Both embedders must produce vectors of one length.
    if requery_embedder.dimension != embedder.dimension:
        raise ValueError(
            f"embedder dimension ({embedder.dimension}) and requery embedder dimension "
            f"({requery_embedder.dimension}) differ: both must match the index dimension"
        )

    # The index states its dimension in its manifest (Milvus store) or directly (other stores).
    store_dimension: object = getattr(getattr(store, "manifest", None), "dimension", None)
    if store_dimension is None:
        store_dimension = getattr(store, "dimension", None)
    if isinstance(store_dimension, int) and store_dimension != embedder.dimension:
        raise ValueError(
            f"index dimension is {store_dimension} but the embedder produces {embedder.dimension}: "
            "open the index with the embedder that built it"
        )


class SkinnyRAG:
    """Retrieval chain over one index, with an optional generation stage.

    Build it with :meth:`open` (it then owns and closes its clients) or pass ready-made parts to
    ``__init__`` (the caller owns and closes them). One instance answers one question at a time.
    """

    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        decider: Decider,
        *,
        requery_embedder: Embedder | None = None,
        generator: Generator | None = None,
        settings: ChainSettings | None = None,
    ) -> None:
        """Compose the chain from its parts.

        :param store: Vector index and passages.
        :param embedder: Embeds the question.
        :param decider: Scores the first 15 passages of the pool.
        :param requery_embedder: Embeds the requery texts; ``embedder`` when ``None``. The benchmark runs used
            the NIM route for questions and the DeepInfra route for requery texts.
        :param generator: Writes an answer from the ranked passages in :meth:`answer`. ``None`` means no
            generation stage, so :meth:`answer` raises ``ConfigurationError``.
        :param settings: Chain sizes; the benchmark configuration when ``None``.
        """
        # The requery embedder defaults to the question embedder, as in the frozen runs' fallback.
        resolved_settings = settings if settings is not None else ChainSettings()
        resolved_requery = requery_embedder if requery_embedder is not None else embedder
        _check_dimensions(store, embedder, resolved_requery)

        # Parts passed here stay owned by the caller; only open() gives the chain the stack that closes them.
        self._store = store
        self._embedder = embedder
        self._requery_embedder = resolved_requery
        self._decider = decider
        self._generator = generator
        self._settings = resolved_settings
        self._pipeline = RetrievalPipeline(store, embedder, resolved_requery, decider, resolved_settings)
        # The prompt, passages and min_score of the generator, or the defaults for the ones it doesn't set, so
        # build_context and answer show what it sends.
        self._reader = ReaderOptions.of(generator)
        self._owned_parts: ExitStack | None = None

    @classmethod
    def open(
        cls,
        index_dir: str | Path,
        *,
        embedder: str | EmbedderSettings,
        decider: str | DeciderSettings,
        requery_embedder: EmbedderSettings | None = None,
        generator: GeneratorSettings | Generator | None = None,
        settings: ChainSettings | None = None,
    ) -> Self:
        """Open an index and build the clients it needs.

        :param index_dir: Index directory.
        :param embedder: A vLLM server URL (its model name is read from the server), a route name, or full
            settings.
        :param decider: A URL, ``openrouter`` (the free Decider on OpenRouter), or full settings. A URL that ends
            with ``/v1`` is a Nemotron 3.5 Decision server (NVFP4 setup); any other URL is a
            ``skinnyrag serve-decider`` server (BF16 setup).
        :param requery_embedder: Settings of the requery embedder; the question embedder when ``None``.
        :param generator: The generation stage: ``GeneratorSettings`` for a chat client that the chain opens and
            closes, or a :class:`~skinnyrag.types.Generator` you wrote, which the chain uses but doesn't close.
            ``None`` leaves the chain without a generator, so :meth:`answer` raises ``ConfigurationError``.
        :param settings: Chain sizes; the benchmark configuration when ``None``.
        :return: An open SkinnyRAG that owns the clients it built; close it or use it as a context manager.
        :raises StoreError: The index is missing or unreadable.
        :raises ValueError: The index and the embedders don't have the same vector dimension.
        """
        # Read the endpoint settings first: an embedder URL may ask its server for the model name.
        embedder_settings = resolve_embedder(embedder)
        decider_settings = resolve_decider(decider)

        # Build the clients and open the store on one stack: if any step fails, the stack closes what it holds.
        with ExitStack() as parts:
            embedder_client = parts.enter_context(EmbeddingClient(embedder_settings))
            requery_client = (
                parts.enter_context(EmbeddingClient(requery_embedder)) if requery_embedder is not None else None
            )
            decider_client = parts.enter_context(DeciderClient(decider_settings))
            store = parts.enter_context(MilvusStore.open(Path(index_dir)))
            generator_part = (
                parts.enter_context(ChatClient(generator)) if isinstance(generator, GeneratorSettings) else generator
            )

            # Compose the chain (which checks the vector dimensions), then hand it the stack.
            rag = cls(
                store,
                embedder_client,
                decider_client,
                requery_embedder=requery_client,
                generator=generator_part,
                settings=settings,
            )
            rag._owned_parts = parts.pop_all()
        return rag

    @classmethod
    def build(
        cls,
        documents: Iterable[Document],
        index_dir: str | Path,
        *,
        embedder: str | EmbedderSettings,
        chunking: ChunkingSettings | None = None,
    ) -> IndexManifest:
        """Chunk, embed and index documents into a new index folder, through ``indexing.build_index``.

        :param documents: The documents of one corpus, for example from ``load_documents``.
        :param index_dir: New folder for the index.
        :param embedder: vLLM URL, route name, or full settings; give it a cache to make a build resumable.
        :param chunking: Chunking settings; ``None`` uses the benchmark values.
        :return: Manifest of the new index.
        """
        # Resolve the embedder and chunking settings exactly as open() resolves its embedder.
        embedder_settings = resolve_embedder(embedder)
        resolved_chunking = chunking if chunking is not None else ChunkingSettings()
        index_settings = IndexSettings(
            embedding_model=embedder_settings.model or embedder_settings.route.spec.default_model,
            embedding_route=embedder_settings.route.name.casefold(),
            chunking=resolved_chunking,
        )

        # Build the index with an embedder owned by this call, closed on success and on failure alike.
        embedder_client = EmbeddingClient(embedder_settings)
        try:
            return build_index(documents, index_dir, embedder_client, index_settings)
        finally:
            embedder_client.close()

    def search(self, question: str, *, top_k: int = defaults.DEFAULT_TOP_K, trace: bool = False) -> SearchResult:
        """Retrieve the ``top_k`` best passages for one question.

        :param question: Question text.
        :param top_k: Passages returned, at most the pool size.
        :param trace: Record stage timings.
        :return: The top ``top_k`` hits and the ranked pool for the question.
        :raises ValueError: Empty question or ``top_k`` out of range.
        """
        # Refuse an empty question and a result count outside the pool before any work.
        _require_question(question)
        _require_top_k(top_k, self._settings.pool_size)

        # One question is a chunk of one through the same pipeline as the bulk path.
        clock = StageClock() if trace else None
        results = self._pipeline.search_chunk([question], top_k, decider_parallel_requests=1, clock=clock)
        return results[0]

    def passages(self, passage_ids: Sequence[str]) -> list[Passage]:
        """Read passages from the index, for example the ranked pool of a :class:`SearchResult`.

        :param passage_ids: Passage identifiers, for example ``result.pool_ids``.
        :return: The passages with their text and span, in the order of ``passage_ids``.
        :raises StoreError: An identifier is not in the index.
        """
        return self._store.passages(passage_ids)

    def search_many(
        self,
        questions: Sequence[str],
        *,
        top_k: int = defaults.DEFAULT_TOP_K,
        chunk_size: int = defaults.BULK_CHUNK_SIZE,
        decider_parallel_requests: int = defaults.DECIDER_PARALLEL_REQUESTS,
    ) -> list[SearchResult]:
        """Retrieve passages for many questions, stage by stage over chunks of questions (bulk pattern).

        Same rankings as :meth:`search` on each question. Each stage runs for a whole chunk before the
        next: embed questions, dense search, read seeds, embed requery texts, requery search, build pools,
        read the first passages of each pool, Decider calls, rank. Timings are not recorded per question.

        :param questions: Questions, in output order.
        :param top_k: Passages returned per question.
        :param chunk_size: Questions processed together; bounds memory.
        :param decider_parallel_requests: Decider calls in flight at once (1 for a self-hosted GPU server). Give
            the Decider client as many connections (``DeciderSettings.parallel_requests``), or the calls wait in line.
        :return: One result per question, in input order.
        """
        # Refuse bad sizes and empty questions before any chunk runs.
        _require_top_k(top_k, self._settings.pool_size)
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be at least 1, got {chunk_size}")
        if decider_parallel_requests < 1:
            raise ValueError(f"decider_parallel_requests must be at least 1, got {decider_parallel_requests}")
        question_list = list(questions)
        for question in question_list:
            _require_question(question)
        if not question_list:
            return []

        # Run the chunk pipeline chunk by chunk; every chunk gives the same rankings as search().
        all_results: list[SearchResult] = []
        for start in range(0, len(question_list), chunk_size):
            chunk = question_list[start : start + chunk_size]
            chunk_results = self._pipeline.search_chunk(
                chunk, top_k, decider_parallel_requests=decider_parallel_requests, clock=None
            )
            all_results.extend(chunk_results)
            logger.info("search_many: %s/%s questions done", start + len(chunk), len(question_list))
        return all_results

    def embed_ahead(self, questions: Sequence[str], *, chunk_size: int = defaults.BULK_CHUNK_SIZE) -> EmbedAheadReport:
        """Fill the embedding caches for questions and their requery texts, without calling the Decider.

        The seeds are the 3 best dense passages, so every embedding is known before any Decider call.
        A later run with the embedding caches in read-only mode then needs only the Decider.

        :param questions: Questions to warm the caches for, in any order.
        :param chunk_size: Questions processed together; bounds memory.
        :return: How many questions and texts were processed, with cache hits and requests sent.
        :raises ConfigurationError: An embedder has no cache configured.
        """
        # Refuse bad chunk sizes and empty questions before any embedding runs.
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be at least 1, got {chunk_size}")
        question_list = list(questions)
        for question in question_list:
            _require_question(question)

        return embed_ahead(self._pipeline, self._embedder, self._requery_embedder, question_list, chunk_size)

    def answer(self, question: str, *, trace: bool = False) -> Answer:
        """Answer one question from its ranked passages, with a generated answer after retrieval.

        Runs the search, gives the best passages to the generator (10 unless the generator sets ``passages``),
        and wraps the generated text in an :class:`Answer`. A truncated answer (``finish_reason == "length"``) is
        returned with ``truncated=True``, never cut or raised.

        :param question: Question text.
        :param trace: Record stage timings, including the ``generate`` stage.
        :return: The answer, with the passages shown and the generation timings when ``trace=True``.
        :raises ConfigurationError: No generator is configured.
        :raises ValueError: Empty question.
        """
        # An answer needs a generator; refuse before running any retrieval.
        _require_question(question)
        if self._generator is None:
            raise ConfigurationError(
                "answer needs a generator: open SkinnyRAG with generator=GeneratorSettings(...) or with a "
                "Generator object of your own"
            )

        # Retrieve the passages the reader will see. Below min_score, abstain without a call; otherwise
        # generate from them in one chat call.
        result = self.search(question, top_k=self._reader.passages, trace=trace)
        top_score = _top_decider_score(result.hits)
        start_ns = time.perf_counter_ns()
        if self._reader.min_score is not None and (top_score is None or top_score < self._reader.min_score):
            generated = _score_abstention(self._generator)
        else:
            generated = self._generator.generate(question, [hit.passage for hit in result.hits])
        generate_ms = (time.perf_counter_ns() - start_ns) / 1_000_000

        # Add the generate stage to the retrieval timings, which measure everything up to the search. The cited
        # passages are positions in the list given to the generator, which is the hits in rank order.
        timings = result.timings
        if timings is not None:
            timings = replace(timings, generate=generate_ms, total=timings.total + generate_ms)
        return Answer(
            text=generated.text,
            hits=tuple(result.hits),
            provider=generated.provider,
            model=generated.model,
            usage=generated.usage,
            finish_reason=generated.finish_reason,
            truncated=generated.finish_reason == "length",
            timings=timings,
            served_model=generated.served_model,
            served_provider=generated.served_provider,
            abstained=generated.abstained,
            citations=tuple(result.hits[index] for index in generated.cited_passages),
            citation_error=generated.citation_error,
            top_score=top_score,
        )

    def build_context(
        self, question: str, *, prompt_version: str | None = None, passages: int | None = None
    ) -> AnswerContext:
        """Return what the model would receive for this question, with no call to a chat provider.

        Runs the search, then builds the messages exactly as :meth:`answer` sends them. It needs no generator
        and no generation key, so it shows whether the evidence is there before anything is paid.

        :param question: Question text.
        :param prompt_version: Prompt to build with; the generator's prompt (``rag_v1`` without a generator)
            when ``None``.
        :param passages: Passages to give; the generator's number (10 without a generator) when ``None``. 0 is
            the closed-book case: no search runs and no passage is shown.
        :return: The passages, numbered blocks, messages and an estimated size.
        :raises ValueError: Empty question, a negative ``passages``, or an unknown prompt version.
        """
        _require_question(question)
        version = prompt_version or self._reader.prompt_version
        if passages is not None and (type(passages) is not int or passages < 0):
            raise ValueError(f"passages must be an integer of 0 or more, got {passages!r}")
        count = passages if passages is not None else self._reader.passages
        hits = self.search(question, top_k=count).hits if count > 0 else []
        messages, blocks = build_messages(version, question, [hit.passage for hit in hits])
        characters = sum(len(message["content"]) for message in messages)
        return AnswerContext(
            question=question,
            prompt_version=version,
            hits=tuple(hits),
            blocks=blocks,
            messages=tuple((message["role"], message["content"]) for message in messages),
            estimated_tokens=-(-characters // 4),
        )

    def close(self) -> None:
        """Close the clients this instance created in :meth:`open`; parts passed to ``__init__`` stay open."""
        # Only parts built by open() are owned here. Closing twice does nothing.
        if self._owned_parts is None:
            return
        owned_parts, self._owned_parts = self._owned_parts, None
        owned_parts.close()

    def __enter__(self) -> Self:
        """Return the chain itself."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the chain."""
        self.close()


def _top_decider_score(hits: Sequence[Hit]) -> float | None:
    """Return the highest Decider score among the hits, or ``None`` when the Decider scored none of them."""
    scores = [hit.score for hit in hits if hit.scored_by == "decider"]
    return max(scores) if scores else None


def _score_abstention(generator: Generator) -> GeneratedText:
    """Return the abstention sentence without a call, because the best passage scored below ``min_score``."""
    return GeneratedText(
        text=defaults.ABSTENTION_TEXT,
        provider=generator.provider,
        model=generator.model,
        usage=TokenUsage(0, 0, 0, 0.0),
        finish_reason="min_score_abstention",
        abstained=True,
    )
