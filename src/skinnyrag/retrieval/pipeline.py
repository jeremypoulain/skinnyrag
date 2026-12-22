"""Search pipeline for one chunk of questions: dense search, MDR requery, pool, Decider call and ranking.

Every stage runs for the whole chunk before the next one, so each network step is one batched call.
:class:`~skinnyrag.chain.SkinnyRAG` runs one question as a chunk of one, and many questions chunk by chunk.
The merge order, the tie-breaking and the Decider inputs follow the benchmark runs, and are checked against them.
"""

import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial

import numpy as np

from skinnyrag import defaults
from skinnyrag.parallel import map_until_failure
from skinnyrag.retrieval.requery import build_pool, requery_text
from skinnyrag.retrieval.rerank import decider_order, rerank_head
from skinnyrag.types import Decider, Embedder, Passage, SearchHit, SearchResult, StageTimings, VectorStore

__all__ = ["ChainSettings", "RetrievalPipeline", "StageClock"]


@dataclass(frozen=True, slots=True)
class ChainSettings:
    """Sizes of the retrieval chain. The defaults are the benchmark configuration.

    Change them to experiment; any other value leaves the benchmark configuration, so the results are no longer
    comparable with the benchmark runs.

    :param dense_top_k: Passages returned by the dense search.
    :param seed_count: Best dense passages used as requery seeds.
    :param seed_top_k: Passages returned by the search of each seed.
    :param pool_size: Passages kept in the pool after the merge.
    :param decider_inputs: First pool passages scored by the Decider; at most 15 (server capacity).
    """

    dense_top_k: int = defaults.DENSE_TOP_K
    seed_count: int = defaults.MDR_SEED_COUNT
    seed_top_k: int = defaults.MDR_TOP_K_PER_SEED
    pool_size: int = defaults.POOL_SIZE
    decider_inputs: int = defaults.DECIDER_INPUTS

    def __post_init__(self) -> None:
        """Refuse sizes below 1, more Decider inputs than 15 or than the pool, and a seed count above dense_top_k."""
        # Every size must hold at least one passage.
        sizes = {
            "dense_top_k": self.dense_top_k,
            "seed_count": self.seed_count,
            "seed_top_k": self.seed_top_k,
            "pool_size": self.pool_size,
            "decider_inputs": self.decider_inputs,
        }
        for size_name, size_value in sizes.items():
            if type(size_value) is not int or size_value < 1:
                raise ValueError(f"{size_name} must be a positive integer, got {size_value}")

        # The Decider context holds at most the benchmark inputs, and never more than the pool.
        if self.decider_inputs > defaults.DECIDER_INPUTS:
            raise ValueError(
                f"decider_inputs must be at most {defaults.DECIDER_INPUTS} (the Decider context capacity), "
                f"got {self.decider_inputs}"
            )
        if self.decider_inputs > self.pool_size:
            raise ValueError(f"decider_inputs ({self.decider_inputs}) must not exceed pool_size ({self.pool_size})")

        # Seeds are the first dense passages, so there cannot be more seeds than dense hits.
        if self.seed_count > self.dense_top_k:
            raise ValueError(
                f"seed_count ({self.seed_count}) must not exceed dense_top_k ({self.dense_top_k}): "
                "seeds are taken from the dense search result"
            )

    @property
    def is_benchmark_configuration(self) -> bool:
        """``True`` when every size is the benchmark value."""
        return (
            self.dense_top_k == defaults.DENSE_TOP_K
            and self.seed_count == defaults.MDR_SEED_COUNT
            and self.seed_top_k == defaults.MDR_TOP_K_PER_SEED
            and self.pool_size == defaults.POOL_SIZE
            and self.decider_inputs == defaults.DECIDER_INPUTS
        )


class StageClock:
    """Records the duration of each stage with ``time.perf_counter_ns``; built only when ``trace=True``."""

    def __init__(self) -> None:
        """Start the total timer and the first stage timer."""
        self._start_ns = time.perf_counter_ns()
        self._stage_start_ns = self._start_ns
        self._durations_ms: dict[str, float] = {}

    def mark(self, stage_name: str) -> None:
        """Close the current stage, record its duration in milliseconds, and start the next stage.

        :param stage_name: Stage field name, for example ``"embed_query"``.
        """
        now_ns = time.perf_counter_ns()
        self._durations_ms[stage_name] = (now_ns - self._stage_start_ns) / 1_000_000
        self._stage_start_ns = now_ns

    def restart(self) -> None:
        """Start the next named stage without recording the untimed work since the last mark.

        Passage reads have no timing field of their own; they count only in the total.
        """
        self._stage_start_ns = time.perf_counter_ns()

    def timings(self) -> StageTimings:
        """Build the stage timings, with the total measured until now.

        :return: Timings for every stage; unmarked stages are zero, and ``generate`` is ``None`` because
            this clock times the search stages only. ``SkinnyRAG.answer`` adds the generation stage after.
        """
        total_ms = (time.perf_counter_ns() - self._start_ns) / 1_000_000
        return StageTimings(
            embed_query=self._durations_ms.get("embed_query", 0.0),
            dense_search=self._durations_ms.get("dense_search", 0.0),
            mdr_embed=self._durations_ms.get("mdr_embed", 0.0),
            mdr_search=self._durations_ms.get("mdr_search", 0.0),
            decider=self._durations_ms.get("decider", 0.0),
            generate=None,
            total=total_ms,
        )


def _similarities(dense_hits: Sequence[SearchHit], seed_hit_lists: Sequence[Sequence[SearchHit]]) -> dict[str, float]:
    """Build cosine similarities by passage: dense hits first, then seed hits keep their first score.

    :param dense_hits: Dense search hits, best first.
    :param seed_hit_lists: One hit list per seed, in seed order.
    :return: Similarity of every passage found, by identifier.
    """
    # Dense similarities win; a requery passage keeps the score of the first seed search that found it.
    similarities: dict[str, float] = {}
    for hit in dense_hits:
        similarities[hit.passage_id] = hit.similarity
    for hits in seed_hit_lists:
        for hit in hits:
            similarities.setdefault(hit.passage_id, hit.similarity)
    return similarities


def _ranked_pool_ids(pool_ids: Sequence[str], scores: Sequence[float]) -> list[str]:
    """Order the whole pool: the first passages scored by the Decider by ``(-score, passage_id)``, then the rest.

    :param pool_ids: Pool identifiers in pool order.
    :param scores: Decider scores of the first ``len(scores)`` pool passages.
    :return: Pool identifiers in final rank order.
    """
    # Sort only the first passages scored by the Decider; passages after them keep their pool positions.
    scored_ids = [pool_ids[position] for position in decider_order(pool_ids, scores)]
    return scored_ids + list(pool_ids[len(scores) :])


def _score_one(decider: Decider, question_and_passages: tuple[str, list[str]]) -> list[float]:
    """Score one question's passages; a module-level worker for the bulk Decider calls.

    :param decider: Decider client or fake implementing the protocol.
    :param question_and_passages: Question text, and its passage texts in pool order.
    :return: One score per passage, in input order.
    """
    question, passages = question_and_passages
    return list(decider.score(question, list(passages)))


def _decider_scores(
    decider: Decider,
    question_list: list[str],
    decider_texts_per_question: list[list[str]],
    decider_parallel_requests: int,
    clock: StageClock | None,
) -> list[list[float]]:
    """Score the first passages of every pool with the Decider, one call per question.

    :param decider: Decider client or fake implementing the protocol.
    :param question_list: Questions of this chunk.
    :param decider_texts_per_question: Decider input texts per question, in pool order.
    :param decider_parallel_requests: Decider calls in flight at once.
    :param clock: Stage clock when tracing one question, or ``None``.
    :return: One score list per question, in question order.
    """
    # Questions with no passage to score need no call; the rest run in parallel only when asked.
    # The passage read before this stage is untimed; the Decider stage starts at the calls.
    if clock is not None:
        clock.restart()
    scores_per_question: list[list[float]] = [[] for _ in question_list]
    non_empty = [index for index, passage_texts in enumerate(decider_texts_per_question) if passage_texts]
    calls = [(question_list[index], decider_texts_per_question[index]) for index in non_empty]
    score_one = partial(_score_one, decider)
    if decider_parallel_requests > 1 and len(calls) > 1:
        with ThreadPoolExecutor(max_workers=decider_parallel_requests) as executor:
            non_empty_scores = map_until_failure(executor, score_one, calls)
    else:
        non_empty_scores = [score_one(call) for call in calls]
    for index, scores in zip(non_empty, non_empty_scores, strict=True):
        scores_per_question[index] = scores

    # Mark the Decider stage, which started at the calls above.
    if clock is not None:
        clock.mark("decider")
    return scores_per_question


@dataclass(frozen=True, slots=True)
class RequerySeeds:
    """The seed passages of one chunk of questions and the requery text of each seed.

    The seeds of every question are read from the store in one read.

    :param seed_ids: The ids of the seed passages, per question, best first.
    :param requery_texts: The requery texts (question, newline, seed text), per question, in seed order.
    :param passages_by_id: The seed passages already read, by passage id. The pools reuse them.
    """

    seed_ids: list[list[str]]
    requery_texts: list[list[str]]
    passages_by_id: dict[str, Passage]

    @property
    def flat_requery_texts(self) -> list[str]:
        """The requery texts of every question, question by question, in seed order."""
        return [text for texts in self.requery_texts for text in texts]


@dataclass(frozen=True, slots=True)
class CandidatePool:
    """The pool of one question, before the Decider call.

    :param passage_ids: The pool in pool order: the dense list and the merged requery lists, interleaved.
    :param similarities: The search similarity of every passage found for this question, by passage id.
    :param first_passages: The first ``max(decider_inputs, top_k)`` passages of the pool, read from the store.
        The Decider reads the first ``decider_inputs`` of them.
    """

    passage_ids: list[str]
    similarities: dict[str, float]
    first_passages: list[Passage]


class RetrievalPipeline:
    """The search stages of the chain, run for one chunk of questions at a time.

    It holds the parts and sizes of one :class:`~skinnyrag.chain.SkinnyRAG` and owns none of them.
    """

    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        requery_embedder: Embedder,
        decider: Decider,
        settings: ChainSettings,
    ) -> None:
        """Keep the parts of the chain; the caller checks that their vector sizes agree.

        :param store: Vector index and passages.
        :param embedder: Embeds the questions.
        :param requery_embedder: Embeds the requery texts.
        :param decider: Scores the first passages of each pool.
        :param settings: Chain sizes.
        """
        self._store = store
        self._embedder = embedder
        self._requery_embedder = requery_embedder
        self._decider = decider
        self._settings = settings

    def requery_texts(self, questions: list[str]) -> list[str]:
        """Embed the questions, run the dense search and build every requery text, with no Decider call.

        ``embed_ahead`` embeds these texts, so they must be exactly the texts :meth:`search_chunk` embeds.

        :param questions: Questions of this chunk.
        :return: The requery texts of every question, question by question, in seed order.
        """
        dense_hits = self._dense_search(questions, None)
        return self._select_seeds(questions, dense_hits).flat_requery_texts

    def search_chunk(
        self,
        questions: Sequence[str],
        top_k: int,
        *,
        decider_parallel_requests: int,
        clock: StageClock | None,
    ) -> list[SearchResult]:
        """Run every stage for one chunk of questions, stage by stage; the one pipeline behind search and search_many.

        Each stage makes one batched call for the whole chunk. Passage reads are not timed as stages.

        :param questions: Questions of this chunk, in output order.
        :param top_k: Hits per question.
        :param decider_parallel_requests: Decider calls in flight at once.
        :param clock: Stage clock for a single traced question, or ``None`` in bulk runs.
        :return: One result per question, in input order.
        """
        question_list = list(questions)
        dense_hits = self._dense_search(question_list, clock)
        seeds = self._select_seeds(question_list, dense_hits)
        requery_hits = self._requery(seeds, clock)
        pools = self._build_pools(dense_hits, requery_hits, seeds, top_k)
        scores = self._score_candidates(question_list, pools, decider_parallel_requests, clock)
        return self._rank(question_list, pools, scores, top_k, clock)

    def _dense_search(self, question_list: list[str], clock: StageClock | None) -> list[list[SearchHit]]:
        """Embed the questions of the chunk and run one dense search for all of them.

        :param question_list: Questions of this chunk.
        :param clock: Stage clock when tracing one question, or ``None``.
        :return: One dense hit list per question, best first.
        """
        # Embed in batched requests, then one Milvus call for every row.
        question_vectors = self._embedder.embed_queries(question_list)
        if clock is not None:
            clock.mark("embed_query")
        dense_hits = self._store.search(question_vectors, self._settings.dense_top_k)
        if clock is not None:
            clock.mark("dense_search")
        if len(dense_hits) != len(question_list):
            raise ValueError("the vector store returned a wrong number of dense hit lists")
        return dense_hits

    def _select_seeds(self, question_list: list[str], dense_hits: list[list[SearchHit]]) -> RequerySeeds:
        """Read the seed passages of the chunk in one read and build the requery text of each seed.

        :param question_list: Questions of this chunk.
        :param dense_hits: Dense hits per question, best first.
        :return: The seeds of every question, with their requery texts.
        """
        # Read the seeds of every question in one passage read.
        seed_ids = [[hit.passage_id for hit in hits[: self._settings.seed_count]] for hits in dense_hits]
        flat_seed_ids = [passage_id for ids in seed_ids for passage_id in ids]
        seed_passages = self._store.passages(flat_seed_ids) if flat_seed_ids else []
        passages_by_id = dict(zip(flat_seed_ids, seed_passages, strict=True))

        # Join each question with each of its seed passages.
        requery_texts = [
            [requery_text(question, passages_by_id[passage_id].text) for passage_id in ids]
            for question, ids in zip(question_list, seed_ids, strict=True)
        ]
        return RequerySeeds(seed_ids=seed_ids, requery_texts=requery_texts, passages_by_id=passages_by_id)

    def _requery(self, seeds: RequerySeeds, clock: StageClock | None) -> list[list[list[SearchHit]]]:
        """Embed every requery text of the chunk in batched requests and search them in one call.

        :param seeds: The seeds of the chunk, with their requery texts.
        :param clock: Stage clock when tracing one question, or ``None``.
        :return: Per question, one hit list per seed, in seed order.
        """
        # Embed the requery texts; the seed read before this stage is untimed.
        flat_texts = seeds.flat_requery_texts
        if clock is not None:
            clock.restart()
        if flat_texts:
            requery_vectors = self._requery_embedder.embed_queries(flat_texts)
        else:
            requery_vectors = np.empty((0, self._requery_embedder.dimension), dtype=np.float32)
        if clock is not None:
            clock.mark("mdr_embed")

        # Search every requery vector in one Milvus call.
        flat_hits = self._store.search(requery_vectors, self._settings.seed_top_k)
        if clock is not None:
            clock.mark("mdr_search")
        if len(flat_hits) != len(flat_texts):
            raise ValueError("the vector store returned a wrong number of requery hit lists")

        # Split the hit lists back per question.
        hits_per_question: list[list[list[SearchHit]]] = []
        offset = 0
        for texts in seeds.requery_texts:
            hits_per_question.append(flat_hits[offset : offset + len(texts)])
            offset += len(texts)
        return hits_per_question

    def _build_pools(
        self,
        dense_hits: list[list[SearchHit]],
        requery_hits: list[list[list[SearchHit]]],
        seeds: RequerySeeds,
        top_k: int,
    ) -> list[CandidatePool]:
        """Merge the dense and requery lists into each pool, and read the first passages of every pool.

        :param dense_hits: Dense hits per question, best first.
        :param requery_hits: Per question, one requery hit list per seed, in seed order.
        :param seeds: The seeds of the chunk; their passages are already read.
        :param top_k: Hits per question. The passages read also cover hits past the Decider inputs.
        :return: One pool per question, in question order.
        """
        # Merge the lists of each question into its pool (benchmark merge order), with its similarities.
        pool_ids: list[list[str]] = []
        similarities: list[dict[str, float]] = []
        for question_dense_hits, seed_hit_lists in zip(dense_hits, requery_hits, strict=True):
            dense_ids = [hit.passage_id for hit in question_dense_hits]
            seed_id_lists = [[hit.passage_id for hit in hits] for hits in seed_hit_lists]
            pool_ids.append(build_pool(dense_ids, seed_id_lists, self._settings.pool_size))
            similarities.append(_similarities(question_dense_hits, seed_hit_lists))

        # Read every first passage that isn't a seed in one read; the seeds are already read.
        first_count = max(self._settings.decider_inputs, top_k)
        missing_ids: list[str] = []
        for ids, question_seed_ids in zip(pool_ids, seeds.seed_ids, strict=True):
            seed_set = set(question_seed_ids)
            missing_ids.extend(passage_id for passage_id in ids[:first_count] if passage_id not in seed_set)
        passages_by_id = dict(seeds.passages_by_id)
        for passage in self._store.passages(missing_ids) if missing_ids else []:
            passages_by_id[passage.passage_id] = passage

        # Assemble each pool with its first passages, in pool order.
        return [
            CandidatePool(
                passage_ids=ids,
                similarities=question_similarities,
                first_passages=[passages_by_id[passage_id] for passage_id in ids[:first_count]],
            )
            for ids, question_similarities in zip(pool_ids, similarities, strict=True)
        ]

    def _score_candidates(
        self,
        question_list: list[str],
        pools: list[CandidatePool],
        decider_parallel_requests: int,
        clock: StageClock | None,
    ) -> list[list[float]]:
        """Score the first passages of each pool with the Decider, one call per question.

        :param question_list: Questions of this chunk.
        :param pools: One pool per question.
        :param decider_parallel_requests: Decider calls in flight at once.
        :param clock: Stage clock when tracing one question, or ``None``.
        :return: One score list per question, in question order, one score per Decider input.
        """
        # The Decider reads the first decider_inputs passages of each pool, in pool order.
        decider_texts = [
            [passage.text for passage in pool.first_passages[: self._settings.decider_inputs]] for pool in pools
        ]
        scores = _decider_scores(self._decider, question_list, decider_texts, decider_parallel_requests, clock)

        # The Decider must return one score per passage, in input order.
        for question_scores, texts in zip(scores, decider_texts, strict=True):
            if len(question_scores) != len(texts):
                raise ValueError(
                    f"the Decider returned {len(question_scores)} scores for {len(texts)} "
                    "passages: it must return one score per passage, in input order"
                )
        return scores

    def _rank(
        self,
        question_list: list[str],
        pools: list[CandidatePool],
        scores: list[list[float]],
        top_k: int,
        clock: StageClock | None,
    ) -> list[SearchResult]:
        """Rank each pool: the passages scored by the Decider by ``(-score, passage_id)``, then the rest in pool order.

        :param question_list: Questions of this chunk.
        :param pools: One pool per question.
        :param scores: Decider scores per question.
        :param top_k: Hits per question.
        :param clock: Stage clock when tracing one question, or ``None``.
        :return: One result per question, in input order.
        """
        results: list[SearchResult] = []
        for question, pool, question_scores in zip(question_list, pools, scores, strict=True):
            hits = rerank_head(pool.first_passages, question_scores, pool.similarities, top_k)
            ranked_ids = _ranked_pool_ids(pool.passage_ids, question_scores)
            results.append(
                SearchResult(
                    question=question,
                    hits=tuple(hits),
                    pool_ids=tuple(ranked_ids),
                    timings=clock.timings() if clock is not None else None,
                )
            )
        return results
