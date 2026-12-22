"""Final ranking after the Decider call.

The first passages scored by the Decider are sorted by ``(-score, passage_id)``, exactly as in the benchmark
runs: ties are broken by passage id, never by pool position.
"""

import math
from collections.abc import Mapping, Sequence

from skinnyrag.types import Hit, Passage

__all__ = ["decider_order", "rerank_head"]


def decider_order(passage_ids: Sequence[str], scores: Sequence[float]) -> list[int]:
    """Order the passages scored by the Decider by ``(-score, passage_id)``: the benchmark rule, in one place.

    :param passage_ids: Pool identifiers in pool order; only the first ``len(scores)`` are ranked.
    :param scores: Decider scores of the first ``len(scores)`` pool passages, in pool order.
    :return: Pool positions of the scored passages, best first.
    :raises ValueError: More scores than passages.
    """
    if len(scores) > len(passage_ids):
        raise ValueError(
            f"got {len(scores)} scores for {len(passage_ids)} pool passages: "
            "pass one score per passage scored by the Decider, in pool order"
        )
    return sorted(range(len(scores)), key=lambda position: (-scores[position], passage_ids[position]))


def rerank_head(
    pool: Sequence[Passage],
    scores: Sequence[float],
    similarities: Mapping[str, float],
    top_k: int,
) -> list[Hit]:
    """Rank the pool: the scored passages first, then the rest of the pool in pool order.

    The first ``len(scores)`` passages of ``pool`` are sorted by ``(-score, passage_id)`` and get
    ``scored_by="decider"``. The other passages keep their pool order, their cosine similarity as score,
    and ``scored_by="dense"``.

    :param pool: Pool passages in pool order. Only the first ``top_k`` positions of the result are needed,
        so the caller may pass the head of the pool only.
    :param scores: Decider scores of the first ``len(scores)`` passages, in pool order.
    :param similarities: Cosine similarity of each pool passage, by passage identifier.
    :param top_k: Number of hits returned.
    :return: The ``top_k`` best hits, rank 1 first.
    :raises ValueError: More scores than passages, or a score that is not a finite number.
    """
    # Refuse a result size or score list the pool cannot support.
    if top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k}")
    for score in scores:
        if not math.isfinite(score):
            raise ValueError(f"Decider score is not a finite number: {score}")

    # Sort the first passages scored by the Decider by (-score, passage_id), stopping at top_k hits.
    hits: list[Hit] = []
    for position in decider_order([passage.passage_id for passage in pool], scores):
        if len(hits) >= top_k:
            break
        hits.append(Hit(passage=pool[position], score=float(scores[position]), rank=len(hits) + 1, scored_by="decider"))

    # The rest of the pool keeps pool order and its cosine similarity as the score.
    for passage in pool[len(scores) :]:
        if len(hits) >= top_k:
            break
        if passage.passage_id not in similarities:
            raise ValueError(
                f"missing cosine similarity for passage {passage.passage_id!r}: "
                "pass the similarity of every pool passage that can reach the result"
            )
        hits.append(
            Hit(
                passage=passage,
                score=float(similarities[passage.passage_id]),
                rank=len(hits) + 1,
                scored_by="dense",
            )
        )
    return hits
