"""Final ranking after the Decider: the first scored passages sorted by (-score, passage_id), then pool order."""

import pytest

from skinnyrag.retrieval.rerank import rerank_head
from skinnyrag.types import Passage


def _passage(passage_id: str) -> Passage:
    """Build one pool passage with a fixed span."""
    return Passage(
        passage_id=passage_id,
        text=f"text of {passage_id}",
        source_id="doc.md",
        source_version="1",
        start=0,
        end=10,
    )


def test_first_scored_passages_sorted_by_score_then_passage_id_on_ties():
    # Bug caught: ties keeping pool order instead of the (-score, passage_id) order of the benchmark runs.
    pool = [_passage("b"), _passage("a"), _passage("c")]
    hits = rerank_head(pool, [5.0, 5.0, 9.0], {}, top_k=3)
    assert [(hit.passage.passage_id, hit.rank, hit.scored_by) for hit in hits] == [
        ("c", 1, "decider"),
        ("a", 2, "decider"),
        ("b", 3, "decider"),
    ]


def test_passages_after_the_head_keep_pool_order_with_their_similarity():
    # Bug caught: sorting the whole pool by similarity, or scoring the rest with Decider scores.
    pool = [_passage("p1"), _passage("p2"), _passage("p3"), _passage("p4")]
    similarities = {"p3": 0.9, "p4": 0.1}
    hits = rerank_head(pool, [1.0, 2.0], similarities, top_k=4)
    assert [(hit.passage.passage_id, hit.score, hit.scored_by) for hit in hits] == [
        ("p2", 2.0, "decider"),
        ("p1", 1.0, "decider"),
        ("p3", 0.9, "dense"),
        ("p4", 0.1, "dense"),
    ]


def test_top_k_cuts_inside_the_first_scored_passages():
    # Bug caught: returning all scored passages ranked and letting the caller cut positions wrongly.
    pool = [_passage("p1"), _passage("p2"), _passage("p3")]
    hits = rerank_head(pool, [3.0, 1.0, 2.0], {}, top_k=2)
    assert [hit.passage.passage_id for hit in hits] == ["p1", "p3"]
    assert [hit.rank for hit in hits] == [1, 2]


@pytest.mark.parametrize(
    ("pool_ids", "scores", "similarities", "top_k", "pattern"),
    [
        (["p1"], [1.0, 2.0], {}, 1, "scores"),
        (["p1"], [float("nan")], {}, 1, "finite number"),
        (["p1"], [float("inf")], {}, 1, "finite number"),
        (["p1", "p2"], [1.0], {}, 2, "missing cosine similarity"),
    ],
)
def test_rerank_refuses_bad_scores_and_missing_similarities(pool_ids, scores, similarities, top_k, pattern):
    # Bug caught: zipping to the shorter side and misaligning scores, NaN ordering passages
    # unpredictably through the sort, or inventing a 0.0 similarity for a returned passage.
    pool = [_passage(passage_id) for passage_id in pool_ids]
    with pytest.raises(ValueError, match=pattern):
        rerank_head(pool, scores, similarities, top_k=top_k)
