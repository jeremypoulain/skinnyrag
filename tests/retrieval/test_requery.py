"""Merge rules of the MDR pool: a wrong merge order changes which passages reach the Decider."""

import pytest

from skinnyrag.retrieval.requery import build_pool, interleave, requery_text


@pytest.mark.parametrize(
    ("ranked_lists", "limit", "expected"),
    [
        ([["a", "b", "c"], ["d", "e"]], None, ["a", "d", "b", "e", "c"]),
        ([["a", "x"], ["x", "b"], ["c", "x"]], None, ["a", "x", "c", "b"]),
        ([["a", "b"], ["c", "d"]], 3, ["a", "c", "b"]),
        ([], None, []),
        ([[], []], None, []),
    ],
)
def test_interleave_merges_by_rank_and_honours_limit_and_empty(ranked_lists, limit, expected):
    # Bug caught: merging list by list instead of round-robin by rank, a duplicate found by a later
    # list displacing its first position, truncating at the wrong end, or raising on an empty merge.
    assert interleave(ranked_lists, limit=limit) == expected


def test_interleave_refuses_a_non_positive_limit():
    # Bug caught: limit=0 returning the first passage instead of refusing the impossible cutoff.
    with pytest.raises(ValueError, match="limit must be at least 1"):
        interleave([["a"]], limit=0)


def test_requery_text_strips_both_parts_and_joins_with_one_newline():
    # Bug caught: unstripped question or seed changing the cache key and the vector.
    assert requery_text("  A question? \n", "\nSeed text. ") == "A question?\nSeed text."


def test_requery_text_refuses_an_empty_seed():
    # Bug caught: embedding the question alone and searching it a second time.
    with pytest.raises(ValueError, match="empty"):
        requery_text("A question?", "   ")


def test_build_pool_interleaves_dense_first_then_the_seed_union():
    # Bug caught: putting the seed union first, which changes the pool order the Decider sees.
    # Seed union is [d1, s2, s1]; interleaving it after the dense list gives the order below.
    pool = build_pool(
        ["d1", "d2", "d3"],
        [["d1", "s1"], ["s2", "d2"]],
        pool_size=10,
    )
    assert pool == ["d1", "d2", "s2", "d3", "s1"]


def test_build_pool_truncates_to_the_pool_size():
    # Bug caught: a pool larger than the configured size reaching the Decider head logic.
    assert build_pool(["a", "b", "c"], [["d"], ["e"]], pool_size=3) == ["a", "d", "b"]
