"""Paired bootstrap and run comparison: pinned to the benchmark Panel A script, independent of file order."""

import pytest

from skinnyrag.eval.bootstrap import compare_pairs, paired_bootstrap
from skinnyrag.eval.metrics import QuestionScore


def _scores(ranks_by_id: dict[str, tuple[int | None, ...]]) -> list[QuestionScore]:
    """Question scores from first-cover ranks, in the dict order."""
    return [QuestionScore(query_id=query_id, fact_ranks=ranks) for query_id, ranks in ranks_by_id.items()]


def test_paired_bootstrap_matches_the_benchmark_panel_a_script():
    # Bug caught: another sampler, another percentile position or another seed use, each of which moves the
    # interval. The expected values were computed with the bootstrap of the benchmark Panel A script.
    differences = [0.5, -0.5, 1.0, 0.0, 0.25, -0.25, 0.0, 1 / 3]
    interval = paired_bootstrap(differences, samples=200, seed=7)
    assert (interval.low, interval.high) == (-0.125, 0.4583333333333333)
    assert interval.mean == pytest.approx(sum(differences) / len(differences), abs=1e-15)


def test_compare_pairs_sorts_question_ids_so_the_file_order_does_not_change_the_interval():
    # Bug caught: differences taken in file order, so the same two runs give another interval when one run
    # file lists its questions in another order.
    base = {"q3": (None,), "q1": (1,), "q2": (None,), "q4": (2,)}
    new = {"q1": (1,), "q2": (1,), "q3": (4,), "q4": (None,)}
    forward = compare_pairs([("c", _scores(base), _scores(new))], cutoff=5, samples=300, seed=1)
    reordered_new = dict(reversed(list(new.items())))
    backward = compare_pairs([("c", _scores(base), _scores(reordered_new))], cutoff=5, samples=300, seed=1)

    pair = forward.pairs[0]
    assert pair.differences == (0.0, 1.0, 1.0, -1.0)  # q1, q2, q3, q4
    assert (pair.better, pair.worse, pair.gained, pair.lost) == (2, 1, 2, 1)
    assert backward.pairs[0].interval == pair.interval
    assert forward.pooled is None


def test_the_pooled_interval_bootstraps_every_pair_joined_in_the_given_order():
    # Bug caught: a pooled interval that averages the per-pair intervals, or joins the pairs in another order.
    first = ({"a": (1,), "b": (None,)}, {"a": (None,), "b": (1,)})
    second = ({"c": (None,), "d": (None,), "e": (1,)}, {"c": (1,), "d": (1,), "e": (1,)})
    comparison = compare_pairs(
        [("one", _scores(first[0]), _scores(first[1])), ("two", _scores(second[0]), _scores(second[1]))],
        cutoff=5,
        samples=300,
        seed=4,
    )
    joined = [*comparison.pairs[0].differences, *comparison.pairs[1].differences]
    assert comparison.pooled == paired_bootstrap(joined, samples=300, seed=4)


def test_compare_pairs_refuses_mismatched_or_repeated_questions_an_empty_input_and_a_zero_cutoff():
    # Bug caught: comparing two runs on different question sets, which makes the pairing meaningless; a
    # question scored twice, where pairing by id silently keeps only the last score; or R@0, which prints
    # +0.00 [+0.00; +0.00] as if the runs were equal.
    with pytest.raises(ValueError, match="scored different questions"):
        compare_pairs([("c", _scores({"a": (1,)}), _scores({"b": (1,)}))])
    repeated = [QuestionScore(query_id="a", fact_ranks=(None,)), QuestionScore(query_id="a", fact_ranks=(1,))]
    with pytest.raises(ValueError, match="same query_id twice"):
        compare_pairs([("c", _scores({"a": (1,)}), repeated)])
    with pytest.raises(ValueError, match="at least 1"):
        compare_pairs([("c", _scores({"a": (1,)}), _scores({"a": (None,)}))], cutoff=0)
    with pytest.raises(ValueError, match="no pair"):
        compare_pairs([])
    with pytest.raises(ValueError, match="no paired difference"):
        paired_bootstrap([])
