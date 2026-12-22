"""Recall metrics: the benchmark coverage rule, cutoffs, nDCG and MRR, on hand-built rankings."""

import math
import random

import pytest

from skinnyrag.eval.metrics import (
    QuestionScore,
    answer_contained,
    exact_match,
    first_support_rank,
    normalize_answer,
    score_question,
    score_run,
    summarize,
    token_f1,
)
from skinnyrag.eval.runs import EvalQuestion, GoldFact, GoldSpan, RankedSpan


def _gold(source_id: str, start: int, end: int, version: str = "v1") -> GoldSpan:
    """A gold span of one source document."""
    return GoldSpan(source_id=source_id, source_version=version, start=start, end=end)


def _passage(passage_id: str, source_id: str, start: int, end: int, version: str = "v1") -> RankedSpan:
    """A ranked passage covering characters start to end of one source document."""
    return RankedSpan(passage_id=passage_id, source_id=source_id, source_version=version, start=start, end=end)


def _fact(*alternatives: tuple[GoldSpan, ...]) -> GoldFact:
    """A fact with the given support alternatives."""
    return GoldFact(fact_id="f", support=tuple(alternatives))


@pytest.mark.parametrize(
    ("passage", "covered"),
    [
        (_passage("p", "a.md", 10, 20), True),  # same bounds as the span
        (_passage("p", "a.md", 0, 30), True),  # contains the span
        (_passage("p", "a.md", 11, 20), False),  # starts one character late
        (_passage("p", "a.md", 10, 19), False),  # ends one character early
        (_passage("p", "a.md", 0, 30, version="v2"), False),  # another version of the document
        (_passage("p", "b.md", 0, 30), False),  # another document
    ],
)
def test_a_passage_covers_a_span_only_when_it_contains_it_in_the_same_document_version(passage, covered):
    # Bug caught: an off-by-one on the bounds, or a passage of an edited document credited for old gold.
    fact = _fact((_gold("a.md", 10, 20),))
    assert (first_support_rank(fact, [passage]) == 1) is covered


def test_an_alternative_completes_at_its_last_span_and_a_fact_takes_its_earliest_alternative():
    # Bug caught: crediting an alternative when only one of its spans is found, or taking the first
    # alternative instead of the earliest one.
    ranked = [
        _passage("p1", "a.md", 0, 10),
        _passage("p2", "c.md", 0, 10),
        _passage("p3", "b.md", 0, 10),
        _passage("p4", "d.md", 0, 10),
    ]
    two_spans = (_gold("a.md", 0, 5), _gold("b.md", 0, 5))  # complete at rank 3
    one_span = (_gold("c.md", 0, 5),)  # complete at rank 2
    never = (_gold("a.md", 0, 5), _gold("z.md", 0, 5))  # z.md never appears

    assert first_support_rank(_fact(two_spans), ranked) == 3
    assert first_support_rank(_fact(two_spans, one_span), ranked) == 2
    assert first_support_rank(_fact(never), ranked) is None


def test_metrics_at_a_cutoff_equal_scoring_the_truncated_ranking():
    # Bug caught: R@k or All@k read from the full-pool ranks disagreeing with the benchmark rule, which scores
    # only the first k passages.
    generator = random.Random(3)
    sources = [f"s{index}.md" for index in range(6)]
    for _ in range(200):
        ranked = [_passage(f"p{rank}", generator.choice(sources), 0, 10) for rank in range(12)]
        facts = tuple(
            GoldFact(
                fact_id=f"f{index}",
                support=tuple(
                    tuple(_gold(generator.choice(sources), 0, 5) for _ in range(generator.randint(1, 2)))
                    for _ in range(generator.randint(1, 2))
                ),
            )
            for index in range(generator.randint(1, 3))
        )
        question = EvalQuestion(query_id="q", split="dev", facts=facts)
        full = score_question(question, ranked)
        for cutoff in (1, 2, 5, 10):
            truncated = score_question(question, ranked[:cutoff])
            assert full.recall_at(cutoff) == truncated.recall_at(cutoff)
            assert full.all_covered_at(cutoff) == truncated.all_covered_at(cutoff)


@pytest.mark.parametrize(
    ("fact_ranks", "ndcg", "reciprocal_rank"),
    [
        ((1, 2), 1.0, 1.0),
        ((2, None), (1 / math.log2(3)) / (1 + 1 / math.log2(3)), 0.5),
        ((11, 3), (1 / math.log2(4)) / (1 + 1 / math.log2(3)), 1 / 3),  # rank 11 is past the cutoff of 10
        ((None, None), 0.0, 0.0),
    ],
)
def test_ndcg_and_mrr_credit_each_fact_once_at_its_first_cover_rank(fact_ranks, ndcg, reciprocal_rank):
    # Bug caught: an ideal ranking sized on the pool instead of the facts, or a fact past the cutoff counted.
    score = QuestionScore(query_id="q", fact_ranks=fact_ranks)
    assert score.ndcg_at(10) == pytest.approx(ndcg, abs=1e-12)
    assert score.reciprocal_rank_at(10) == pytest.approx(reciprocal_rank, abs=1e-12)


def test_questions_without_gold_facts_are_left_out_and_an_empty_set_is_refused():
    # Bug caught: unanswerable questions counted as zero recall, or a mean taken over no question.
    answerable = EvalQuestion(query_id="a", split="dev", facts=(_fact((_gold("a.md", 0, 5),)),))
    unanswerable = EvalQuestion(query_id="u", split="dev", facts=())
    rankings = {"a": [_passage("p1", "a.md", 0, 10)], "u": [_passage("p1", "a.md", 0, 10)]}

    scores, skipped = score_run([answerable, unanswerable], rankings)
    summary = summarize(scores, skipped=skipped, cutoffs=(1,))
    assert (summary.questions, summary.skipped, summary.recall[1]) == (1, 1, 1.0)

    with pytest.raises(ValueError, match="no question with gold facts"):
        summarize([], skipped=1)


@pytest.mark.parametrize(
    ("text", "normalized"),
    [
        ("The Quick Brown Fox", "quick brown fox"),  # lowercase and article removal
        ("What's up?", "whats up"),  # apostrophe and question mark removed
        ("A, an, THE", ""),  # only articles: normalises to empty
        ("  Hello   world!  ", "hello world"),  # whitespace collapsed and trimmed
        ("the theory of a thing", "theory of thing"),  # article removed as a whole word, not inside "theory"
    ],
)
def test_normalize_answer_lowercases_and_removes_punctuation_articles_and_extra_whitespace(text, normalized):
    # Bug caught: articles kept, punctuation kept, or runs of whitespace kept; any of these turns a correct
    # answer into a miss.
    assert normalize_answer(text) == normalized


@pytest.mark.parametrize(
    ("prediction", "gold_answers", "matched"),
    [
        ("Paris", ["paris"], True),  # case ignored after normalisation
        ("Paris", ["Paris."], True),  # punctuation ignored
        ("the Paris", ["Paris"], True),  # article ignored
        ("Paris", ["Berlin", "Paris"], True),  # one of several gold answers matches
        ("Berlin", ["Paris", "London"], False),  # no gold answer matches
        ("", ["Paris"], False),  # empty prediction never matches
    ],
)
def test_exact_match_is_any_gold_answer_after_normalisation(prediction, gold_answers, matched):
    # Bug caught: comparing raw strings, or a match on a wrong gold answer failing the question.
    assert exact_match(prediction, gold_answers) == int(matched)


@pytest.mark.parametrize("metric", [exact_match, token_f1])
def test_answer_metrics_refuse_an_empty_gold_list(metric):
    # Bug caught: a silent 0 (or an error at max()) for a question whose gold answers are missing.
    with pytest.raises(ValueError, match="gold answer"):
        metric("Paris", [])


def test_token_f1_partial_overlap_matches_a_hand_computed_value():
    # Bug caught: a wrong F1 formula. "new york city" shares 2 of its 3 tokens with "york city", so
    # precision = 2/3, recall = 1, F1 = 2 * (2/3) * 1 / (2/3 + 1) = 0.8.
    assert token_f1("new york city", ["york city"]) == pytest.approx(0.8)


def test_token_f1_takes_the_best_over_several_gold_answers():
    # Bug caught: averaging over the gold answers instead of taking the best, or stopping at the first.
    assert token_f1("new york city", ["london", "york city"]) == pytest.approx(0.8)


def test_token_f1_of_an_empty_prediction_is_zero():
    # Bug caught: an empty prediction scored 1 against a non-empty gold (only two empty strings match).
    assert token_f1("", ["Paris"]) == 0.0


@pytest.mark.parametrize(
    ("gold_answers", "passages", "contained"),
    [
        (["Paris"], ["The capital of France is Paris.", "Another passage."], True),
        (["Berlin"], ["The capital of France is Paris."], False),
        (["", "Paris"], ["The capital of France is Paris."], True),  # empty answer ignored, the real one matches
        (["", "Berlin"], ["The capital of France is Paris."], False),  # empty answer must not count as a match
        (["the"], ["The capital of France is Paris."], False),  # an answer that normalises to empty
    ],
)
def test_answer_contained_requires_a_non_empty_gold_answer_in_the_passages(gold_answers, passages, contained):
    # Bug caught: an empty (or article-only) answer matching every context, because "" is a substring of anything.
    assert answer_contained(gold_answers, passages) is contained
