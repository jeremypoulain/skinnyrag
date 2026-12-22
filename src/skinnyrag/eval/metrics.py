"""Recall and answer metrics, with the rules of the benchmark evaluation.

Retrieval: R@k, All@k, nDCG@10 and MRR@10. A passage covers a gold span when it comes from the same source
document and the same version, and its range contains the span. A gold fact is covered at rank r when every
span of one of its alternatives is covered by the first r passages. Each question is scored once: for each
fact, the first rank where it is covered. Every metric at every cutoff then follows from these ranks, so all
cutoffs use one rule.

Answer: EM, token F1 and answer-in-context, ported from the benchmark reader check. Normalisation is the SQuAD
rule: lowercase, no punctuation, no articles, single spaces.
"""

import math
import re
import string
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from skinnyrag import defaults
from skinnyrag.eval.runs import EvalQuestion, GoldFact, GoldSpan, RankedSpan

__all__ = [
    "QuestionScore",
    "RetrievalSummary",
    "answer_contained",
    "exact_match",
    "first_support_rank",
    "normalize_answer",
    "score_question",
    "score_run",
    "summarize",
    "token_f1",
]

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
"""Whole-word articles removed by :func:`normalize_answer`, as in the benchmark reader check."""


@dataclass(frozen=True, slots=True)
class QuestionScore:
    """The first rank where each gold fact of one question is covered.

    :param query_id: Question identifier.
    :param fact_ranks: One entry per gold fact, in question order: the first rank (1 = best passage) where the
        fact is covered, or ``None`` when the ranked pool never covers it.
    """

    query_id: str
    fact_ranks: tuple[int | None, ...]

    def __post_init__(self) -> None:
        """Refuse a score with no fact or with an impossible first-cover rank."""
        if not self.query_id:
            raise ValueError("question score query_id must be a non-empty string")
        if not self.fact_ranks:
            raise ValueError(f"question {self.query_id!r} has no gold fact to score")
        for rank in self.fact_ranks:
            if rank is not None and (type(rank) is not int or rank < 1):
                raise ValueError(f"question {self.query_id!r} has fact rank {rank!r}: rank must be 1 or more")

    def recall_at(self, cutoff: int) -> float:
        """Return the share of gold facts covered by the first ``cutoff`` passages (0 to 1)."""
        return sum(rank is not None and rank <= cutoff for rank in self.fact_ranks) / len(self.fact_ranks)

    def all_covered_at(self, cutoff: int) -> bool:
        """Return whether the first ``cutoff`` passages cover every gold fact."""
        return all(rank is not None and rank <= cutoff for rank in self.fact_ranks)

    def ndcg_at(self, cutoff: int) -> float:
        """Return nDCG at ``cutoff``: one gain per fact, at the rank where it is first covered.

        The ideal ranking covers one new fact at each of the first ranks, as in the benchmark evaluation code.
        """
        gain = math.fsum(1.0 / math.log2(rank + 1) for rank in self.fact_ranks if rank is not None and rank <= cutoff)
        ideal = math.fsum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(self.fact_ranks), cutoff) + 1))
        return gain / ideal

    def reciprocal_rank_at(self, cutoff: int) -> float:
        """Return 1 / (first rank where any fact is covered), or 0 when no fact is covered by rank ``cutoff``."""
        first = min((rank for rank in self.fact_ranks if rank is not None and rank <= cutoff), default=None)
        return 0.0 if first is None else 1.0 / first


@dataclass(frozen=True, slots=True)
class RetrievalSummary:
    """Mean metrics of one run on one set of questions. Values are fractions from 0 to 1.

    :param questions: Questions scored (questions with at least one gold fact).
    :param skipped: Questions left out because they have no gold fact (unanswerable questions).
    :param recall: R@k by cutoff k.
    :param all_covered: All@k by cutoff k: the share of questions with every gold fact covered.
    :param rank_cutoff: Cutoff of nDCG and MRR (10).
    :param ndcg: Mean nDCG at ``rank_cutoff``.
    :param mrr: Mean reciprocal rank at ``rank_cutoff``.
    """

    questions: int
    skipped: int
    recall: Mapping[int, float]
    all_covered: Mapping[int, float]
    rank_cutoff: int
    ndcg: float
    mrr: float

    def __post_init__(self) -> None:
        """Refuse impossible counts, cutoffs or fractions outside 0 to 1."""
        if type(self.questions) is not int or self.questions < 1 or type(self.skipped) is not int or self.skipped < 0:
            raise ValueError("summary needs a positive question count and a non-negative skipped count")
        if type(self.rank_cutoff) is not int or self.rank_cutoff < 1:
            raise ValueError(f"summary rank_cutoff must be at least 1, got {self.rank_cutoff!r}")
        values = [*self.recall.values(), *self.all_covered.values(), self.ndcg, self.mrr]
        if any(not math.isfinite(value) or value < 0.0 or value > 1.0 for value in values):
            raise ValueError("summary metric values must be finite fractions from 0 to 1")


def first_support_rank(fact: GoldFact, ranked: Sequence[RankedSpan]) -> int | None:
    """Return the first rank where one support alternative of ``fact`` is fully covered, or ``None``.

    Ported from the benchmark evaluation code. For one alternative, each span is covered at the first rank of a
    passage that contains it, and the alternative is complete at the largest of these ranks. The fact is
    covered at the smallest completion rank over its alternatives.

    :param fact: Gold fact with its support alternatives.
    :param ranked: Ranked passages, best first.
    :return: A rank from 1, or ``None`` when no alternative is complete.
    """
    earliest: int | None = None
    for spans in fact.support:
        # Find the first passage that covers each span; one span never covered fails the alternative.
        span_ranks: list[int] = []
        for span in spans:
            rank = next((index for index, passage in enumerate(ranked, 1) if _covers(passage, span)), None)
            if rank is None:
                break
            span_ranks.append(rank)
        if len(span_ranks) != len(spans):
            continue

        # Keep the earliest completion over the alternatives.
        completed_at = max(span_ranks)
        earliest = completed_at if earliest is None else min(earliest, completed_at)
    return earliest


def score_question(question: EvalQuestion, ranked: Sequence[RankedSpan]) -> QuestionScore:
    """Score one question against its ranked pool.

    :param question: Question with at least one gold fact.
    :param ranked: Its ranked passages, best first.
    :return: The first-cover rank of each fact.
    :raises ValueError: The question has no gold fact.
    """
    if not question.facts:
        raise ValueError(f"question {question.query_id!r} has no gold fact, so it has no recall to score")
    return QuestionScore(
        query_id=question.query_id,
        fact_ranks=tuple(first_support_rank(fact, ranked) for fact in question.facts),
    )


def score_run(
    questions: Sequence[EvalQuestion], rankings: Mapping[str, Sequence[RankedSpan]]
) -> tuple[list[QuestionScore], int]:
    """Score every question that has gold facts; leave out the others, as the benchmark evaluation does.

    :param questions: Questions to score.
    :param rankings: Ranked passages by ``query_id``; every question must have one.
    :return: The scores, in question order, and the number of questions left out (no gold fact).
    :raises KeyError: A question has no ranking (check with ``select_rankings`` first).
    """
    scores = [score_question(question, rankings[question.query_id]) for question in questions if question.facts]
    return scores, len(questions) - len(scores)


def summarize(
    scores: Sequence[QuestionScore],
    *,
    skipped: int = 0,
    cutoffs: Sequence[int] = defaults.EVAL_CUTOFFS,
    rank_cutoff: int = defaults.EVAL_RANK_CUTOFF,
) -> RetrievalSummary:
    """Average the question scores into R@k, All@k, nDCG and MRR.

    :param scores: Question scores from :func:`score_run`.
    :param skipped: Questions left out for having no gold fact, reported as they are.
    :param cutoffs: Cutoffs k of R@k and All@k.
    :param rank_cutoff: Cutoff of nDCG and MRR.
    :return: The mean of each metric over the questions.
    :raises ValueError: No question to score, or a cutoff below 1.
    """
    # Refuse an empty set: a mean over no question is not a recall of zero.
    if not scores:
        raise ValueError("no question with gold facts to score: check the question file and the split")
    if min([*cutoffs, rank_cutoff]) < 1:
        raise ValueError(f"cutoffs must be 1 or more, got {list(cutoffs)} and {rank_cutoff}")

    # Average each metric over the questions, with fsum as the benchmark evaluation code does.
    count = len(scores)
    return RetrievalSummary(
        questions=count,
        skipped=skipped,
        recall=MappingProxyType(
            {cutoff: math.fsum(score.recall_at(cutoff) for score in scores) / count for cutoff in cutoffs}
        ),
        all_covered=MappingProxyType(
            {cutoff: sum(score.all_covered_at(cutoff) for score in scores) / count for cutoff in cutoffs}
        ),
        rank_cutoff=rank_cutoff,
        ndcg=math.fsum(score.ndcg_at(rank_cutoff) for score in scores) / count,
        mrr=math.fsum(score.reciprocal_rank_at(rank_cutoff) for score in scores) / count,
    )


def _covers(passage: RankedSpan, span: GoldSpan) -> bool:
    """Return whether a passage contains a gold span of the same source document version."""
    return (
        passage.source_id == span.source_id
        and passage.source_version == span.source_version
        and passage.start <= span.start
        and passage.end >= span.end
    )


def normalize_answer(text: str) -> str:
    """Normalise an answer with the SQuAD rule of the benchmark reader check.

    The order is fixed: lowercase, then remove every punctuation character, then remove the articles
    ``a``, ``an`` and ``the`` as whole words, then collapse runs of whitespace to single spaces.

    :param text: Raw answer text.
    :return: The normalised text, without surrounding whitespace.
    """
    # Lowercase first, so case never decides a match.
    lowered = text.lower()

    # Remove punctuation, which also joins words a separator such as a hyphen kept apart.
    without_punctuation = "".join(char for char in lowered if char not in string.punctuation)

    # Remove the articles as whole words, never as part of another word such as "theory".
    without_articles = _ARTICLES_RE.sub(" ", without_punctuation)

    # Collapse any run of whitespace to one space and trim the ends.
    return " ".join(without_articles.split())


def exact_match(prediction: str, gold_answers: Sequence[str]) -> int:
    """Return 1 when the prediction matches any gold answer after normalisation, else 0.

    :param prediction: Predicted answer.
    :param gold_answers: Gold answers and aliases; at least one.
    :return: 1 or 0.
    :raises ValueError: No gold answer.
    """
    # Refuse an empty list: an answer cannot match nothing, and a silent 0 would hide a broken gold file.
    if not gold_answers:
        raise ValueError("exact_match needs at least one gold answer")
    normalized = normalize_answer(prediction)
    return int(any(normalized == normalize_answer(gold) for gold in gold_answers))


def _token_f1(prediction: str, gold: str) -> float:
    """Token-level F1 between one prediction and one gold answer, after normalisation."""
    prediction_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()

    # Two empty answers match exactly; one empty and one non-empty share nothing.
    if not prediction_tokens or not gold_tokens:
        return float(prediction_tokens == gold_tokens)

    # The shared tokens are the multiset intersection, counted with multiplicity.
    shared = sum((Counter(prediction_tokens) & Counter(gold_tokens)).values())
    if shared == 0:
        return 0.0
    precision = shared / len(prediction_tokens)
    recall = shared / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def token_f1(prediction: str, gold_answers: Sequence[str]) -> float:
    """Return the best token F1 of the prediction over the gold answers.

    :param prediction: Predicted answer.
    :param gold_answers: Gold answers and aliases; at least one.
    :return: The highest pairwise token F1.
    :raises ValueError: No gold answer.
    """
    # Refuse an empty list: the best over nothing is not a score.
    if not gold_answers:
        raise ValueError("token_f1 needs at least one gold answer")
    return max(_token_f1(prediction, gold) for gold in gold_answers)


def answer_contained(gold_answers: Sequence[str], passages: Sequence[str]) -> bool:
    """Return whether a normalised gold answer appears in the normalised joined passages.

    An empty gold answer, or one that normalises to empty, never counts as contained: an empty string
    is a substring of every context, so it would report every answer as in context.

    :param gold_answers: Gold answers and aliases.
    :param passages: Passage texts shown to the reader.
    :return: ``True`` when at least one gold answer is a substring of the passages.
    """
    # Join the passages into one normalised context, and normalise the non-empty gold answers.
    normalized_context = normalize_answer(" ".join(passages))
    normalized_answers = [normalize_answer(answer) for answer in gold_answers if answer]

    # The guard skips answers that normalise to empty, which would match any context.
    return any(answer and answer in normalized_context for answer in normalized_answers)
