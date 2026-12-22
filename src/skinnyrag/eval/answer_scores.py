"""Score the answers of a run file: EM, token F1, abstentions, citation errors and answer-in-context.

A run made with ``skinnyrag run --generate`` holds one answer per question, next to its ranked pool. The gold
answers come from ``gold_answers.jsonl``, which ``skinnyrag prepare`` writes next to ``questions.jsonl``.

The passages the model saw are rebuilt from the stored ranking: the first ``passages`` entries of the pool. They
tell whether the gold evidence was shown, which splits abstentions and answers into the expected and the
suspicious ones:

- a *false abstention* is an abstention while every gold fact was in the passages shown;
- an *unsupported answer* is an answer while at least one gold fact was missing from the passages shown.
"""

import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from skinnyrag import defaults
from skinnyrag.answers import strip_citations
from skinnyrag.eval.bootstrap import Interval, paired_bootstrap
from skinnyrag.eval.corpus_files import CorpusFiles, first_documents
from skinnyrag.eval.metrics import answer_contained, exact_match, first_support_rank, token_f1
from skinnyrag.eval.runs import EvalQuestion, RankedSpan, json_rows
from skinnyrag.prompts import CITED_PROMPT_VERSIONS, SHORT_ANSWER_PROMPT_VERSIONS, WHOLE_DOCUMENT_PROMPT_VERSIONS

__all__ = [
    "AnswerScore",
    "AnswerSummary",
    "RunAnswer",
    "answer_parse_failed",
    "extract_answer",
    "read_answers",
    "read_gold_answers",
    "score_answers",
    "summarize_answers",
]

ANSWER_MARKER = "Answer:"
"""HippoRAG 2's answer marker: ``hipporag_qa_v1`` replies end with the reasoning, then ``Answer: ...``."""


@dataclass(frozen=True, slots=True)
class RunAnswer:
    """The answer of one question, as written in a run file by ``skinnyrag run --generate``.

    :param query_id: Question identifier.
    :param text: Raw answer text, citations included.
    :param prompt_version: Prompt the answer was generated with.
    :param passages: The ``--passages`` value: how many passages of the pool the model was given.
    :param abstained: Whether the answer is the abstention sentence.
    :param citation_error: Whether a cited answer cites nothing valid or uses a malformed marker.
    :param finish_reason: Why the model stopped; ``"length"`` means the answer was cut by the token budget.
    :param failed: Whether the provider gave no answer (the line holds a ``generation_error``); the empty answer
        scores 0.
    """

    query_id: str
    text: str
    prompt_version: str
    passages: int
    abstained: bool
    citation_error: bool
    finish_reason: str | None
    failed: bool


@dataclass(frozen=True, slots=True)
class AnswerScore:
    """The scores of one answer.

    :param query_id: Question identifier.
    :param exact_match: 1 or 0, or ``None`` when the question has no gold answer.
    :param f1: Best token F1 over the gold answers, or ``None`` when the question has no gold answer.
    :param abstained: Whether the model abstained; an abstention scores 0 in EM and F1.
    :param evidence_shown: Whether every gold fact was in the passages shown, or ``None`` when the question has
        no gold fact.
    :param answer_in_context: Whether a gold answer appears in the passages shown, or ``None`` when the corpus
        or the gold answers are not available.
    :param citation_error: Whether the cited answer has a citation error.
    :param truncated: Whether the answer was cut by the token budget.
    :param parse_failed: Whether a ``hipporag_qa_v1`` reply has no ``Answer:`` marker, so its whole text is scored.
    :param generation_failed: Whether the provider gave no answer; EM and F1 are then 0.
    """

    query_id: str
    exact_match: int | None
    f1: float | None
    abstained: bool
    evidence_shown: bool | None
    answer_in_context: bool | None
    citation_error: bool
    truncated: bool
    parse_failed: bool
    generation_failed: bool


@dataclass(frozen=True, slots=True)
class AnswerSummary:
    """The answer metrics of a run, averaged over its questions.

    EM and F1 count an abstention and a failed generation as 0. Their ``answered_`` variants leave both out.

    :param questions: Questions with an answer.
    :param with_gold: Questions with at least one gold answer; EM and F1 are averaged over them.
    :param exact_match: Mean EM with its 95 % bootstrap interval, or ``None`` without gold answers.
    :param f1: Mean F1 with its 95 % bootstrap interval, or ``None`` without gold answers.
    :param answered_exact_match: Mean EM over the answers that are not abstentions, or ``None``.
    :param answered_f1: Mean F1 over the answers that are not abstentions, or ``None``.
    :param abstentions: Number of abstentions.
    :param false_abstentions: Abstentions while every gold fact was shown.
    :param unsupported_answers: Answers while at least one gold fact was not shown.
    :param citation_errors: Answers with a citation error.
    :param truncated: Answers cut by the token budget.
    :param parse_failures: ``hipporag_qa_v1`` replies without an ``Answer:`` marker.
    :param generation_failures: Questions the provider gave no answer for (``generation_error`` in the run file).
    :param answer_in_context: Share of the questions with gold answers whose answer is in the passages shown, or
        ``None`` when the corpus is not available.
    """

    questions: int
    with_gold: int
    exact_match: Interval | None
    f1: Interval | None
    answered_exact_match: float | None
    answered_f1: float | None
    abstentions: int
    false_abstentions: int
    unsupported_answers: int
    citation_errors: int
    truncated: int
    parse_failures: int
    answer_in_context: float | None
    generation_failures: int


def read_answers(path: Path) -> dict[str, RunAnswer]:
    """Read the answers of a run file, by question.

    :param path: Run JSONL written by ``skinnyrag run``.
    :return: For each ``query_id``, its answer; empty when the run was made without ``--generate``.
    :raises ValueError: Only some lines hold an answer, or an answer field has the wrong type.
    """
    answers: dict[str, RunAnswer] = {}
    lines_without_answer = 0
    for line_number, row in json_rows(path):
        where = f"{path} line {line_number}"

        # A line without an answer field comes from a retrieval-only run.
        if "answer" not in row:
            lines_without_answer += 1
            continue
        query_id, text, prompt_version = row.get("query_id"), row.get("answer"), row.get("prompt_version")
        passages = row.get("passages")
        if not isinstance(query_id, str) or not isinstance(text, str) or not isinstance(prompt_version, str):
            raise ValueError(f"{where}: query_id, answer and prompt_version must be strings")
        if type(passages) is not int or passages < 0:
            raise ValueError(f"{where}: passages must be an integer of 0 or more")
        finish_reason = row.get("finish_reason")
        answers[query_id] = RunAnswer(
            query_id=query_id,
            text=text,
            prompt_version=prompt_version,
            passages=passages,
            abstained=row.get("abstained") is True,
            citation_error=row.get("citation_error") is True,
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
            failed=isinstance(row.get("generation_error"), str),
        )

    # A run with answers on some lines only was cut or merged by hand; its averages would mean nothing.
    if answers and lines_without_answer:
        raise ValueError(
            f"{path}: {len(answers)} lines hold an answer and {lines_without_answer} do not: "
            "run --generate again on every question"
        )
    return answers


def read_gold_answers(path: Path) -> dict[str, tuple[str, ...]]:
    """Read ``gold_answers.jsonl``: every answer that counts as correct, by question.

    :param path: File written by ``skinnyrag prepare`` next to ``questions.jsonl``.
    :return: For each ``query_id``, its gold answers, possibly empty.
    :raises ValueError: A line has no ``query_id`` or no list of strings, or a ``query_id`` appears twice.
    """
    gold: dict[str, tuple[str, ...]] = {}
    for line_number, row in json_rows(path):
        query_id, answers = row.get("query_id"), row.get("gold_answers")
        if not isinstance(query_id, str) or not query_id:
            raise ValueError(f"{path} line {line_number}: query_id must be a non-empty string")
        if not isinstance(answers, list) or not all(isinstance(answer, str) for answer in answers):
            raise ValueError(f"{path} line {line_number}: gold_answers must be a list of strings")
        if query_id in gold:
            raise ValueError(f"{path} line {line_number}: query_id {query_id!r} appears twice")
        gold[query_id] = tuple(answers)
    return gold


def extract_answer(answer: RunAnswer) -> str:
    """Return the part of the answer text that is scored against the gold answers.

    A short-answer prompt is scored on its whole reply. A cited-answer prompt is scored without its citation
    markers, and an abstention is scored as an empty answer, so it never matches. A ``hipporag_qa_v1`` reply is
    parsed as HippoRAG 2 parses it: the text between the first and the second ``Answer:``, or the whole reply
    when it has no marker. A ``hyperaddress_qa_v1`` reply is scored on its first line, as HyperAddress does.

    :param answer: The answer read from the run file.
    :return: The text to score.
    :raises ValueError: The prompt version is unknown to the scorer.
    """
    if answer.prompt_version in SHORT_ANSWER_PROMPT_VERSIONS:
        return answer.text.strip()
    if answer.prompt_version in CITED_PROMPT_VERSIONS:
        return "" if answer.abstained else strip_citations(answer.text)
    if answer.prompt_version == defaults.HYPERADDRESS_PROMPT_VERSION:
        return answer.text.strip().split("\n")[0]
    if answer.prompt_version in WHOLE_DOCUMENT_PROMPT_VERSIONS:
        parts = answer.text.split(ANSWER_MARKER)
        return parts[1].strip() if len(parts) > 1 else answer.text
    known = ", ".join(sorted(SHORT_ANSWER_PROMPT_VERSIONS | CITED_PROMPT_VERSIONS | WHOLE_DOCUMENT_PROMPT_VERSIONS))
    raise ValueError(f"cannot score answers of prompt version {answer.prompt_version!r}: known versions are {known}")


def answer_parse_failed(answer: RunAnswer) -> bool:
    """Return whether a ``hipporag_qa_v1`` reply has no ``Answer:`` marker; other prompts never fail to parse.

    A failed generation has no reply to parse, so it is not a parse failure.
    """
    return (
        not answer.failed
        and answer.prompt_version == defaults.HIPPORAG_PROMPT_VERSION
        and ANSWER_MARKER not in answer.text
    )


def score_answers(
    questions: Sequence[EvalQuestion],
    rankings: Mapping[str, tuple[RankedSpan, ...]],
    answers: Mapping[str, RunAnswer],
    gold: Mapping[str, tuple[str, ...]] | None,
    corpus_dir: Path | None,
) -> list[AnswerScore]:
    """Score the answer of every question.

    :param questions: Questions to score, in file order.
    :param rankings: Ranked pool of each question; the first ``answer.passages`` entries were shown.
    :param answers: Answer of each question.
    :param gold: Gold answers of each question, or ``None`` when ``gold_answers.jsonl`` is absent.
    :param corpus_dir: Folder of the corpus files, to rebuild the passages shown for answer-in-context, or
        ``None`` to leave answer-in-context out.
    :return: One score per question, in question order.
    :raises ValueError: A question has no answer, or a corpus file does not match the run.
    """
    missing = [question.query_id for question in questions if question.query_id not in answers]
    if missing:
        raise ValueError(
            f"the run has no answer for {len(missing)} of {len(questions)} questions (first: {missing[0]!r}): "
            "run --generate on every question of the split"
        )

    # Read each corpus document once; a run of 1,000 questions shows the same documents many times.
    corpus = CorpusFiles(corpus_dir) if corpus_dir is not None else None
    scores: list[AnswerScore] = []
    for question in questions:
        answer = answers[question.query_id]
        shown = _shown_spans(rankings[question.query_id], answer.passages, answer.prompt_version)

        # EM and F1 against the gold answers, when the question has any.
        gold_answers = gold.get(question.query_id, ()) if gold is not None else ()
        prediction = extract_answer(answer)
        match = exact_match(prediction, gold_answers) if gold_answers else None
        f1 = token_f1(prediction, gold_answers) if gold_answers else None
        if answer.failed and gold_answers:
            match, f1 = 0, 0.0

        # Was the evidence shown? Every gold fact must be covered within the passages shown.
        evidence_shown = None
        if question.facts:
            evidence_shown = all(first_support_rank(fact, shown) is not None for fact in question.facts)

        # Was a gold answer in the passages shown? This needs the corpus texts.
        in_context = None
        if corpus is not None and gold_answers:
            texts = [corpus.text(span.source_id, span.source_version)[span.start : span.end] for span in shown]
            in_context = answer_contained(gold_answers, texts)
        scores.append(
            AnswerScore(
                query_id=question.query_id,
                exact_match=match,
                f1=f1,
                abstained=answer.abstained,
                evidence_shown=evidence_shown,
                answer_in_context=in_context,
                citation_error=answer.citation_error,
                truncated=answer.finish_reason == "length",
                parse_failed=answer_parse_failed(answer),
                generation_failed=answer.failed,
            )
        )
    return scores


def summarize_answers(scores: Sequence[AnswerScore]) -> AnswerSummary:
    """Average the answer scores of a run.

    :param scores: Scores from :func:`score_answers`, in question order (the order fixes the bootstrap draws).
    :return: The summary.
    :raises ValueError: No score.
    """
    if not scores:
        raise ValueError("no answer to summarize: the run and the split share no question")

    # EM and F1 over the questions with gold answers, with the same bootstrap as compare.
    graded = [score for score in scores if score.exact_match is not None and score.f1 is not None]
    exact_values = [float(score.exact_match) for score in graded if score.exact_match is not None]
    f1_values = [score.f1 for score in graded if score.f1 is not None]
    answered = [score for score in graded if not score.abstained and not score.generation_failed]

    # Answer-in-context is known for every graded question, or for none (no corpus).
    in_context = [score.answer_in_context for score in graded if score.answer_in_context is not None]
    return AnswerSummary(
        questions=len(scores),
        with_gold=len(graded),
        exact_match=paired_bootstrap(exact_values) if exact_values else None,
        f1=paired_bootstrap(f1_values) if f1_values else None,
        answered_exact_match=_mean([float(score.exact_match or 0) for score in answered]),
        answered_f1=_mean([score.f1 or 0.0 for score in answered]),
        abstentions=sum(score.abstained for score in scores),
        false_abstentions=sum(score.abstained and score.evidence_shown is True for score in scores),
        unsupported_answers=sum(
            not score.abstained and not score.generation_failed and score.evidence_shown is False for score in scores
        ),
        citation_errors=sum(score.citation_error for score in scores),
        truncated=sum(score.truncated for score in scores),
        parse_failures=sum(score.parse_failed for score in scores),
        answer_in_context=_mean([float(value) for value in in_context]) if graded and in_context else None,
        generation_failures=sum(score.generation_failed for score in scores),
    )


def _shown_spans(ranked: Sequence[RankedSpan], passages: int, prompt_version: str) -> tuple[RankedSpan, ...]:
    """Return the spans the model saw: the ranked passages, or their whole documents for a whole-document prompt.

    ``run --generate`` gives a whole-document prompt the whole source documents of the first ``passages``
    distinct documents of the pool. A whole document is a span from 0 to a bound past the end of any document,
    so a gold span anywhere in it is covered, and cutting the corpus text with it returns the whole text.

    :param ranked: The whole ranked pool, best first.
    :param passages: Number of passages (or documents) shown, as recorded with the answer.
    :param prompt_version: Prompt the answer was generated with.
    :return: The spans shown, in rank order.
    """
    if prompt_version not in WHOLE_DOCUMENT_PROMPT_VERSIONS:
        return tuple(ranked[:passages])
    documents: dict[tuple[str, str], RankedSpan] = {}
    for span in first_documents(ranked, passages):
        key = (span.source_id, span.source_version)
        if key not in documents:
            documents[key] = RankedSpan(span.passage_id, span.source_id, span.source_version, 0, sys.maxsize)
    return tuple(documents.values())


def _mean(values: Sequence[float]) -> float | None:
    """Return the mean of the values, or ``None`` for no value."""
    return sum(values) / len(values) if values else None
