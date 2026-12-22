"""Read question files and run files for the evaluation, and refuse inputs that would give wrong numbers.

A question file is the ``questions.jsonl`` written by ``skinnyrag prepare``: one question per line, with its
gold facts. A run file is the JSONL written by ``skinnyrag run``: one line per question, with ``ranked``, the
whole ranked pool and the span of each passage. Both readers check their input. A missing question or a broken
ranking raises an error; it never becomes a recall of zero.
"""

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skinnyrag.eval.question_sets import QuestionSet

__all__ = [
    "EvalQuestion",
    "GoldFact",
    "GoldSpan",
    "RankedSpan",
    "json_rows",
    "read_questions",
    "read_run",
    "select_rankings",
]

_SPLITS = frozenset(member.value for member in QuestionSet)


@dataclass(frozen=True, slots=True)
class GoldSpan:
    """The place of one piece of gold evidence: characters ``start`` to ``end`` of one source document version.

    :param source_id: Source document identifier, for example ``"b6c5591b3e17.md"``.
    :param source_version: Version of that document (a hash of its text).
    :param start: First character of the span.
    :param end: Character after the last one (end-exclusive).
    """

    source_id: str
    source_version: str
    start: int
    end: int

    def __post_init__(self) -> None:
        """Refuse an empty identifier or an impossible span."""
        if not self.source_id or not self.source_version:
            raise ValueError("gold span source_id and source_version must be non-empty strings")
        if type(self.start) is not int or type(self.end) is not int or self.start < 0 or self.end < self.start:
            raise ValueError(f"gold span [{self.start}, {self.end}) must have integer start >= 0 and end >= start")


@dataclass(frozen=True, slots=True)
class GoldFact:
    """One gold fact of a question.

    The fact is covered when every span of one of its alternatives is covered. Most facts have one
    alternative of one span; some accept several sentences, any one of which is enough.

    :param fact_id: Identifier of the fact, unique within the question.
    :param support: The alternatives. Each alternative is a group of spans that must all be covered.
    """

    fact_id: str
    support: tuple[tuple[GoldSpan, ...], ...]

    def __post_init__(self) -> None:
        """Refuse an empty fact id or a fact with no support alternatives."""
        if not self.fact_id:
            raise ValueError("gold fact fact_id must be a non-empty string")
        if not self.support or any(not alternative for alternative in self.support):
            raise ValueError(f"gold fact {self.fact_id!r} needs at least one non-empty support alternative")


@dataclass(frozen=True, slots=True)
class EvalQuestion:
    """One question of a question file, as the evaluation needs it.

    :param query_id: Question identifier.
    :param split: Name of the question set: ``"test"``, ``"dev"`` or ``"select"``.
    :param facts: Gold facts. Empty for an unanswerable question, which the metrics leave out.
    """

    query_id: str
    split: str
    facts: tuple[GoldFact, ...]

    def __post_init__(self) -> None:
        """Refuse an empty query id or an unknown split."""
        if not self.query_id:
            raise ValueError("question query_id must be a non-empty string")
        if self.split not in _SPLITS:
            raise ValueError(f"question split must be 'test', 'dev' or 'select', got {self.split!r}")


@dataclass(frozen=True, slots=True)
class RankedSpan:
    """One passage of a ranked pool, as written in a run file (no text).

    :param passage_id: Passage identifier in the index.
    :param source_id: Source document of the passage.
    :param source_version: Version of that document.
    :param start: First character of the passage in the document.
    :param end: Character after the last one (end-exclusive).
    """

    passage_id: str
    source_id: str
    source_version: str
    start: int
    end: int

    def __post_init__(self) -> None:
        """Refuse empty identifiers or an impossible span."""
        if not self.passage_id or not self.source_id or not self.source_version:
            raise ValueError("ranked passage identifiers must be non-empty strings")
        if type(self.start) is not int or type(self.end) is not int or self.start < 0 or self.end < self.start:
            raise ValueError(f"ranked span [{self.start}, {self.end}) must have integer start >= 0 and end >= start")


def read_questions(path: Path) -> list[EvalQuestion]:
    """Read every question of a question file.

    :param path: ``questions.jsonl`` written by ``skinnyrag prepare``.
    :return: The questions, in file order.
    :raises ValueError: A row is not a valid question, or a ``query_id`` appears twice.
    """
    questions: list[EvalQuestion] = []
    seen: set[str] = set()
    for line_number, row in json_rows(path):
        question = _parse_question(row, f"{path} line {line_number}")
        if question.query_id in seen:
            raise ValueError(f"{path} line {line_number}: query_id {question.query_id!r} appears twice")
        seen.add(question.query_id)
        questions.append(question)
    return questions


def read_run(path: Path) -> dict[str, tuple[RankedSpan, ...]]:
    """Read the ranked pools of a run file, by question.

    :param path: Run JSONL written by ``skinnyrag run``.
    :return: For each ``query_id``, its ranked passages, best first.
    :raises ValueError: A line has no ``ranked`` list, the ranks are not 1, 2, 3…, a ``query_id`` appears twice,
        or one passage id has two different spans in the file.
    """
    rankings: dict[str, tuple[RankedSpan, ...]] = {}
    spans_by_passage: dict[str, RankedSpan] = {}
    for line_number, row in json_rows(path):
        where = f"{path} line {line_number}"

        # Each line names one question once.
        query_id = row.get("query_id")
        if not isinstance(query_id, str) or not query_id:
            raise ValueError(f"{where}: query_id must be a non-empty string")
        if query_id in rankings:
            raise ValueError(f"{where}: query_id {query_id!r} appears twice in the run")
        entries = row.get("ranked")
        if not isinstance(entries, list):
            raise ValueError(
                f"{where}: no 'ranked' list. Write the run again with this version of skinnyrag run, "
                "which records the span of every ranked passage"
            )

        # Ranks must be 1, 2, 3… in order, and one passage id must keep one span across the file.
        ranking: list[RankedSpan] = []
        for position, entry in enumerate(entries, 1):
            if not isinstance(entry, dict):
                raise ValueError(f"{where}: ranked passage {position} must have rank {position}")
            rank = entry.get("rank")
            if type(rank) is not int or rank != position:
                raise ValueError(f"{where}: ranked passage {position} must have rank {position}")
            passage = RankedSpan(
                passage_id=_text(entry, "passage_id", where),
                source_id=_text(entry, "source_id", where),
                source_version=_text(entry, "source_version", where),
                start=_offset(entry, "start", where),
                end=_offset(entry, "end", where),
            )
            known = spans_by_passage.setdefault(passage.passage_id, passage)
            if known != passage:
                raise ValueError(f"{where}: passage {passage.passage_id!r} has two different spans in the run")
            ranking.append(passage)
        rankings[query_id] = tuple(ranking)
    return rankings


def select_rankings(
    questions: list[EvalQuestion],
    rankings: Mapping[str, tuple[RankedSpan, ...]],
    *,
    split: str | None,
    run_name: str,
) -> tuple[list[EvalQuestion], dict[str, tuple[RankedSpan, ...]]]:
    """Keep the questions of one split and pair each with its ranking.

    :param questions: Every question of the question file.
    :param rankings: Rankings read by :func:`read_run`. It may hold questions of another split.
    :param split: ``"test"``, ``"dev"`` or ``"select"`` to keep only that split, or ``None`` for every question.
    :param run_name: Name of the run file, for the error messages.
    :return: The kept questions, in file order, and the ranking of each by ``query_id``.
    :raises ValueError: The run holds a question that is not in the question file, or a kept question has
        no ranking.
    """
    # A question unknown to the question file means the two files do not belong together.
    known_ids = {question.query_id for question in questions}
    unknown = sorted(query_id for query_id in rankings if query_id not in known_ids)
    if unknown:
        raise ValueError(
            f"{run_name} holds {len(unknown)} questions that are not in the question file (first: {unknown[0]!r}): "
            "give the question file the run was made from"
        )

    # Every kept question needs a ranking.
    kept = [question for question in questions if split is None or question.split == split]
    missing = [question.query_id for question in kept if question.query_id not in rankings]
    if missing:
        raise ValueError(
            f"{run_name} has no ranking for {len(missing)} of {len(kept)} questions (first: {missing[0]!r}): "
            "run every question of the split, or choose the split with --split"
        )
    return kept, {question.query_id: rankings[question.query_id] for question in kept}


def json_rows(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield ``(line number, object)`` for each non-blank line of a JSONL file; refuse non-objects."""
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path} line {line_number}: not valid JSON ({error.msg})") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path} line {line_number}: expected one JSON object per line")
            yield line_number, row


def _parse_question(row: dict[str, Any], where: str) -> EvalQuestion:
    """Build one question from a parsed row, checking every field the metrics read.

    :param row: One parsed line of a question file.
    :param where: File and line, for the error messages.
    :return: The question.
    :raises ValueError: A field is missing or has the wrong type, or two facts share an id.
    """
    # Check the identifier, the split and the list of facts.
    query_id = _text(row, "query_id", where)
    split = row.get("split")
    if split not in _SPLITS:
        raise ValueError(
            f"{where}: split must be 'test', 'dev' or 'select', got {split!r}: "
            "prepare the question file again with `skinnyrag prepare`"
        )
    raw_facts = row.get("facts")
    if not isinstance(raw_facts, list):
        raise ValueError(f"{where}: facts must be a list (empty for an unanswerable question)")

    # Each fact needs an id and at least one non-empty group of valid spans.
    facts: list[GoldFact] = []
    for raw_fact in raw_facts:
        if not isinstance(raw_fact, dict):
            raise ValueError(f"{where}: each fact must be a JSON object")
        alternatives = raw_fact.get("support")
        if not isinstance(alternatives, list) or not alternatives:
            raise ValueError(f"{where}: each fact needs a non-empty 'support' list")
        support: list[tuple[GoldSpan, ...]] = []
        for alternative in alternatives:
            if not isinstance(alternative, list) or not alternative:
                raise ValueError(f"{where}: each support alternative must be a non-empty list of spans")
            support.append(tuple(_gold_span(span, where) for span in alternative))
        facts.append(GoldFact(fact_id=_text(raw_fact, "fact_id", where), support=tuple(support)))
    if len({fact.fact_id for fact in facts}) != len(facts):
        raise ValueError(f"{where}: two facts share one fact_id")
    return EvalQuestion(query_id=query_id, split=split, facts=tuple(facts))


def _gold_span(span: object, where: str) -> GoldSpan:
    """Build one gold span, refusing an empty or reversed range."""
    if not isinstance(span, dict):
        raise ValueError(f"{where}: each gold span must be a JSON object")
    gold = GoldSpan(
        source_id=_text(span, "source_id", where),
        source_version=_text(span, "source_version", where),
        start=_offset(span, "start", where),
        end=_offset(span, "end", where),
    )
    if gold.end <= gold.start:
        raise ValueError(f"{where}: gold span end ({gold.end}) must be after its start ({gold.start})")
    return gold


def _text(record: Mapping[str, Any], key: str, where: str) -> str:
    """Return a non-empty string field, or raise an error that names it."""
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where}: {key} must be a non-empty string")
    return value


def _offset(record: Mapping[str, Any], key: str, where: str) -> int:
    """Return a character offset (an int of 0 or more, not a bool), or raise an error that names it."""
    value = record.get(key)
    if type(value) is not int or value < 0:
        raise ValueError(f"{where}: {key} must be an integer of 0 or more")
    return value
