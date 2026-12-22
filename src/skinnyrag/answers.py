"""Context assembly and citation checks for cited answers (prompt ``rag_v1``), and the options of a reader.

Passages overlap by up to 64 tokens, so the top 10 can repeat text. Before the call, the parts of a passage that
an earlier passage of the same source already shows are removed: each part of a source is shown once, in rank
order of first appearance. Each passage that still shows text gets a number, ``[1]``, ``[2]`` … in
rank order, and the model cites those numbers.

After the call, :func:`check_citations` reads the ``[n]`` markers back. It flags an answer that cites nothing, a
number that was not shown, or a marker such as ``[1, 2]``; it never raises. The check proves what the model was
shown, not that the answer follows from it. :func:`read_citations` adds the result to a generated answer.

A generator you write yourself can use the same steps as the built-in chat client: build the messages with
:func:`skinnyrag.prompts.build_messages`, call your API, then pass the reply and the blocks to
:func:`read_citations`. :class:`ReaderOptions` reads the optional settings a generator may carry.
"""

import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Self

from skinnyrag import defaults
from skinnyrag.types import GeneratedText, Generator, Hit, Passage

__all__ = [
    "AnswerContext",
    "CitationCheck",
    "ContextBlock",
    "ReaderOptions",
    "assemble_context",
    "check_citations",
    "is_abstention",
    "read_citations",
    "strip_citations",
]

logger = logging.getLogger(__name__)

_CITATION_RE = re.compile(r"\[(\d+)\]")
"""A valid citation: one passage number in square brackets, for example ``[3]``."""

_MALFORMED_CITATION_RE = re.compile(r"\[[\s\d,;\-\u2013]*\d[\s\d,;\-\u2013]*\]")
"""Brackets holding only numbers, spaces and separators (comma, semicolon, hyphen, en dash), such as ``[1, 2]``,
``[1-3]`` or ``[ 3 ]``, once the valid citations are removed."""


@dataclass(frozen=True, slots=True)
class ContextBlock:
    """One numbered passage as the model sees it.

    :param number: The number the model cites, from 1, in rank order.
    :param passage_index: Position of the passage in the list given to :func:`assemble_context`.
    :param spans: The ``(start, end)`` source ranges shown, in source order; more than one when an earlier
        passage already showed the middle of this one.
    :param text: The text shown: the ranges' text, joined by `` … `` when there are several.
    """

    number: int
    passage_index: int
    spans: tuple[tuple[int, int], ...]
    text: str


@dataclass(frozen=True, slots=True)
class AnswerContext:
    """What the model would receive for one question, built without any call (``SkinnyRAG.build_context``).

    :param question: Question text.
    :param prompt_version: Prompt the messages were built with.
    :param hits: The passages given to the generator, in rank order.
    :param blocks: The numbered blocks shown (cited-answer prompts); empty for a short-answer prompt.
    :param messages: The chat messages, as ``(role, content)`` pairs in order.
    :param estimated_tokens: Rough size of the messages: their characters divided by 4. It is an estimate, not a
        count by the model's tokenizer.
    """

    question: str
    prompt_version: str
    hits: tuple[Hit, ...]
    blocks: tuple[ContextBlock, ...]
    messages: tuple[tuple[str, str], ...]
    estimated_tokens: int


@dataclass(frozen=True, slots=True)
class CitationCheck:
    """What the ``[n]`` markers of one answer name.

    :param passage_indexes: Positions (in the passage list) of the cited passages, in first-cited order,
        each once. Numbers that were not shown are left out.
    :param error: ``True`` when an answer that is not the abstention cites nothing, cites a number that was not
        shown, or has a malformed marker.
    """

    passage_indexes: tuple[int, ...]
    error: bool


def _uncovered(start: int, end: int, shown: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return the parts of ``[start, end)`` that no range in ``shown`` covers, in source order."""
    ranges: list[tuple[int, int]] = []
    for left, right in sorted(shown):
        if right <= start or left >= end:
            continue
        if start < left:
            ranges.append((start, left))
        start = max(start, right)
    if start < end:
        ranges.append((start, end))
    return ranges


def assemble_context(passages: Sequence[Passage]) -> tuple[ContextBlock, ...]:
    """Build the numbered blocks: the passages in rank order, each part of a source shown only once.

    :param passages: Passages in rank order.
    :return: One block per passage that still shows text, numbered from 1. A passage whose whole range an
        earlier passage of the same source already shows gets no block and no number.
    """
    shown_by_source: dict[tuple[str, str], list[tuple[int, int]]] = {}
    blocks: list[ContextBlock] = []
    for passage_index, passage in enumerate(passages):
        # Keep only the parts of this passage that no earlier passage of the same source showed.
        shown = shown_by_source.setdefault((passage.source_id, passage.source_version), [])
        ranges = _uncovered(passage.start, passage.end, shown)
        pieces = [passage.text[left - passage.start : right - passage.start].strip() for left, right in ranges]
        kept = [(span, piece) for span, piece in zip(ranges, pieces, strict=True) if piece]

        # Record every range as shown, then number the passage if it still shows text.
        shown.extend(ranges)
        if not kept:
            continue
        blocks.append(
            ContextBlock(
                number=len(blocks) + 1,
                passage_index=passage_index,
                spans=tuple(span for span, _ in kept),
                text=" … ".join(piece for _, piece in kept),
            )
        )
    return tuple(blocks)


def is_abstention(text: str) -> bool:
    """Return whether the answer is exactly the abstention sentence, ignoring spaces around it."""
    return text.strip() == defaults.ABSTENTION_TEXT


def strip_citations(text: str) -> str:
    """Remove every citation marker, valid or malformed, and the spaces before it, for answer scoring.

    For example ``"Paris [1][2]."`` becomes ``"Paris."``.

    :param text: Answer text of a cited-answer prompt.
    :return: The text without markers, without surrounding whitespace.
    """
    return re.sub(r"\s*" + _MALFORMED_CITATION_RE.pattern, "", text).strip()


def check_citations(text: str, blocks: Sequence[ContextBlock]) -> CitationCheck:
    """Read the ``[n]`` markers of an answer back to the passages they name.

    :param text: Raw answer text.
    :param blocks: The numbered blocks the model was shown.
    :return: The cited passages and whether the citations are wrong.
    """
    # Collect the valid markers in first-cited order, each number once.
    numbers = list(dict.fromkeys(int(number) for number in _CITATION_RE.findall(text)))
    index_by_number = {block.number: block.passage_index for block in blocks}
    passage_indexes = tuple(index_by_number[number] for number in numbers if number in index_by_number)

    # An abstention needs no citation; any other answer needs only valid, shown, well-formed ones.
    if is_abstention(text):
        return CitationCheck(passage_indexes=passage_indexes, error=False)
    out_of_range = any(number not in index_by_number for number in numbers)
    malformed = _MALFORMED_CITATION_RE.search(_CITATION_RE.sub("", text)) is not None
    error = not numbers or out_of_range or malformed
    return CitationCheck(passage_indexes=passage_indexes, error=error)


def read_citations(generated: GeneratedText, blocks: Sequence[ContextBlock]) -> GeneratedText:
    """Add the abstention flag and the cited passages to an answer written from numbered blocks.

    Call it on the raw reply, also when it comes from a cache, so a fix to this check never needs a new call.

    :param generated: The answer as the model wrote it.
    :param blocks: The numbered blocks the model was shown, from :func:`skinnyrag.prompts.build_messages`. They are
        empty for a prompt that shows no numbered blocks; the answer is then returned as it is.
    :return: The answer with ``abstained``, ``cited_passages`` and ``citation_error`` set.
    """
    if not blocks:
        return generated
    check = check_citations(generated.text, blocks)
    if check.error:
        logger.warning(
            "the answer of %s %r has a citation error: it cites nothing, a passage that was not shown, or uses a "
            "malformed marker such as [1, 2]; the answer is returned as is",
            generated.provider,
            generated.model,
        )
    return replace(
        generated,
        abstained=is_abstention(generated.text),
        cited_passages=check.passage_indexes,
        citation_error=check.error,
    )


@dataclass(frozen=True, slots=True)
class ReaderOptions:
    """How a generator is used to answer: the prompt, the passages it reads, and when to abstain without a call.

    A ``ChatClient`` takes them from its ``GeneratorSettings``. A generator you write can set the same three
    attributes; any attribute it doesn't have gets the default below.

    :param prompt_version: The prompt the generator writes its messages with (default ``rag_v1``).
    :param passages: The number of best passages given to the generator (default 10).
    :param min_score: Abstain without a call when the best Decider score of these passages is below it; ``None``
        never abstains this way.
    """

    prompt_version: str = defaults.RAG_PROMPT_VERSION
    passages: int = defaults.READER_PASSAGES
    min_score: float | None = None

    def __post_init__(self) -> None:
        """Refuse an empty prompt version, fewer than one passage, and a min_score that isn't a finite number."""
        if not isinstance(self.prompt_version, str) or not self.prompt_version.strip():
            raise ValueError(f"the generator's prompt_version must be a non-empty string, got {self.prompt_version!r}")
        if type(self.passages) is not int or self.passages < 1:
            raise ValueError(f"the generator's passages must be a positive integer, got {self.passages!r}")
        if self.min_score is not None and (
            isinstance(self.min_score, bool)
            or not isinstance(self.min_score, (int, float))
            or not math.isfinite(self.min_score)
        ):
            raise ValueError(f"the generator's min_score must be a finite number or None, got {self.min_score!r}")

    @classmethod
    def of(cls, generator: Generator | None) -> Self:
        """Read the options of a generator, with the default for each attribute it doesn't have.

        :param generator: A ``ChatClient``, a generator you wrote, or ``None`` for the defaults.
        :return: The options.
        :raises ValueError: The generator has one of the attributes with a wrong value.
        """
        defaults_options = cls()
        return cls(
            prompt_version=getattr(generator, "prompt_version", defaults_options.prompt_version),
            passages=getattr(generator, "passages", defaults_options.passages),
            min_score=getattr(generator, "min_score", defaults_options.min_score),
        )
