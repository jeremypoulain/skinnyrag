"""The three question sets of a benchmark, and the draw of the dev and select questions.

Each benchmark has a test set: the 1,000 HippoRAG 2 questions, the ones the published methods report on. The
chain is tuned on the dev set and choices between frozen setups are made on the select set. The test set is
run once, at the end.

MuSiQue, 2Wiki and HotpotQA also have a dev set and a select set, drawn from another raw file (``DrawSource``).
The draw keeps them apart from the test questions and from each other:

- a question is a candidate only if none of its gold passages is among the passages of the test questions,
  and none of the gold passages of the test questions is among its own passages. A question with the same
  text as a test question is never a candidate;
- each set gets the same mix of question types as the test set (hop counts for MuSiQue);
- the candidates are shuffled once with a fixed seed. Each one goes to the set that still needs the most
  questions of its type, if it shares no gold passage with the other set in the same way as above. A question
  whose id or text is already in either set is skipped;
- within one set, a title always has the same text, so the corpus can hold one passage per title.

The corpus of a drawn set is the union of the passages of its questions (gold passages and distractors), as
HippoRAG 2 built its test corpora. Its size is then close to the size of the test corpus.
"""

import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

from skinnyrag.eval._common import _bool_field, _list_field, _str_field, _str_list, _supporting_pair
from skinnyrag.eval.sources import Benchmark

__all__ = ["DrawnSets", "QuestionSet", "corpus_entries", "draw_question_sets"]


class QuestionSet(Enum):
    """The three question sets. The value is the ``split`` field of each question record."""

    TEST = "test"
    DEV = "dev"
    SELECT = "select"


@dataclass(frozen=True, slots=True)
class DrawnSets:
    """The dev and select questions of one benchmark, as raw source records in source order.

    :param dev: Questions for tuning the chain.
    :param select: Questions for choosing between frozen setups.
    """

    dev: list[dict[str, object]]
    select: list[dict[str, object]]


@dataclass(frozen=True, slots=True)
class _Passage:
    """One passage of a source question, as the draw compares it.

    :param key: Identity of the passage in the corpus: ``(title, text)`` for MuSiQue, the title otherwise.
    :param title: Passage title.
    :param sentences: Sentences of the passage; one item for MuSiQue, whose paragraphs are not split.
    :param is_gold: The question marks this passage as supporting.
    """

    key: object
    title: str
    sentences: tuple[str, ...]
    is_gold: bool


@dataclass(slots=True)
class _SetUnderDraw:
    """The state of one set during the draw.

    :param quotas: Questions still needed, per type.
    :param accepted: Index of each accepted candidate in the shuffled list.
    :param gold_keys: Keys of the gold passages of the accepted questions.
    :param passage_keys: Keys of all passages of the accepted questions.
    :param sentences_by_key: Sentences of each passage key, to refuse a title whose text differs.
    """

    quotas: Counter[str]
    accepted: list[int] = field(default_factory=list)
    gold_keys: set[object] = field(default_factory=set)
    passage_keys: set[object] = field(default_factory=set)
    sentences_by_key: dict[object, tuple[str, ...]] = field(default_factory=dict)


def draw_question_sets(
    benchmark: Benchmark,
    test_questions: Sequence[dict[str, object]],
    source_questions: Sequence[dict[str, object]],
    *,
    size: int,
    seed: int,
) -> DrawnSets:
    """Draw the dev and select questions of a multi-hop benchmark, with no shared gold passage.

    :param benchmark: MuSiQue, 2Wiki or HotpotQA.
    :param test_questions: The HippoRAG 2 test questions of the benchmark, in its raw format.
    :param source_questions: The questions of the draw source (``DrawSource``), in its raw format.
    :param size: Questions in each set. The benchmark value is 1,000, the size of the test set.
    :param seed: Seed of the shuffle of the candidates. The benchmark value is 0.
    :return: Both sets, each in source order.
    :raises ValueError: NQ or PopQA, a size below 1, or too few candidates of one type to fill both sets.
    """
    # Refuse a benchmark without a draw source and a set that cannot hold a question.
    if benchmark not in (Benchmark.MUSIQUE, Benchmark.TWOWIKI, Benchmark.HOTPOTQA):
        raise ValueError(
            f"{benchmark.cli_name} has only test questions: dev and select exist for musique, 2wiki and hotpotqa"
        )
    if type(size) is not int or size < 1:
        raise ValueError(f"size must be an integer of at least 1, got {size!r}: give the number of questions per set")
    if type(seed) is not int:
        raise ValueError(f"seed must be an integer, got {seed!r}: give the random seed of the draw")

    # Keep the candidates that share nothing with the test questions, sort them by id, then shuffle them once.
    candidates = _candidates(benchmark, test_questions, source_questions)
    candidates.sort(key=lambda candidate: _question_id(benchmark, candidate[1]))
    random.Random(seed).shuffle(candidates)

    # Offer each candidate to the set that needs its type most, then to the other set. A question whose id or
    # text is already in either set is skipped, so no question appears twice across dev and select.
    type_counts = Counter(_question_type(benchmark, question) for question in test_questions)
    sets = (
        _SetUnderDraw(quotas=_type_quotas(type_counts, size)),
        _SetUnderDraw(quotas=_type_quotas(type_counts, size)),
    )
    drawn_ids: set[str] = set()
    drawn_texts: set[str] = set()
    for position, (_source_index, question) in enumerate(candidates):
        question_id = _question_id(benchmark, question)
        text = _normalized_text(_str_field(question, "question"))
        if question_id in drawn_ids or text in drawn_texts:
            continue
        question_type = _question_type(benchmark, question)
        passages = _passages(benchmark, question)
        order = sorted((0, 1), key=lambda set_index: (-sets[set_index].quotas[question_type], set_index))
        for set_index in order:
            if _accepts(sets[set_index], sets[1 - set_index], question_type, passages):
                _accept(sets[set_index], position, question_type, passages)
                drawn_ids.add(question_id)
                drawn_texts.add(text)
                break

    # Every type must be filled in both sets; then return each set in source order.
    for name, drawn_set in zip(("dev", "select"), sets, strict=True):
        missing = {question_type: count for question_type, count in drawn_set.quotas.items() if count > 0}
        if missing:
            raise ValueError(
                f"not enough {benchmark.cli_name} candidates to fill the {name} set: missing {missing}; "
                "choose a smaller size"
            )
    dev, select = (
        [question for _index, question in sorted((candidates[i] for i in drawn_set.accepted), key=lambda pair: pair[0])]
        for drawn_set in sets
    )
    return DrawnSets(dev=dev, select=select)


def corpus_entries(benchmark: Benchmark, questions: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    """Build the corpus of a question set: the union of the passages of its questions, in the HippoRAG 2 format.

    Passages come in order of first appearance. 2Wiki joins sentences with a space and HotpotQA with nothing,
    as in the HippoRAG 2 corpus files.

    :param benchmark: MuSiQue, 2Wiki or HotpotQA.
    :param questions: Questions of the set, in their raw format.
    :return: ``{"title", "text"}`` entries, one per distinct passage.
    """
    joiner = "" if benchmark is Benchmark.HOTPOTQA else " "
    entries: dict[object, dict[str, object]] = {}
    for question in questions:
        for passage in _passages(benchmark, question):
            entries.setdefault(passage.key, {"title": passage.title, "text": joiner.join(passage.sentences)})
    return list(entries.values())


def _candidates(
    benchmark: Benchmark,
    test_questions: Sequence[dict[str, object]],
    source_questions: Sequence[dict[str, object]],
) -> list[tuple[int, dict[str, object]]]:
    """Keep the source questions that may join a drawn set.

    :param benchmark: MuSiQue, 2Wiki or HotpotQA.
    :param test_questions: Test questions, in their raw format.
    :param source_questions: Questions of the draw source, in their raw format.
    :return: ``(source index, question)`` pairs of the candidates, in source order.
    """
    # Collect what the test questions use: ids, normalized question texts, gold and all passage keys.
    test_ids = {_question_id(benchmark, question) for question in test_questions}
    test_texts = {_normalized_text(_str_field(question, "question")) for question in test_questions}
    test_gold: set[object] = set()
    test_passages: set[object] = set()
    for question in test_questions:
        for passage in _passages(benchmark, question):
            test_passages.add(passage.key)
            if passage.is_gold:
                test_gold.add(passage.key)

    # Keep a question of the type rules (answerable, hard level, valid annotations) that shares nothing.
    candidates: list[tuple[int, dict[str, object]]] = []
    for source_index, question in enumerate(source_questions):
        if not _is_eligible(benchmark, question):
            continue
        if _question_id(benchmark, question) in test_ids:
            continue
        if _normalized_text(_str_field(question, "question")) in test_texts:
            continue
        passages = _passages(benchmark, question)
        if any(passage.is_gold and passage.key in test_passages for passage in passages):
            continue
        if any(passage.key in test_gold for passage in passages):
            continue
        candidates.append((source_index, question))
    return candidates


def _accepts(drawn_set: _SetUnderDraw, other_set: _SetUnderDraw, question_type: str, passages: list[_Passage]) -> bool:
    """Tell whether a set can take a question: a free place for its type, no leak, no differing title text."""
    if drawn_set.quotas[question_type] <= 0:
        return False
    if any(passage.is_gold and passage.key in other_set.passage_keys for passage in passages):
        return False
    if any(passage.key in other_set.gold_keys for passage in passages):
        return False
    known = drawn_set.sentences_by_key
    return all(known.get(passage.key, passage.sentences) == passage.sentences for passage in passages)


def _accept(drawn_set: _SetUnderDraw, position: int, question_type: str, passages: list[_Passage]) -> None:
    """Add a question to a set and record its passages."""
    drawn_set.accepted.append(position)
    drawn_set.quotas[question_type] -= 1
    for passage in passages:
        drawn_set.passage_keys.add(passage.key)
        drawn_set.sentences_by_key[passage.key] = passage.sentences
        if passage.is_gold:
            drawn_set.gold_keys.add(passage.key)


def _type_quotas(type_counts: Counter[str], size: int) -> Counter[str]:
    """Share ``size`` questions between the types in proportion to the test set.

    Each type gets its whole share; the places left go to the largest remainders, then to the larger type,
    then by type name, so the result is the same on every machine.

    :param type_counts: Questions of each type in the test set.
    :param size: Questions in the drawn set.
    :return: Questions to draw per type; they add up to ``size``.
    """
    total = sum(type_counts.values())
    quotas = Counter({name: count * size // total for name, count in type_counts.items()})
    remaining = size - sum(quotas.values())
    order = sorted(type_counts, key=lambda name: (-(type_counts[name] * size % total), -type_counts[name], name))
    for name in order[:remaining]:
        quotas[name] += 1
    return quotas


def _question_id(benchmark: Benchmark, question: dict[str, object]) -> str:
    """Return the source id of a question: ``id`` for MuSiQue, ``_id`` for 2Wiki and HotpotQA."""
    return _str_field(question, "id" if benchmark is Benchmark.MUSIQUE else "_id")


def _question_type(benchmark: Benchmark, question: dict[str, object]) -> str:
    """Return the type used to match the test mix: the hop count for MuSiQue, the ``type`` field otherwise.

    MuSiQue sub-types such as ``4hop2`` are too rare in the candidates to fill two sets, so only the hop
    count is matched.
    """
    if benchmark is Benchmark.MUSIQUE:
        return _question_id(benchmark, question).split("hop", 1)[0] + "hop"
    return _str_field(question, "type")


def _is_eligible(benchmark: Benchmark, question: dict[str, object]) -> bool:
    """Apply the rules of the test set to a source question.

    MuSiQue keeps answerable questions and HotpotQA keeps hard questions, as HippoRAG 2 did. 2Wiki and HotpotQA
    also need every supporting fact to point to a non-blank sentence of the question context, so no gold fact
    is lost when the question is prepared.
    """
    if benchmark is Benchmark.MUSIQUE:
        return question.get("answerable", True) is True
    if benchmark is Benchmark.HOTPOTQA and question.get("level") != "hard":
        return False
    sentences_by_title = {passage.title: passage.sentences for passage in _passages(benchmark, question)}
    supporting = _list_field(question, "supporting_facts")
    if not supporting:
        return False
    for item in supporting:
        title, sentence_index = _supporting_pair(item, "supporting facts must be [title, sentence index] pairs")
        sentences = sentences_by_title.get(title)
        if sentences is None or not 0 <= sentence_index < len(sentences) or not sentences[sentence_index].strip():
            return False
    return True


def _passages(benchmark: Benchmark, question: dict[str, object]) -> list[_Passage]:
    """Return the passages of a source question: its paragraphs (MuSiQue) or its context (2Wiki, HotpotQA)."""
    # MuSiQue: one passage per paragraph, keyed by title and text, gold when marked as supporting.
    if benchmark is Benchmark.MUSIQUE:
        passages: list[_Passage] = []
        for item in _list_field(question, "paragraphs"):
            if not isinstance(item, dict):
                raise ValueError("MuSiQue question paragraphs must be objects: check the raw file")
            title = _str_field(item, "title")
            text = _str_field(item, "paragraph_text")
            passages.append(_Passage((title, text), title, (text,), _bool_field(item, "is_supporting")))
        return passages

    # 2Wiki and HotpotQA: one passage per context title, gold when a supporting fact names the title.
    gold_titles = {
        _supporting_pair(item, "supporting facts must be [title, sentence index] pairs")[0]
        for item in _list_field(question, "supporting_facts")
    }
    passages = []
    for item in _list_field(question, "context"):
        if not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str):
            raise ValueError("context entries must be [title, sentences] pairs: check the raw file")
        title = item[0]
        sentences = tuple(_str_list(item[1], f"context sentences of {title!r}"))
        passages.append(_Passage(title, title, sentences, title in gold_titles))
    return passages


def _normalized_text(text: str) -> str:
    """Lower-case a question, remove punctuation and repeated spaces, to find the same question written twice."""
    return " ".join(re.sub(r"[^\w\s]", "", text.casefold()).split())
