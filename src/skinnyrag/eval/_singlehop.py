"""NQ and PopQA preparation: write the corpus files and the question records."""

from collections import Counter
from pathlib import Path

from skinnyrag.eval._common import (
    _as_record_list,
    _bool_field,
    _clean_gold_answers,
    _json_string_list,
    _list_field,
    _Paragraph,
    _str_field,
    _str_list,
)
from skinnyrag.eval._musique import _build_corpus

__all__: list[str] = []

# Field that lists candidate passages in each source question format.
_PASSAGES_FIELD = {"nq": "contexts", "popqa": "paragraphs"}


def prepare(name: str, raw_files: list[object], corpus_dir: Path, *, split: str) -> list[dict[str, object]]:
    """Write the NQ or PopQA corpus files and return the question records, in source order.

    :param name: ``nq`` or ``popqa``; it selects the passage field and the query id prefix.
    :param raw_files: Decoded raw files in ``Benchmark`` order: questions, then corpus.
    :param corpus_dir: Folder for the Markdown files.
    :param split: Name of the question set written in every record. NQ and PopQA have only ``test``.
    :return: Question records in the benchmark format (``query_id`` is ``nq-0000`` style).
    """
    # Read the two raw files in benchmark order, build the corpus as for MuSiQue, then convert.
    questions = _as_record_list(raw_files[0], f"{name} questions file")
    entries = _as_record_list(raw_files[1], f"{name} corpus file")
    paragraphs = _build_corpus(entries, corpus_dir)
    return _build_records(name, questions, paragraphs, split=split)


def _question_facts(
    question: dict[str, object],
    paragraphs: dict[tuple[str, str], _Paragraph],
    passages_field: str,
    counts: Counter[str],
) -> list[dict[str, object]]:
    """Build one fact per supporting passage, with one alternative per sentence.

    :param question: Source question with a candidate passage list.
    :param paragraphs: Paragraph records keyed by ``(title, text)``.
    :param passages_field: Name of the candidate passage list in the question.
    :param counts: Preparation counters, updated in place.
    :return: Fact records in source passage order.
    """
    # Keep one fact per distinct source, as in the MuSiQue preparation.
    facts: list[dict[str, object]] = []
    seen_stems: set[str] = set()
    for item_value in _list_field(question, passages_field):
        if not isinstance(item_value, dict):
            raise ValueError("single-hop question passages must be objects: check the raw file against the benchmark")
        if not _bool_field(item_value, "is_supporting"):
            continue
        paragraph = paragraphs.get((_str_field(item_value, "title"), _str_field(item_value, "text")))
        if paragraph is None:
            counts["missing_supporting_paragraphs"] += 1
            continue
        if paragraph.stem in seen_stems:
            counts["duplicate_supporting_paragraphs"] += 1
            continue
        seen_stems.add(paragraph.stem)

        # Any sentence of this paragraph credits it, then append its fact.
        alternatives = paragraph.sentence_alternatives()
        if not alternatives:
            counts["empty_supporting_paragraphs"] += 1
            continue
        facts.append({"fact_id": paragraph.stem, "support": alternatives})

    if not facts:
        counts["dropped_questions"] += 1
    return facts


def _query_id(corpus: str, question: dict[str, object], index: int) -> str:
    """Return the question ID written to the output for one source question.

    :param corpus: ``nq`` or ``popqa``.
    :param question: Source question record.
    :param index: Position of the question in the source file.
    :return: The question ID written to ``questions.jsonl``.
    """
    if corpus == "popqa":
        # PopQA ids are integers in the raw file; the query id stringifies them, as in the benchmark runs.
        return f"popqa-{question['id']}"
    return f"nq-{index:04d}"


def _meta(corpus: str, question: dict[str, object], index: int, fact_count: int, query_id: str) -> dict[str, object]:
    """Return the optional details kept for one single-hop question.

    :param corpus: ``nq`` or ``popqa``.
    :param question: Source question record.
    :param index: Position of the question in the source file.
    :param fact_count: Number of gold facts of the question.
    :param query_id: Identifier of the question, for error messages.
    :return: The ``meta`` record of the question.
    """
    if corpus == "popqa":
        # PopQA meta keeps subject, predicate and object beside the answer, plus the gold answer list built from
        # obj, the object's wiki title, and the two JSON-list fields (possible_answers and o_aliases).
        answers = [_str_field(question, "obj")]
        wiki_title = question.get("o_wiki_title", "")
        if isinstance(wiki_title, str):
            answers.append(wiki_title)
        answers.extend(_json_string_list(question, "possible_answers", query_id))
        answers.extend(_json_string_list(question, "o_aliases", query_id))
        return {
            "type": "singlehop",
            "answer": question["obj"],
            "subject": question["subj"],
            "predicate": question["prop"],
            "object": question["obj"],
            "gold_answers": _clean_gold_answers(answers),
            "evidence_docs": fact_count,
            "source_index": index,
        }

    # NQ meta keeps only the answer beside the evidence count and source index; the gold list is the whole
    # reference list.
    return {
        "type": "singlehop",
        "answer": question["reference"],
        "gold_answers": _clean_gold_answers(_str_list(question["reference"], f"{query_id} reference")),
        "evidence_docs": fact_count,
        "source_index": index,
    }


def _build_records(
    corpus: str,
    questions: list[dict[str, object]],
    paragraphs: dict[tuple[str, str], _Paragraph],
    *,
    split: str,
) -> list[dict[str, object]]:
    """Build question records for NQ or PopQA.

    Questions without a supporting passage in the corpus are dropped, as in
    the MuSiQue preparation.

    :param corpus: ``nq`` or ``popqa``.
    :param questions: Source question records in source order.
    :param paragraphs: Paragraph records keyed by ``(title, text)``.
    :param split: Name of the question set written in every record.
    :return: Question records in source order, without dropped questions.
    """
    # Reject unknown corpus names, then set the passage field and the counters.
    if corpus not in _PASSAGES_FIELD:
        raise ValueError(f"unknown single-hop corpus: {corpus}; use nq or popqa")
    passages_field = _PASSAGES_FIELD[corpus]
    counts: Counter[str] = Counter()

    # Build each record from its supporting passages.
    records: list[dict[str, object]] = []
    for index, question in enumerate(questions):
        facts = _question_facts(question, paragraphs, passages_field, counts)
        if not facts:
            continue
        query_id = _query_id(corpus, question, index)
        records.append(
            {
                "query_id": query_id,
                "question": _str_field(question, "question"),
                "kind": "exact",
                "split": split,
                "facts": facts,
                "meta": _meta(corpus, question, index, len(facts), query_id),
            }
        )
    return records
