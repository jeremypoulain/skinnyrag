"""MuSiQue preparation: write the corpus Markdown files and the question records, without triples."""

import re
from collections import Counter
from pathlib import Path

from skinnyrag.eval._common import (
    _as_record_list,
    _bool_field,
    _clean_gold_answers,
    _json_text_with_sorted_keys,
    _list_field,
    _Paragraph,
    _sha256_hex,
    _str_field,
    _str_list,
)

__all__: list[str] = []

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?][\"')\]])\s+|(?<=[.!?])\s+")


def prepare(raw_files: list[object], corpus_dir: Path, *, split: str) -> list[dict[str, object]]:
    """Write the MuSiQue corpus files and return the question records, in source order.

    :param raw_files: Decoded question and corpus lists, in the HippoRAG 2 format: questions, then corpus.
    :param corpus_dir: Folder for the Markdown files.
    :param split: Name of the question set written in every record: ``test``, ``dev`` or ``select``.
    :return: Question records in the benchmark format.
    """
    # Read the two raw files in benchmark order, build the corpus, then convert the questions.
    questions = _as_record_list(raw_files[0], "MuSiQue questions file")
    entries = _as_record_list(raw_files[1], "MuSiQue corpus file")
    paragraphs = _build_corpus(entries, corpus_dir)
    return _build_records(questions, paragraphs, Counter(), split)


def _hop_type(question_id: str) -> str:
    """Return the hop type encoded in a MuSiQue id, such as ``3hop1``."""
    return question_id.split("__", 1)[0]


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """Split a paragraph into sentences, returning ``(start, end)`` offsets.

    The splitter is deterministic: it cuts at whitespace that follows ``.``,
    ``!`` or ``?`` (and an optional closing quote or bracket). It over-splits
    abbreviations, which only adds alternatives inside the same paragraph. Text
    without a boundary is one sentence, so the whole paragraph is always covered.

    :param text: Paragraph text, not modified.
    :return: Non-empty, whitespace-trimmed offsets in text order.
    """
    # Cut at every sentence boundary, keep the trimmed span, and skip empty pieces.
    spans: list[tuple[int, int]] = []
    start = 0
    for boundary in [*_SENTENCE_BOUNDARY.finditer(text), None]:
        end = boundary.start() if boundary else len(text)
        stripped = text[start:end].strip()
        if stripped:
            first = start + text[start:end].index(stripped)
            spans.append((first, first + len(stripped)))
        start = boundary.end() if boundary else len(text)
    return spans


def _build_corpus(corpus_entries: list[dict[str, object]], corpus_dir: Path) -> dict[tuple[str, str], _Paragraph]:
    """Write one prepared file per passage and record each sentence position.

    MuSiQue can repeat titles. Hash ``(title, text)`` to give different passages different filenames.

    :param corpus_entries: HippoRAG corpus rows with ``title`` and ``text``.
    :param corpus_dir: Output directory. Files from an earlier preparation are removed.
    :return: Paragraph records keyed by ``(title, text)``.
    """
    # Build filenames from title and text. Reject duplicate passages or repeated filenames.
    paragraphs: dict[tuple[str, str], _Paragraph] = {}
    stems: set[str] = set()
    for entry in corpus_entries:
        title = _str_field(entry, "title")
        body = _str_field(entry, "text")
        key = (title, body)
        if key in paragraphs:
            raise ValueError(f"duplicate corpus passage: {title!r}; use a source corpus with one row per passage")
        stem = _sha256_hex(_json_text_with_sorted_keys([title, body]).encode("utf-8"))[:12]
        if stem in stems:
            raise ValueError(
                f"corpus file name collision: {stem}; check the source corpus for duplicate or conflicting rows"
            )
        stems.add(stem)

        # Build the Markdown text, with sentence spans shifted into full-document offsets.
        heading = f"# {title}\n\n"
        text = f"{heading}{body}\n"
        paragraphs[key] = _Paragraph(
            stem=stem,
            text=text,
            sentences=[(start + len(heading), end + len(heading)) for start, end in _sentence_spans(body)],
            version=_sha256_hex(text.encode("utf-8"))[:16],
        )

    # Write the files and remove files from an earlier preparation.
    corpus_dir.mkdir(parents=True, exist_ok=True)
    expected = {f"{paragraph.stem}.md" for paragraph in paragraphs.values()}
    for paragraph in paragraphs.values():
        path = corpus_dir / f"{paragraph.stem}.md"
        path.write_bytes(paragraph.text.encode("utf-8"))
    for path in corpus_dir.glob("*.md"):
        if path.name not in expected:
            path.unlink()
    return paragraphs


def _question_facts(
    question: dict[str, object],
    paragraphs: dict[tuple[str, str], _Paragraph],
    counts: Counter[str],
) -> list[dict[str, object]] | None:
    """Build one fact per supporting paragraph, with one alternative per sentence.

    A supporting paragraph is matched to the corpus by title and text. Missing
    ones and repeats within the question are dropped and counted.

    :param question: MuSiQue question record.
    :param paragraphs: Paragraph records keyed by ``(title, text)``.
    :param counts: Preparation counters, updated in place.
    :return: The facts, or ``None`` (counted) when the question has none.
    """
    # Keep one fact per distinct stem, in the order the supporting paragraphs appear.
    facts: list[dict[str, object]] = []
    seen_stems: set[str] = set()
    for item_value in _list_field(question, "paragraphs"):
        if not isinstance(item_value, dict):
            raise ValueError("MuSiQue question paragraphs must be objects: check the raw file against the benchmark")
        if not _bool_field(item_value, "is_supporting"):
            continue
        paragraph = paragraphs.get((_str_field(item_value, "title"), _str_field(item_value, "paragraph_text")))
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
        return None
    return facts


def _question_record(
    question: dict[str, object], source_index: int, split: str, facts: list[dict[str, object]]
) -> dict[str, object]:
    """Build the dataset record of one MuSiQue question.

    :param question: MuSiQue question record.
    :param source_index: Position of the question in the source file.
    :param split: Name of the question set: ``"test"``, ``"dev"`` or ``"select"``.
    :param facts: Gold facts of the question.
    :return: The question record written to ``questions.jsonl``.
    """
    # Keep the benchmark fields exactly, including the raw decomposition in meta.
    question_id = _str_field(question, "id")
    return {
        "query_id": f"musique-{question_id}",
        "question": _str_field(question, "question"),
        "kind": "multihop",
        "split": split,
        "facts": facts,
        "meta": {
            "type": _hop_type(question_id),
            "answer": question["answer"],
            "answer_aliases": question.get("answer_aliases", []),
            "gold_answers": _clean_gold_answers(
                [
                    _str_field(question, "answer"),
                    *_str_list(question.get("answer_aliases", []), "MuSiQue answer_aliases"),
                ]
            ),
            "answerable": question.get("answerable", True),
            "question_decomposition": question["question_decomposition"],
            "source_index": source_index,
        },
    }


def _build_records(
    questions: list[dict[str, object]],
    paragraphs: dict[tuple[str, str], _Paragraph],
    counts: Counter[str],
    split: str,
) -> list[dict[str, object]]:
    """Convert every question, keeping the source order, and drop questions without facts.

    :param questions: MuSiQue question records in source order.
    :param paragraphs: Paragraph records keyed by ``(title, text)``.
    :param counts: Preparation counters, updated in place.
    :param split: Name of the question set written in every record.
    :return: Question records in source order.
    """
    records: list[dict[str, object]] = []
    for source_index, question in enumerate(questions):
        if not question.get("answerable", True):
            counts["unanswerable_questions"] += 1
        facts = _question_facts(question, paragraphs, counts)
        if facts is None:
            continue
        records.append(_question_record(question, source_index, split, facts))
    return records
