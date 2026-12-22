"""2WikiMultiHopQA preparation: write the corpus files and question records, without triples."""

from collections import Counter
from pathlib import Path

from skinnyrag.eval._common import (
    _as_record_list,
    _clean_gold_answers,
    _list_field,
    _Paragraph,
    _sentence_offsets,
    _sha256_hex,
    _str_field,
    _str_list,
    _supporting_pair,
)

__all__: list[str] = []


def prepare(raw_files: list[object], corpus_dir: Path, *, split: str) -> list[dict[str, object]]:
    """Write the 2Wiki corpus files and return the question records, in source order.

    :param raw_files: Decoded question and corpus lists, in the HippoRAG 2 format: questions, then corpus.
    :param corpus_dir: Folder for the Markdown files.
    :param split: Name of the question set written in every record: ``test``, ``dev`` or ``select``.
    :return: Question records in the benchmark format (``query_id`` is ``2wiki-<_id>``).
    """
    # Read the two raw files in benchmark order and build the corpus from the question contexts.
    questions = _as_record_list(raw_files[0], "2Wiki questions file")
    entries = _as_record_list(raw_files[1], "2Wiki corpus file")
    paragraphs = _build_corpus(entries, _context_sentences(questions), corpus_dir)
    counts: Counter[str] = Counter()

    # Build one record per question with valid facts, in source order.
    records: list[dict[str, object]] = []
    for source_index, question in enumerate(questions):
        facts = _question_facts(question, paragraphs, counts)
        if facts is None:
            continue
        question_id = _str_field(question, "_id")
        records.append(
            {
                "query_id": f"2wiki-{question_id}",
                "question": _str_field(question, "question"),
                "kind": "multihop",
                "split": split,
                "facts": facts,
                "meta": {
                    "type": _str_field(question, "type"),
                    "answer": question["answer"],
                    "gold_answers": _clean_gold_answers([_str_field(question, "answer")]),
                    "evidences": question["evidences"],
                    "source_index": source_index,
                },
            }
        )
    return records


def _context_sentences(questions: list[dict[str, object]]) -> dict[str, list[str]]:
    """Map each title to its sentence list, refusing titles with differing lists."""
    # Context entries are (title, sentences) pairs. Every mention of a title must carry the same
    # sentence list, or the corpus cannot be built.
    sentences_by_title: dict[str, list[str]] = {}
    for question in questions:
        for context_item in _list_field(question, "context"):
            if not isinstance(context_item, list) or len(context_item) != 2:
                raise ValueError("2Wiki context entries must be [title, sentences] pairs: check the raw file")
            title_value, sentences_value = context_item
            if not isinstance(title_value, str):
                raise ValueError("2Wiki context titles must be strings: check the raw file against the benchmark")
            title = title_value
            sentences = _str_list(sentences_value, f"context sentences of {title!r}")
            known = sentences_by_title.setdefault(title, sentences)
            if known != sentences:
                raise ValueError(
                    f"title has differing context sentences: {title!r}; check repeated titles in the source questions"
                )
    return sentences_by_title


def _build_corpus(
    corpus_entries: list[dict[str, object]],
    sentences_by_title: dict[str, list[str]],
    corpus_dir: Path,
) -> dict[str, _Paragraph]:
    """Write one prepared file per corpus passage and record each sentence position.

    :param corpus_entries: Corpus rows with ``title`` and ``text``.
    :param sentences_by_title: Context sentences of every title, from the questions.
    :param corpus_dir: Output directory. Files from an earlier preparation are removed.
    :return: Paragraph records keyed by title.
    """
    # Check that every passage is exactly its context sentences joined by spaces.
    paragraphs: dict[str, _Paragraph] = {}
    stems: set[str] = set()
    for entry in corpus_entries:
        title = _str_field(entry, "title")
        body = _str_field(entry, "text")
        if title in paragraphs:
            raise ValueError(f"duplicate corpus title: {title!r}; use the original 2Wiki corpus with unique titles")
        sentences = sentences_by_title.get(title)
        if sentences is None or " ".join(sentences) != body:
            raise ValueError(
                f"corpus text does not match its context: {title!r}; "
                "use questions and corpus from the same dataset version"
            )
        stem = _sha256_hex(title.encode("utf-8"))[:12]
        if stem in stems:
            raise ValueError(
                f"corpus file name collision: {stem}; check the source corpus for duplicate or conflicting rows"
            )
        stems.add(stem)

        # Build the Markdown text and the sentence offsets inside it.
        heading = f"# {title}\n\n"
        text = f"{heading}{body}\n"
        paragraphs[title] = _Paragraph(
            stem=stem,
            text=text,
            sentences=_sentence_offsets(sentences, len(heading)),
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
    question: dict[str, object], paragraphs: dict[str, _Paragraph], counts: Counter[str]
) -> list[dict[str, object]] | None:
    """Group supporting sentences by passage, dropping and counting invalid ones.

    A few supporting facts name a real passage with a sentence index that it doesn't have. The passage is still
    gold, so any of its sentences credits it when none of its indexes is valid.

    :param question: 2Wiki question record.
    :param paragraphs: Paragraph records keyed by title.
    :param counts: Preparation counters, updated in place.
    :return: The facts, or ``None`` (counted) when the question has none.
    """
    # Group the supporting sentence indexes by title. A title stays, with no index, when none resolves to a span.
    grouped: dict[str, set[int]] = {}
    for supporting_item in _list_field(question, "supporting_facts"):
        title, sent_id = _supporting_pair(
            supporting_item,
            "2Wiki supporting facts must be [title string, integer sentence index] pairs: check the raw file",
        )
        paragraph = paragraphs.get(title)
        if paragraph is None:
            counts["missing_supporting_paragraphs"] += 1
            continue
        valid_sent_ids = grouped.setdefault(title, set())
        if not 0 <= sent_id < len(paragraph.sentences) or paragraph.sentences[sent_id] is None:
            counts["out_of_range_supporting_facts"] += 1
            continue
        valid_sent_ids.add(sent_id)

    # One fact per title: its sentences together, or any one sentence of the passage when no index is valid.
    facts: list[dict[str, object]] = []
    for title, sent_ids in grouped.items():
        paragraph = paragraphs[title]
        spans = [paragraph.span(*sentence_span) for sentence_span in _grouped_spans(paragraph, sent_ids)]
        support = [spans] if spans else paragraph.sentence_alternatives()
        if support:
            facts.append({"fact_id": paragraph.stem, "support": support})

    if not facts:
        counts["dropped_questions"] += 1
        return None
    return facts


def _grouped_spans(paragraph: _Paragraph, sent_ids: set[int]) -> list[tuple[int, int]]:
    """Return the sentence spans of ``sent_ids`` in sentence order.

    The caller keeps only indexes of non-blank sentences; the ``None`` check below only tells mypy so.

    :param paragraph: Paragraph whose sentences are wanted.
    :param sent_ids: Sentence indexes to return.
    :return: ``(start, end)`` offsets in sentence order.
    """
    sentence_spans = (paragraph.sentences[sent_id] for sent_id in sorted(sent_ids))
    return [sentence_span for sentence_span in sentence_spans if sentence_span is not None]
