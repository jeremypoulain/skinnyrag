"""HotpotQA preparation: write the corpus Markdown files and the question records, without triples.

The test set comes from the HippoRAG 2 release; the dev and select sets come in the same format from
``question_sets``. Each corpus passage is the sentences of its title in the question
contexts, joined with no separator, because HotpotQA sentences after the first start with their own space.
"""

from collections import Counter
from pathlib import Path

from skinnyrag.eval._common import (
    _as_record_list,
    _clean_gold_answers,
    _json_text_with_sorted_keys,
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
    """Write the HotpotQA corpus files and return the question records, in source order.

    :param raw_files: Decoded question and corpus lists, in the HippoRAG 2 format: questions, then corpus.
    :param corpus_dir: Folder for the Markdown files.
    :param split: Name of the question set written in every record: ``test``, ``dev`` or ``select``.
    :return: Question records in the benchmark format.
    """
    # Read the two raw files in benchmark order, and match each corpus passage to its context sentences.
    questions = _as_record_list(raw_files[0], "HotpotQA questions file")
    if isinstance(raw_files[1], dict):
        raise ValueError(
            "HotpotQA corpus file is a title-to-sentences mapping, the format of an older copy: "
            "download the HippoRAG 2 release with `skinnyrag prepare hotpotqa --download`"
        )
    entries = _as_record_list(raw_files[1], "HotpotQA corpus file")
    corpus = _corpus_sentences(entries, _context_sentences(questions))

    # Build the corpus paragraphs, then the question records, then write the corpus files.
    paragraphs = _build_corpus(corpus)
    records = _build_records(questions, corpus, paragraphs, split)
    _write_corpus(paragraphs, corpus_dir)
    return records


def _context_sentences(questions: list[dict[str, object]]) -> dict[str, list[str]]:
    """Map each title of the question contexts to its sentence list, refusing titles with differing lists."""
    sentences_by_title: dict[str, list[str]] = {}
    for question in questions:
        for context_item in _list_field(question, "context"):
            if not isinstance(context_item, list) or len(context_item) != 2:
                raise ValueError("HotpotQA context entries must be [title, sentences] pairs: check the raw file")
            title_value, sentences_value = context_item
            if not isinstance(title_value, str):
                raise ValueError("HotpotQA context titles must be strings: check the raw file against the benchmark")
            sentences = _str_list(sentences_value, f"context sentences of {title_value!r}")
            known = sentences_by_title.setdefault(title_value, sentences)
            if known != sentences:
                raise ValueError(
                    f"title has differing context sentences: {title_value!r}; "
                    "check repeated titles in the source questions"
                )
    return sentences_by_title


def _corpus_sentences(
    entries: list[dict[str, object]], sentences_by_title: dict[str, list[str]]
) -> dict[str, list[str]]:
    """Return the sentence list of each corpus passage, in corpus order.

    :param entries: Corpus rows with ``title`` and ``text``.
    :param sentences_by_title: Context sentences of every title, from the questions.
    :return: Sentence lists keyed by title, in the order of the corpus file.
    :raises ValueError: A title repeats, or a passage text is not its context sentences joined with no separator.
    """
    corpus: dict[str, list[str]] = {}
    for entry in entries:
        title = _str_field(entry, "title")
        if title in corpus:
            raise ValueError(f"duplicate corpus title: {title!r}; use the HippoRAG 2 HotpotQA corpus")
        sentences = sentences_by_title.get(title)
        if sentences is None or "".join(sentences) != _str_field(entry, "text"):
            raise ValueError(
                f"corpus text does not match its context: {title!r}; use questions and corpus from the same release"
            )
        corpus[title] = sentences
    return corpus


def _build_corpus(corpus: dict[str, list[str]]) -> dict[str, _Paragraph]:
    """Prepare Markdown records with source offsets for the provided sentences.

    :param corpus: Sentence lists keyed by title, in corpus order.
    :return: Prepared paragraph records indexed by title.
    :raises ValueError: Two files would have the same name, or a paragraph has no usable text.
    """
    # Use MuSiQue's title-and-body stem even though these titles are unique.
    paragraphs: dict[str, _Paragraph] = {}
    stems: set[str] = set()
    for title, sentences in corpus.items():
        body = "".join(sentences)
        stem = _sha256_hex(_json_text_with_sorted_keys([title, body]).encode("utf-8"))[:12]
        if stem in stems:
            raise ValueError(
                f"corpus file name collision: {stem}; check the source corpus for duplicate or conflicting rows"
            )
        stems.add(stem)

        # Build the Markdown text and sentence offsets, keeping blank entries so sentence indexes stay
        # aligned, and refuse a paragraph with no usable sentence.
        heading = f"# {title}\n\n"
        text = f"{heading}{body}\n"
        offsets = _sentence_offsets(sentences, len(heading), separator="")
        if not any(offsets):
            raise ValueError(f"corpus paragraph has no usable text: {title!r}; check the source sentence list")
        paragraphs[title] = _Paragraph(
            stem=stem,
            text=text,
            sentences=offsets,
            version=_sha256_hex(text.encode("utf-8"))[:16],
        )
    return paragraphs


def _write_corpus(paragraphs: dict[str, _Paragraph], corpus_dir: Path) -> None:
    """Write the generated Markdown files and remove files from an earlier preparation.

    :param paragraphs: Paragraph records keyed by title.
    :param corpus_dir: Output directory for the Markdown files.
    """
    # Write the full current corpus before removing files this run did not write.
    corpus_dir.mkdir(parents=True, exist_ok=True)
    expected = set()
    for paragraph in paragraphs.values():
        name = f"{paragraph.stem}.md"
        (corpus_dir / name).write_bytes(paragraph.text.encode("utf-8"))
        expected.add(name)

    # Remove Markdown files that this run did not write.
    for path in corpus_dir.glob("*.md"):
        if path.name not in expected:
            path.unlink()


def _question_facts(
    question: dict[str, object], corpus: dict[str, list[str]], paragraphs: dict[str, _Paragraph]
) -> list[dict[str, object]]:
    """Turn supporting titles into paragraph facts with sentence alternatives.

    :param question: One HotpotQA question and its original annotations.
    :param corpus: Corpus sentence lists keyed by title.
    :param paragraphs: Markdown paragraph records keyed by title.
    :return: One fact per supporting title, in first-annotation order.
    :raises ValueError: A gold paragraph or annotated sentence cannot be resolved.
    """
    # Build the context mapping from (title, sentences) pairs: title -> sentence list.
    context_value = question.get("context")
    if not isinstance(context_value, list):
        raise ValueError("HotpotQA question context must be a list of [title, sentences] pairs: check the raw file")
    context: dict[str, list[str]] = {}
    for context_item in context_value:
        if not isinstance(context_item, list) or len(context_item) != 2:
            raise ValueError("HotpotQA question context must be a list of [title, sentences] pairs: check the raw file")
        context_title, context_sentences = context_item
        if not isinstance(context_title, str):
            raise ValueError("HotpotQA context titles must be strings: check the raw file against the benchmark")
        context[context_title] = _str_list(context_sentences, f"context sentences of {context_title!r}")

    # Validate each supporting annotation against the context and the corpus, collecting the
    # supporting titles in first-annotation order.
    supporting_facts = _list_field(question, "supporting_facts")
    titles: dict[str, None] = {}
    for supporting_item in supporting_facts:
        title, sentence_index = _supporting_pair(
            supporting_item,
            f"unresolved annotation in {_str_field(question, '_id')}: supporting facts must be "
            "[title string, integer sentence index] pairs",
        )
        titles.setdefault(title)
        sentences = context.get(title)
        if (
            sentences is None
            or sentences != corpus.get(title)
            or not 0 <= sentence_index < len(sentences)
            or not sentences[sentence_index].strip()
        ):
            raise ValueError(
                f"unresolved annotation in {_str_field(question, '_id')}: {title!r}, sentence {sentence_index}"
            )
    if not titles:
        raise ValueError(
            f"no supporting paragraphs for {_str_field(question, '_id')}; check the source supporting_facts annotations"
        )

    # Credit any sentence in a supporting paragraph for paragraph-level recall.
    facts: list[dict[str, object]] = []
    for title in titles:
        paragraph = paragraphs[title]
        facts.append({"fact_id": paragraph.stem, "support": paragraph.sentence_alternatives()})
    return facts


def _build_records(
    questions: list[dict[str, object]],
    corpus: dict[str, list[str]],
    paragraphs: dict[str, _Paragraph],
    split: str,
) -> list[dict[str, object]]:
    """Give each row a unique ID. Keep the original question order.

    :param questions: Source rows in their original order.
    :param corpus: Corpus sentence lists keyed by title.
    :param paragraphs: Markdown paragraph records keyed by title.
    :param split: Name of the question set written in every record.
    :return: Question records in source order.
    """
    # Keep the original ID for the first occurrence. Add a suffix to later occurrences, skipping
    # a suffix that another raw ID already uses.
    seen: Counter[str] = Counter()
    used_ids: set[str] = set()
    records: list[dict[str, object]] = []
    for index, question in enumerate(questions):
        identifier = _str_field(question, "_id")
        seen[identifier] += 1
        base_query_id = f"hotpotqa-{identifier}"
        query_id = base_query_id
        if seen[identifier] > 1 or query_id in used_ids:
            suffix = max(seen[identifier], 2)
            query_id = f"{base_query_id}-{suffix}"
            while query_id in used_ids:
                suffix += 1
                query_id = f"{base_query_id}-{suffix}"
        used_ids.add(query_id)

        # Append this question record, keeping the raw annotations in meta for stricter scoring.
        records.append(
            {
                "query_id": query_id,
                "question": _str_field(question, "question"),
                "kind": "multihop",
                "split": split,
                "facts": _question_facts(question, corpus, paragraphs),
                "meta": {
                    "answer": question["answer"],
                    "gold_answers": _clean_gold_answers([_str_field(question, "answer")]),
                    "type": _str_field(question, "type"),
                    "level": question["level"],
                    "supporting_facts": question["supporting_facts"],
                    "source_index": index,
                },
            }
        )
    return records
