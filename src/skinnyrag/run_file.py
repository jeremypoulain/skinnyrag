"""Run a question file and write a run file: the workflow behind ``skinnyrag run``, without the command line.

A run file holds one JSON line per question: its ``query_id``, the ranked pool (spans, no text), the hits and the
stage timings. With generation, each line also holds the answer made from the first passages of the pool.

The steps are plain functions, so a script can run them without ``argparse``:

1. :func:`read_question_rows` reads the questions;
2. :func:`retrieve_records` runs retrieval, or :func:`ranking_records` copies the pools of an existing run file;
3. :func:`add_answers` generates one answer per question, when asked;
4. :func:`write_run_file` writes the lines.
"""

import json
import logging
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypeVar
from urllib.parse import urlsplit, urlunsplit

from skinnyrag import defaults
from skinnyrag.answers import ReaderOptions
from skinnyrag.chain import SkinnyRAG
from skinnyrag.clients.generation import ChatClient, GeneratorSettings
from skinnyrag.errors import ServiceError, SkinnyRAGError
from skinnyrag.eval.corpus_files import CorpusFiles, first_documents
from skinnyrag.eval.question_sets import QuestionSet
from skinnyrag.eval.runs import RankedSpan, read_run
from skinnyrag.prompts import CITED_PROMPT_VERSIONS, WHOLE_DOCUMENT_PROMPT_VERSIONS
from skinnyrag.retrieval.store import MilvusStore
from skinnyrag.types import GeneratedText, Generator, Hit, Passage

__all__ = [
    "MAX_FAILURES_IN_A_ROW",
    "QUESTION_FAILURE_STATUSES",
    "AnswerOptions",
    "RunRecords",
    "SearchOptions",
    "add_answers",
    "hit_as_dict",
    "ranking_records",
    "read_question_rows",
    "retrieve_records",
    "whole_document_corpus",
    "write_run_file",
]

logger = logging.getLogger(__name__)

QUESTION_FAILURE_STATUSES = frozenset({200, 400, 403, 422})
"""HTTP statuses of a failed answer that concern one question, not the run: an empty answer (200), a request
the provider refuses for its content (400, 422), or a content filter (403)."""

MAX_FAILURES_IN_A_ROW = 5
"""Failed answers in a row that stop the run: so many usually mean a wrong model or setting."""

_QUESTION_SETS = frozenset(member.value for member in QuestionSet)

# A pool entry: a passage with its text, or a span read from a run file.
_RankedT = TypeVar("_RankedT", Passage, RankedSpan)


@dataclass(frozen=True, slots=True)
class AnswerOptions:
    """How to generate the answers of a run.

    :param generator: ``GeneratorSettings`` for a chat client that :func:`add_answers` opens and closes, or a
        :class:`~skinnyrag.types.Generator` you wrote, which it uses but doesn't close.
    :param passages: Passages of each pool shown to the model, best first. 0 asks with no passage (closed book).
        A whole-document prompt shows this many distinct documents instead.
    :param corpus: The corpus files, for a prompt that shows whole documents; ``None`` for the other prompts.
    """

    generator: GeneratorSettings | Generator
    passages: int
    corpus: CorpusFiles | None = None

    @property
    def prompt_version(self) -> str:
        """The prompt of the generator: from its settings, or as :class:`~skinnyrag.answers.ReaderOptions` reads it."""
        if isinstance(self.generator, GeneratorSettings):
            return self.generator.prompt_version
        return ReaderOptions.of(self.generator).prompt_version

    @property
    def endpoint(self) -> str | None:
        """The URL the answers come from, without user name, password or query string; ``None`` when unknown.

        It comes from the settings, or from the ``endpoint`` attribute of a generator of your own, if it has one.
        Two servers can serve the same model under one provider name (``openai_compatible``), so the run file
        records it to tell them apart.
        """
        url = (
            self.generator.endpoint
            if isinstance(self.generator, GeneratorSettings)
            else getattr(self.generator, "endpoint", None)
        )
        if url is None:
            return None
        if not isinstance(url, str) or not url.strip():
            raise ValueError(f"the generator's endpoint must be a non-empty string or None, got {url!r}")
        return _without_credentials(url)

    def __post_init__(self) -> None:
        """Refuse a wrong ``passages``, a closed-book cited prompt, and a ``min_score`` a run file can't apply."""
        if self.passages < 0:
            raise ValueError(f"passages (--passages) must be 0 or more, got {self.passages}")
        if self.passages == 0 and self.prompt_version in CITED_PROMPT_VERSIONS:
            raise ValueError(
                f"passages 0 (closed book) cannot use {self.prompt_version}, which answers only from "
                "passages: use the prompt version reader_v1 (--prompt-version reader_v1)"
            )

        # Check a custom generator's endpoint now, not at the first answer.
        _ = self.endpoint

        # The pools of a run file hold no Decider scores, so a min_score could not make any question abstain.
        min_score = (
            self.generator.min_score
            if isinstance(self.generator, GeneratorSettings)
            else ReaderOptions.of(self.generator).min_score
        )
        if min_score is not None:
            raise ValueError(
                f"a run file answers every question, so the generator's min_score {min_score} would be ignored: "
                "set min_score=None, or use SkinnyRAG.answer, which abstains below it"
            )


@dataclass(frozen=True, slots=True)
class SearchOptions:
    """How to run the searches of a run.

    :param top_k: Hits per question.
    :param per_question: Search one question at a time, as for latency. The rankings are the same as in bulk.
    :param trace: Record the stage timings of each question; implies ``per_question``.
    :param chunk_size: Questions per bulk chunk.
    :param decider_parallel_requests: Decider calls in flight at once in bulk mode.
    """

    top_k: int = defaults.DEFAULT_TOP_K
    per_question: bool = False
    trace: bool = False
    chunk_size: int = defaults.BULK_CHUNK_SIZE
    decider_parallel_requests: int = defaults.DECIDER_PARALLEL_REQUESTS


@dataclass(frozen=True, slots=True)
class RunRecords:
    """The lines of a run file before they are written, with the pool of each question.

    :param records: One JSON-ready record per question, in question order. :func:`add_answers` adds the answer
        fields to them, in place.
    :param pools: The passages of each pool, with their texts, best first. For a ranking file, only the
        passages that will be shown are read.
    """

    records: list[dict[str, object]]
    pools: list[list[Passage]]


def read_question_rows(path: Path, split: str | None) -> list[tuple[str, str]]:
    """Read a questions JSONL file into (query identifier, question) pairs, optionally filtered by split.

    :param path: Questions file path.
    :param split: ``"test"``, ``"dev"`` or ``"select"`` to keep only that split, or ``None`` for all rows.
    :return: Pairs in file order. A row with no ``query_id`` or ``id`` gets ``question-<line number>``.
    :raises ValueError: A row has no question text, or two rows share one identifier.
    :raises OSError: The file cannot be read.
    """
    rows: list[tuple[str, str]] = []
    line_by_query_id: dict[str, int] = {}
    with path.open(encoding="utf-8") as source:
        for line_index, line in enumerate(source):
            if not line.strip():
                continue

            # Read the row and keep the requested split.
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"questions file {path} line {line_index + 1} is not valid JSON ({error.msg})"
                ) from error
            if not isinstance(row, dict):
                raise ValueError(
                    f"questions file {path} line {line_index + 1} is not a JSON object: give one JSON object per line"
                )
            # A prepared question file names its set; an unknown name stops here, before any paid call,
            # as eval would refuse it later.
            row_split = row.get("split")
            if row_split is not None and row_split not in _QUESTION_SETS:
                raise ValueError(
                    f"questions file {path} line {line_index + 1} has split {row_split!r}: use 'test', 'dev' or "
                    "'select', or prepare the question file again with `skinnyrag prepare`"
                )
            if split is not None and row_split != split:
                continue
            question = row.get("question")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(
                    f"questions file {path} line {line_index + 1} has no question text: "
                    'give each row a non-empty "question"'
                )

            # The first identifier field present is used as is, even a falsy one such as 0.
            raw_query_id = row.get("query_id")
            if raw_query_id is None:
                raw_query_id = row.get("id")
            if raw_query_id is None:
                query_id = f"question-{line_index + 1}"
            else:
                query_id = str(raw_query_id)
                if not query_id.strip():
                    raise ValueError(
                        f"questions file {path} line {line_index + 1} has an empty query_id: "
                        "give a non-empty query_id or leave the field out"
                    )

            # A repeated identifier would be paid twice now and refused later by `skinnyrag eval`.
            if query_id in line_by_query_id:
                raise ValueError(
                    f"questions file {path} line {line_index + 1} repeats query_id {query_id!r} "
                    f"of line {line_by_query_id[query_id]}: give each question its own query_id"
                )
            line_by_query_id[query_id] = line_index + 1
            rows.append((query_id, question))
    return rows


def whole_document_corpus(prompt_version: str, corpus_dir: Path) -> CorpusFiles | None:
    """Return the corpus folder that a whole-document prompt reads, or ``None`` for the other prompts.

    :param prompt_version: Prompt the answers are generated with.
    :param corpus_dir: The folder of the corpus files the index was built from.
    :return: The corpus files for ``hipporag_qa_v1`` or ``hyperaddress_qa_v1``, else ``None``.
    :raises ValueError: The prompt shows whole documents and the corpus folder doesn't exist.
    """
    if prompt_version not in WHOLE_DOCUMENT_PROMPT_VERSIONS:
        return None
    if not corpus_dir.is_dir():
        raise ValueError(
            f"{prompt_version} shows whole documents and reads them from {corpus_dir}, which does not "
            "exist: give the corpus folder with --corpus"
        )
    return CorpusFiles(corpus_dir)


def hit_as_dict(hit: Hit) -> dict[str, object]:
    """Render one hit as a JSON-ready dictionary: rank, passage id and span, score and text."""
    return {
        "rank": hit.rank,
        "passage_id": hit.passage.passage_id,
        "score": hit.score,
        "scored_by": hit.scored_by,
        "source_id": hit.passage.source_id,
        "source_version": hit.passage.source_version,
        "start": hit.passage.start,
        "end": hit.passage.end,
        "text": hit.passage.text,
    }


def retrieve_records(rag: SkinnyRAG, rows: Sequence[tuple[str, str]], options: SearchOptions) -> RunRecords:
    """Search every question and build its run record, with the whole ranked pool.

    :param rag: An open chain.
    :param rows: Questions, as (query identifier, question) pairs.
    :param options: How to run the searches.
    :return: One record and one pool per question, in question order.
    """
    # Bulk by default; per question (and with timings) search one question at a time, with the same rankings.
    questions = [question for _query_id, question in rows]
    if options.per_question or options.trace:
        results = [rag.search(question, top_k=options.top_k, trace=options.trace) for question in questions]
    else:
        results = rag.search_many(
            questions,
            top_k=options.top_k,
            chunk_size=options.chunk_size,
            decider_parallel_requests=options.decider_parallel_requests,
        )

    # Read the span of every ranked passage in one index query, after the searches and their timings.
    pool_ids = list(dict.fromkeys(passage_id for result in results for passage_id in result.pool_ids))
    passages = {passage.passage_id: passage for passage in rag.passages(pool_ids)}

    # Build one record per question: identifier, the ranked pool with spans, hits and timings.
    records: list[dict[str, object]] = [
        {
            "query_id": query_id,
            "question": question,
            "ranked": [_ranked_entry(rank, passages[passage_id]) for rank, passage_id in enumerate(result.pool_ids, 1)],
            "hits": [hit_as_dict(hit) for hit in result.hits],
            "timings": asdict(result.timings) if result.timings is not None else None,
        }
        for (query_id, question), result in zip(rows, results, strict=True)
    ]
    pools = [[passages[passage_id] for passage_id in result.pool_ids] for result in results]
    return RunRecords(records=records, pools=pools)


def ranking_records(
    ranking_path: str,
    index_dir: Path,
    rows: Sequence[tuple[str, str]],
    options: AnswerOptions,
) -> RunRecords:
    """Copy the ranked pools of an existing run file, with no retrieval, and read the passages to show.

    The pools are copied as they are, so ``skinnyrag eval`` scores the same retrieval next to the new answers.

    :param ranking_path: The run file whose pools are reused, as given; each record names it.
    :param index_dir: The index the run file was made from; only its passage texts are read.
    :param rows: Questions to answer, as (query identifier, question) pairs.
    :param options: How the answers will be generated; it decides which passages are shown.
    :return: One record per question, and the passages shown for each one.
    :raises ValueError: The run file has no pool for one of the questions.
    """
    # Every question of the file (or of the split) needs a pool in the run file.
    rankings = read_run(Path(ranking_path))
    missing = [query_id for query_id, _question in rows if query_id not in rankings]
    if missing:
        raise ValueError(
            f"{ranking_path} has no ranked pool for {len(missing)} of {len(rows)} questions "
            f"(first: {missing[0]!r}): give the ranking made from this questions file, or choose the split with --split"
        )

    # Read the texts of the passages that will be shown, in one index query. A whole-document prompt may need
    # passages past the first --passages, when two of them come from one document.
    shown_spans = {
        query_id: _shown_part(rankings[query_id], options.passages, options.corpus) for query_id, _question in rows
    }
    shown_ids = [span.passage_id for spans in shown_spans.values() for span in spans]
    with MilvusStore.open(index_dir) as store:
        passages = {passage.passage_id: passage for passage in store.passages(list(dict.fromkeys(shown_ids)))}

    # Copy each pool as it is; the answers are added later.
    records: list[dict[str, object]] = [
        {
            "query_id": query_id,
            "question": question,
            "ranked": [
                {
                    "rank": rank,
                    "passage_id": span.passage_id,
                    "source_id": span.source_id,
                    "source_version": span.source_version,
                    "start": span.start,
                    "end": span.end,
                }
                for rank, span in enumerate(rankings[query_id], 1)
            ],
            "hits": [],
            "timings": None,
            "ranking": ranking_path,
        }
        for query_id, question in rows
    ]
    pools = [[passages[span.passage_id] for span in shown_spans[query_id]] for query_id, _question in rows]
    return RunRecords(records=records, pools=pools)


def add_answers(options: AnswerOptions, rows: Sequence[tuple[str, str]], run: RunRecords) -> None:
    """Generate one answer per question and add its fields to the question's record, then log the cost.

    A failure that concerns one question only (see :data:`QUESTION_FAILURE_STATUSES`) gives that question an
    empty answer and a ``generation_error``, and the run goes on. Any other error, or
    :data:`MAX_FAILURES_IN_A_ROW` such failures in a row, stops the run. The records keep the answers made so far,
    so the caller should still write the run file.

    :param options: How to generate the answers.
    :param rows: Questions, as (query identifier, question) pairs, in record order.
    :param run: The records and pools of the run; the records get the answer fields, in place.
    :raises SkinnyRAGError: Generation stopped; the records hold the answers made before.
    """
    # One generator for the whole file: a chat client keeps one connection and one answer cache.
    total_cost = 0.0
    priced = 0
    answered = 0
    failed = 0
    failures_in_a_row = 0
    with ExitStack() as owned:
        client = (
            owned.enter_context(ChatClient(options.generator))
            if isinstance(options.generator, GeneratorSettings)
            else options.generator
        )
        try:
            for (query_id, question), pool, record in zip(rows, run.pools, run.records, strict=True):
                shown = _shown_part(pool, options.passages, options.corpus)
                if options.corpus is not None:
                    shown = _whole_documents(shown, options.corpus)

                # A failure that concerns this question only is written to its record, and the run goes on.
                try:
                    generated = client.generate(question, shown)
                except ServiceError as error:
                    if error.status not in QUESTION_FAILURE_STATUSES:
                        raise
                    failed += 1
                    failures_in_a_row += 1
                    record.update(_failure_fields(error, options))
                    logger.warning("question %s gets no answer, the run goes on: %s", query_id, error)
                    if failures_in_a_row >= MAX_FAILURES_IN_A_ROW:
                        raise ServiceError(
                            f"{failures_in_a_row} answers in a row failed: check the model name and the generation "
                            "settings, then run again with the same --answer-cache",
                            route=error.route,
                            status=error.status,
                        ) from error
                    continue
                failures_in_a_row = 0
                record.update(_answer_fields(generated, shown, options))
                answered += 1
                if generated.usage.cost_usd is not None:
                    total_cost += generated.usage.cost_usd
                    priced += 1
        except SkinnyRAGError:
            # Say what is kept and how to go on; the caller still writes the run file.
            logger.warning(
                "generation stopped after %d of %d questions; the run file keeps them. Run again with the same "
                "--answer-cache to reuse every answer already paid for",
                answered + failed,
                len(run.records),
            )
            raise

    # Failed questions stay in the run file; eval counts them as wrong and reports how many there are.
    if failed:
        logger.warning(
            "%d of %d questions got no answer (see the warnings above); skinnyrag eval counts them as wrong",
            failed,
            len(run.records),
        )

    # The cost is the provider's own figure; answers read from the cache report it again. Some providers
    # report none, and a total of 0 would read as free.
    if priced == 0:
        logger.info(
            "generated %d answers with %s %r: the provider reported no cost for them",
            answered,
            options.generator.provider,
            options.generator.model,
        )
        return
    logger.info(
        "generated %d answers with %s %r: reported cost %.4f USD over the %d answers that carry a cost",
        answered,
        options.generator.provider,
        options.generator.model,
        total_cost,
        priced,
    )


def write_run_file(path: Path, records: Sequence[Mapping[str, object]]) -> None:
    """Write the records as a run file, one JSON line per question, replacing any file already there."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    path.write_text(text, encoding="utf-8")


def _shown_part(ranked: Sequence[_RankedT], passages: int, corpus: CorpusFiles | None) -> list[_RankedT]:
    """Return the start of a pool that the model is shown.

    :param ranked: Passages or spans of one pool, best first.
    :param passages: The ``--passages`` value.
    :param corpus: Corpus files for a whole-document prompt, which shows ``passages`` distinct documents;
        ``None`` shows the first ``passages`` entries.
    :return: The entries shown, best first.
    """
    if corpus is None:
        return list(ranked[:passages])
    return first_documents(ranked, passages)


def _whole_documents(passages: Sequence[Passage], corpus: CorpusFiles) -> list[Passage]:
    """Replace each passage by its whole source document, once per document, in rank order.

    A document split into several chunks is shown whole, as HippoRAG 2 shows its paragraphs. The document keeps
    the identifier of its best-ranked passage.

    :param passages: Passages shown, in rank order.
    :param corpus: Corpus files the index was built from.
    :return: One passage per source document, holding the whole document text.
    """
    documents: dict[tuple[str, str], Passage] = {}
    for passage in passages:
        key = (passage.source_id, passage.source_version)
        if key in documents:
            continue
        text = corpus.text(passage.source_id, passage.source_version)
        documents[key] = Passage(
            passage_id=passage.passage_id,
            text=text,
            source_id=passage.source_id,
            source_version=passage.source_version,
            start=0,
            end=len(text),
        )
    return list(documents.values())


def _failure_fields(error: ServiceError, options: AnswerOptions) -> Mapping[str, object]:
    """Render a failed answer as the fields added to its run record: an empty answer and the error message.

    :param error: Why the provider gave no answer for this question.
    :param options: How the answers are generated.
    :return: The answer fields; ``eval`` scores the empty answer as wrong and counts the failure.
    """
    return {
        "answer": "",
        "generation_error": str(error),
        "provider": options.generator.provider,
        "model": options.generator.model,
        "endpoint": options.endpoint,
        "prompt_version": options.prompt_version,
        "passages": options.passages,
        "finish_reason": None,
        "abstained": False,
        "citation_error": False,
        "cited_passage_ids": [],
    }


def _answer_fields(generated: GeneratedText, shown: Sequence[Passage], options: AnswerOptions) -> Mapping[str, object]:
    """Render one generated answer as the fields added to its run record.

    :param generated: The answer.
    :param shown: Passages given to the model, in rank order. Fewer than ``options.passages`` when the pool is
        shorter.
    :param options: How the answers are generated: the endpoint, prompt version and ``--passages`` value.
    :return: The answer fields, with the cited passages as passage ids.
    """
    return {
        "answer": generated.text,
        "provider": generated.provider,
        "model": generated.model,
        "endpoint": options.endpoint,
        "served_model": generated.served_model,
        "served_provider": generated.served_provider,
        "prompt_version": options.prompt_version,
        "passages": options.passages,
        "finish_reason": generated.finish_reason,
        "abstained": generated.abstained,
        "citation_error": generated.citation_error,
        "cited_passage_ids": [shown[index].passage_id for index in generated.cited_passages],
        "usage": asdict(generated.usage),
    }


def _ranked_entry(rank: int, passage: Passage) -> dict[str, object]:
    """Render one passage of the ranked pool for the run file: its rank and span, no text."""
    return {
        "rank": rank,
        "passage_id": passage.passage_id,
        "source_id": passage.source_id,
        "source_version": passage.source_version,
        "start": passage.start,
        "end": passage.end,
    }


def _without_credentials(url: str) -> str:
    """Return the URL without user name, password, query string and fragment, which may hold a key."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    if parts.port is not None:
        host = f"{host}:{parts.port}"
    return urlunsplit((parts.scheme, host, parts.path, "", ""))
