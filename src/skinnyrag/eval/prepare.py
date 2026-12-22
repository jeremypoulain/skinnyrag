"""Prepare one question set of a benchmark: write its corpus as Markdown files and its questions as JSONL.

Every benchmark has a test set, the 1,000 HippoRAG 2 questions. MuSiQue, 2Wiki and HotpotQA also have a dev
set and a select set, drawn by ``question_sets.draw_question_sets`` and prepared like the test set. The
question records keep the benchmark format, written with sorted keys and no spaces. Their ``split`` field
names the question set.

``gold_answers.jsonl`` sits next to ``questions.jsonl``: for each question, every answer that counts as correct for
EM and F1, built with HippoRAG 2's rule. It is a separate file so the question file stays byte-identical.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

from skinnyrag import defaults
from skinnyrag.eval import _hotpotqa, _musique, _singlehop, _twowiki
from skinnyrag.eval._common import _as_record_list, read_json, read_jsonl, write_jsonl
from skinnyrag.eval.question_sets import QuestionSet, corpus_entries, draw_question_sets
from skinnyrag.eval.sources import Benchmark, DrawSource, verify_sources

__all__ = ["PrepareReport", "prepare_benchmark"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PrepareReport:
    """What one preparation wrote.

    :param benchmark: Benchmark name.
    :param question_set: Name of the question set: ``test``, ``dev`` or ``select``.
    :param documents: Markdown files written to ``corpus/``.
    :param questions: Question records written to ``questions.jsonl`` (questions with no valid gold are dropped).
    """

    benchmark: str
    question_set: str
    documents: int
    questions: int

    def __post_init__(self) -> None:
        """Refuse an empty benchmark name, an unknown question set or negative counts."""
        if not self.benchmark:
            raise ValueError("prepare report benchmark must be a non-empty string")
        if self.question_set not in {member.value for member in QuestionSet}:
            raise ValueError(f"prepare report question set must be test, dev or select, got {self.question_set!r}")
        if any(type(count) is not int or count < 0 for count in (self.documents, self.questions)):
            raise ValueError("prepare report counts must be non-negative integers")


def prepare_benchmark(
    benchmark: Benchmark,
    source_dir: Path,
    out_dir: Path,
    *,
    question_set: QuestionSet = QuestionSet.TEST,
    size: int = defaults.QUESTION_SET_SIZE,
    seed: int = defaults.QUESTION_SET_SEED,
) -> PrepareReport:
    """Write ``out_dir/corpus/*.md`` and ``out_dir/questions.jsonl`` for one question set of a benchmark.

    Markdown files left in ``out_dir/corpus`` by an earlier run and not written by this one are removed,
    exactly as in the benchmark runs.

    :param benchmark: Benchmark to prepare.
    :param source_dir: Folder with the raw files; they are checked with ``verify_sources`` first.
    :param out_dir: Output folder; created when missing. Use one folder per question set.
    :param question_set: ``TEST`` (the HippoRAG 2 questions), or ``DEV`` or ``SELECT`` (drawn questions, for
        MuSiQue, 2Wiki and HotpotQA only).
    :param size: Questions in the dev and select sets; not used for the test set. The benchmark value is 1,000.
    :param seed: Seed of the draw of the dev and select sets; not used for the test set. The benchmark value is 0.
    :return: Counts of what was written.
    :raises ValueError: Dev or select asked for NQ or PopQA, an invalid size or seed, or raw files that do not
        match each other.
    """
    # Read the test files; for dev and select, also draw the questions and build their corpus.
    drawn = question_set is not QuestionSet.TEST
    verify_sources(benchmark, source_dir, include_draw_source=drawn)
    raw_files = [read_json(source_dir / source_file.name) for source_file in benchmark.files]
    if drawn:
        raw_files = _drawn_raw_files(benchmark, source_dir, raw_files[0], question_set, size, seed)

    # Dispatch to the builder of the benchmark; every record gets the name of the question set.
    corpus_dir = out_dir / "corpus"
    split = question_set.value
    match benchmark:
        case Benchmark.MUSIQUE:
            records = _musique.prepare(raw_files, corpus_dir, split=split)
        case Benchmark.TWOWIKI:
            records = _twowiki.prepare(raw_files, corpus_dir, split=split)
        case Benchmark.HOTPOTQA:
            records = _hotpotqa.prepare(raw_files, corpus_dir, split=split)
        case Benchmark.NQ:
            records = _singlehop.prepare("nq", raw_files, corpus_dir, split=split)
        case Benchmark.POPQA:
            records = _singlehop.prepare("popqa", raw_files, corpus_dir, split=split)

    # Write the questions and the gold answer lists apart, so questions.jsonl keeps the benchmark format.
    # Each builder removed corpus files it did not write.
    gold_records = _take_gold_answers(records)
    write_jsonl(out_dir / "questions.jsonl", records)
    write_jsonl(out_dir / "gold_answers.jsonl", gold_records)
    report = PrepareReport(
        benchmark=benchmark.cli_name,
        question_set=split,
        documents=len(list(corpus_dir.glob("*.md"))),
        questions=len(records),
    )
    logger.info(
        "prepared %s %s: %s documents, %s questions in %s",
        report.benchmark,
        report.question_set,
        report.documents,
        report.questions,
        out_dir,
    )
    return report


def _drawn_raw_files(
    benchmark: Benchmark,
    source_dir: Path,
    test_questions: object,
    question_set: QuestionSet,
    size: int,
    seed: int,
) -> list[object]:
    """Draw the dev and select questions, and return one of the two sets with its corpus, as raw files.

    Both sets are always drawn, because the select set depends on the dev set.

    :param benchmark: MuSiQue, 2Wiki or HotpotQA.
    :param source_dir: Folder with the checked raw files.
    :param test_questions: The decoded HippoRAG 2 test question file.
    :param question_set: ``DEV`` or ``SELECT``.
    :param size: Questions per set.
    :param seed: Seed of the draw.
    :return: ``[questions, corpus]`` in the HippoRAG 2 format, ready for the benchmark builder.
    """
    # Read the draw source (JSON Lines for MuSiQue, JSON otherwise), then check both files are lists of records.
    draw_source = DrawSource.for_benchmark(benchmark)
    if draw_source is None:
        raise ValueError(f"{benchmark.cli_name} has only test questions: prepare it with `--set test`")
    source_path = source_dir / draw_source.file.name
    source_questions = read_jsonl(source_path) if source_path.suffix == ".jsonl" else read_json(source_path)
    test_records = _as_record_list(test_questions, f"{benchmark.cli_name} test questions")
    source_records = _as_record_list(source_questions, source_path.name)

    # Draw both sets, keep the one asked for, and build its corpus from its own questions.
    drawn = draw_question_sets(benchmark, test_records, source_records, size=size, seed=seed)
    questions = drawn.dev if question_set is QuestionSet.DEV else drawn.select
    return [questions, corpus_entries(benchmark, questions)]


def _take_gold_answers(records: list[dict[str, object]]) -> list[dict[str, object]]:
    """Remove ``meta.gold_answers`` from each question record and return them as ``gold_answers.jsonl`` records.

    The gold answer lists follow HippoRAG 2's evaluation (all accepted answers and aliases). They live in their
    own file because the ``questions.jsonl`` format has no such field.

    :param records: Question records built by a benchmark builder; changed in place.
    :return: One ``{"query_id", "gold_answers"}`` record per question, in the same order.
    :raises ValueError: A record has no ``meta.gold_answers`` list, which is a bug in its builder.
    """
    gold_records: list[dict[str, object]] = []
    for record in records:
        meta = record.get("meta")
        gold_answers = meta.pop("gold_answers", None) if isinstance(meta, dict) else None
        if not isinstance(gold_answers, list):
            raise ValueError(f"question {record.get('query_id')!r} has no meta.gold_answers list: fix its builder")
        gold_records.append({"query_id": record["query_id"], "gold_answers": gold_answers})
    return gold_records
