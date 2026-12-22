"""The ``index`` and ``prepare`` commands: build an index from documents, or write one of the five benchmarks."""

import argparse
from pathlib import Path

from skinnyrag.chain import SkinnyRAG
from skinnyrag.cli._help import add_command
from skinnyrag.cli._options import EmbedderChoice, add_embedder_arguments, cache_settings, embedder_settings
from skinnyrag.eval.prepare import prepare_benchmark
from skinnyrag.eval.question_sets import QuestionSet
from skinnyrag.eval.sources import Benchmark, download_sources
from skinnyrag.indexing.documents import load_documents

__all__ = ["add_parsers", "run_index", "run_prepare"]


def add_parsers(subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Declare the ``index`` and ``prepare`` commands.

    :param subparsers: The subcommand group of the main parser.
    """
    # index: chunk and embed a document folder or JSONL file into a new index.
    index_parser = add_command(
        subparsers,
        "index",
        summary="build an index from a folder or a JSONL file of documents",
        usage="DOCS --out INDEX_DIR --embedder URL_OR_ROUTE [options]",
        details="""\
Split the documents into passages, embed them, and write an index directory. No LLM is called.

DOCS is a folder of .md and .txt files (other files are ignored), or a .jsonl file whose lines are objects with
the strings "id" and "text". Prints one summary line with the number of passages and documents.""",
        examples="""\
  skinnyrag index docs/ --out my_index --embedder openrouter
  skinnyrag index documents.jsonl --out my_index --embedder http://127.0.0.1:8001/v1 --cache vectors.sqlite3""",
    )
    index_parser.add_argument("docs", metavar="DOCS", help="folder of .md and .txt files, or a .jsonl file")
    index_parser.add_argument(
        "--out", metavar="INDEX_DIR", required=True, help="required: the new index directory to create"
    )
    add_embedder_arguments(index_parser)
    index_parser.add_argument(
        "--cache",
        "--embedding-cache",
        dest="embedding_cache",
        metavar="FILE",
        default=None,
        help="SQLite cache of the vectors: an interrupted or repeated build embeds only the missing passages",
    )
    index_parser.set_defaults(handler=run_index)

    # prepare: write one benchmark corpus and questions file; downloads only with --download.
    prepare_parser = add_command(
        subparsers,
        "prepare",
        summary="write the corpus and the questions of one benchmark",
        usage="BENCHMARK --out DIR [--download] [options]",
        details="""\
Write one question set of a benchmark to the --out directory: corpus/ (give it to skinnyrag index) and
questions.jsonl (give it to skinnyrag run and eval). Prints one summary line. Calls no model.""",
        examples="""\
  skinnyrag prepare musique --out data/musique --download
  skinnyrag prepare 2wiki --set dev --out data/2wiki-dev --source-dir data/raw/2wiki --download""",
    )
    prepare_parser.add_argument("benchmark", metavar="BENCHMARK", help="musique, 2wiki, hotpotqa, nq or popqa")
    prepare_parser.add_argument("--out", metavar="DIR", required=True, help="required: the output directory")
    prepare_parser.add_argument(
        "--set",
        dest="question_set",
        choices=[member.value for member in QuestionSet],
        default=QuestionSet.TEST.value,
        help="test: the 1,000 HippoRAG 2 questions (default); dev and select: other questions, for musique, 2wiki and "
        "hotpotqa only",
    )
    prepare_parser.add_argument(
        "--source-dir",
        metavar="DIR",
        default=None,
        help="folder of the raw files (default: raw/ in the --out directory)",
    )
    prepare_parser.add_argument(
        "--download", action="store_true", help="download the missing raw files; without it, they must already be there"
    )
    prepare_parser.set_defaults(handler=run_prepare)


def run_index(arguments: argparse.Namespace) -> int:
    """Build an index from documents and print a one-line summary.

    :param arguments: Parsed ``index`` arguments.
    :return: The exit code, 0 on success.
    """
    # Resolve the embedder settings and cache first; no server is contacted yet.
    cache = cache_settings(arguments.embedding_cache, False)
    embedder = embedder_settings(
        EmbedderChoice(
            arguments.embedder,
            arguments.embedder_url,
            arguments.embedder_model,
            arguments.embedder_dimension,
            arguments.embedder_requests_per_minute,
            arguments.embedder_key_env,
            arguments.embedder_query_instruction,
            arguments.embedder_passage_instruction,
        ),
        cache,
        label="embedder",
    )
    if embedder is None:
        raise ValueError("--embedder <url-or-route> is required: give a local vLLM URL or a route name")

    # Read the documents, so a bad corpus fails before the embedder is contacted, then build the index.
    documents = list(load_documents(arguments.docs))
    manifest = SkinnyRAG.build(documents, arguments.out, embedder=embedder)
    print(f"indexed {manifest.passage_count} passages from {len(documents)} documents into {arguments.out}")
    return 0


def run_prepare(arguments: argparse.Namespace) -> int:
    """Prepare one benchmark and print a one-line summary; raw files download only with --download.

    :param arguments: Parsed ``prepare`` arguments.
    :return: The exit code, 0 on success.
    """
    # Resolve the benchmark and folders first, so a bad name fails before any file is read or fetched.
    benchmark = Benchmark.from_name(arguments.benchmark)
    out_dir = Path(arguments.out)
    source_dir = Path(arguments.source_dir) if arguments.source_dir else out_dir / "raw"

    question_set = QuestionSet(arguments.question_set)

    # Download the raw files only when asked, then prepare the question set and print its summary.
    drawn = question_set is not QuestionSet.TEST
    if arguments.download:
        download_sources(benchmark, source_dir, include_draw_source=drawn)
    report = prepare_benchmark(benchmark, source_dir, out_dir, question_set=question_set)
    print(
        f"prepared {report.benchmark} {report.question_set}: {report.documents} documents, "
        f"{report.questions} questions in {out_dir}"
    )
    return 0
