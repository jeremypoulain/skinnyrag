"""The ``search`` and ``run`` commands: one question, or a question file written to a run file.

The run workflow itself lives in :mod:`skinnyrag.run_file`; this module parses and checks the options, calls it,
and prints.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from skinnyrag import defaults
from skinnyrag.cli._help import add_command
from skinnyrag.cli._options import (
    add_endpoint_arguments,
    add_generation_arguments,
    generator_settings,
    open_rag,
    write_lines,
)
from skinnyrag.run_file import (
    AnswerOptions,
    SearchOptions,
    add_answers,
    hit_as_dict,
    ranking_records,
    read_question_rows,
    retrieve_records,
    whole_document_corpus,
    write_run_file,
)

__all__ = ["add_parsers", "run_questions", "run_search"]


def add_parsers(subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Declare the ``search`` and ``run`` commands.

    :param subparsers: The subcommand group of the main parser.
    """
    # search: one question, hits as JSON lines.
    search_parser = add_command(
        subparsers,
        "search",
        summary="print the best passages for one question, as JSON lines",
        usage="INDEX_DIR QUESTION --embedder URL_OR_ROUTE --decider URL_OR_ROUTE [options]",
        details="""\
Find the passages that answer one question. No text is generated.

Prints one JSON object per passage, best first, with the keys rank, passage_id, score, scored_by, source_id,
source_version, start, end and text. A score above 0 means that the Decider leans to "yes, this passage helps".
source_id, start and end locate the passage in the source document.""",
        examples="""\
  skinnyrag search my_index "Who directed the sequel?" --embedder openrouter --decider openrouter
  skinnyrag search my_index "Who directed the sequel?" --top-k 10 --embedder http://127.0.0.1:8001/v1 \\
    --decider http://127.0.0.1:8300/v1""",
    )
    search_parser.add_argument("index_dir", metavar="INDEX_DIR", help="index directory built by skinnyrag index")
    search_parser.add_argument("question", metavar="QUESTION", help="the question, in quotes")
    search_parser.add_argument("--trace", action="store_true", help="also print the stage timings, as a last JSON line")
    add_endpoint_arguments(search_parser)
    search_parser.set_defaults(handler=run_search)

    # run: a question file, in bulk by default.
    run_parser = add_command(
        subparsers,
        "run",
        summary="search every question of a file and write a run file, for eval and compare",
        usage="INDEX_DIR --questions FILE --out FILE --embedder URL_OR_ROUTE --decider URL_OR_ROUTE [options]",
        details="""\
Search every question of a JSONL file, and write one JSON line per question to the --out file.

Each input line is an object with "question", and optionally "query_id" and "split". Each output line has
query_id, question and ranked: the whole ranked pool of passages, best first. An existing --out file is replaced.
Nothing is printed on success. Score the file with skinnyrag eval.

Three variants:
  --generate              also write one answer per question with a chat model (paid on most providers)
  --generate --ranking    answer from an earlier run file, with no search: needs no embedder and no Decider
  --embed-ahead           only fill the --embedding-cache file: needs no Decider and no --out""",
        examples="""\
  skinnyrag run my_index --questions questions.jsonl --out run.jsonl --embedder openrouter --decider openrouter
  skinnyrag run my_index --questions questions.jsonl --out answers.jsonl --ranking run.jsonl --generate \\
    --provider openrouter --model openai/gpt-4o-mini --answer-cache answers.sqlite3
  skinnyrag run my_index --questions questions.jsonl --embed-ahead --embedding-cache vectors.sqlite3 \\
    --embedder http://127.0.0.1:8001/v1""",
    )
    run_parser.add_argument("index_dir", metavar="INDEX_DIR", help="index directory built by skinnyrag index")
    run_parser.add_argument("--questions", metavar="FILE", required=True, help="required: questions JSONL file")
    run_parser.add_argument(
        "--out", metavar="FILE", default=None, help="run file to write; required, except with --embed-ahead"
    )
    run_parser.add_argument(
        "--split", choices=["test", "dev", "select"], default=None, help="keep only this split (default: all)"
    )
    run_parser.add_argument("--per-question", action="store_true", help="search one question at a time, as for latency")
    run_parser.add_argument("--trace", action="store_true", help="record stage timings (implies --per-question)")
    run_parser.add_argument(
        "--embed-ahead", action="store_true", help="only fill the embedding cache, with no Decider call"
    )
    run_parser.add_argument(
        "--chunk-size",
        metavar="N",
        type=int,
        default=defaults.BULK_CHUNK_SIZE,
        help="questions searched together in bulk mode (default: %(default)s)",
    )
    run_parser.add_argument(
        "--decider-parallel-requests",
        metavar="N",
        type=int,
        default=defaults.DECIDER_PARALLEL_REQUESTS,
        help="Decider calls sent at the same time in bulk mode: 1 for your own GPU server, more for openrouter "
        "(default: %(default)s)",
    )
    add_endpoint_arguments(run_parser)

    # Generation after retrieval: one answer per question, from the first --passages passages of its pool.
    run_parser.add_argument(
        "--generate", action="store_true", help="also generate one answer per question (needs --provider, --model)"
    )
    add_generation_arguments(run_parser, "Used with --generate only, which needs --provider and --model.")
    run_parser.add_argument(
        "--passages",
        metavar="N",
        type=int,
        default=defaults.READER_PASSAGES,
        help="passages of the ranked pool shown to the model; 0 asks with no passage (closed book, reader_v1) "
        "(default: %(default)s)",
    )
    run_parser.add_argument(
        "--ranking",
        metavar="FILE",
        default=None,
        help="run JSONL whose ranked pools are used instead of running retrieval (needs --generate)",
    )
    run_parser.add_argument(
        "--corpus",
        metavar="DIR",
        default=None,
        help="corpus folder, for hipporag_qa_v1, which shows whole documents "
        "(default: corpus/ next to the questions file)",
    )
    run_parser.set_defaults(handler=run_questions)


def run_search(arguments: argparse.Namespace) -> int:
    """Run one question and print its hits.

    :param arguments: Parsed ``search`` arguments.
    :return: The exit code, 0 on success.
    """
    # Open the chain for this one question and print each hit as one JSON line.
    with open_rag(arguments) as rag:
        result = rag.search(arguments.question, top_k=arguments.top_k, trace=arguments.trace)
        for hit in result.hits:
            print(json.dumps(hit_as_dict(hit), ensure_ascii=False))
        if arguments.trace and result.timings is not None:
            print(json.dumps({"timings": asdict(result.timings)}))
    return 0


def run_questions(arguments: argparse.Namespace) -> int:
    """Run a question file and write one JSON line per question (``query_id``, the ranked pool, timings).

    With ``--generate``, each line also holds the answer generated from the first ``--passages`` passages of
    the pool. With ``--ranking``, the pools come from that run file and no retrieval runs.

    :param arguments: Parsed ``run`` arguments.
    :return: The exit code, 0 on success.
    :raises ValueError: A missing or contradictory option, or a ranking file without a question of the file.
    """
    # Read the questions and check the options first, so a bad input fails before any client opens.
    rows = read_question_rows(Path(arguments.questions), arguments.split)
    if not arguments.embed_ahead and not arguments.out:
        raise ValueError("--out <run.jsonl> is required unless --embed-ahead is given")
    _check_generation_options(arguments)
    answer_options = _answer_options(arguments) if arguments.generate else None

    # A ranking file replaces retrieval: only the index is opened, to read the passage texts.
    if arguments.ranking is not None and answer_options is not None:
        run = ranking_records(arguments.ranking, Path(arguments.index_dir), rows, answer_options)
    else:
        # Open the chain once for every question in the file, with one Decider connection per parallel call.
        with open_rag(arguments, arguments.decider_parallel_requests) as rag:
            # Embed-ahead only fills the embedding caches; the Decider phase can run later on its own.
            if arguments.embed_ahead:
                report = rag.embed_ahead([question for _query_id, question in rows], chunk_size=arguments.chunk_size)
                payload = json.dumps({"embed_ahead": asdict(report)})
                if arguments.out:
                    write_lines(Path(arguments.out), [payload])
                else:
                    print(payload)
                return 0
            search_options = SearchOptions(
                top_k=arguments.top_k,
                per_question=arguments.per_question,
                trace=arguments.trace,
                chunk_size=arguments.chunk_size,
                decider_parallel_requests=arguments.decider_parallel_requests,
            )
            run = retrieve_records(rag, rows, search_options)

    # Generate after retrieval, so each question is retrieved once whatever the reader. The run file is
    # written even when generation stops, so the retrieval and the answers already paid for are kept.
    try:
        if answer_options is not None:
            add_answers(answer_options, rows, run)
    finally:
        write_run_file(Path(arguments.out), run.records)
    return 0


def _answer_options(arguments: argparse.Namespace) -> AnswerOptions:
    """Build the answer options of ``run --generate``; a whole-document prompt reads the corpus folder.

    :param arguments: Parsed ``run`` arguments, with ``--generate``.
    :return: The answer options.
    :raises ValueError: The corpus folder of a whole-document prompt doesn't exist, or ``--passages`` is invalid.
    """
    corpus_dir = Path(arguments.corpus) if arguments.corpus else Path(arguments.questions).parent / "corpus"
    return AnswerOptions(
        generator=generator_settings(arguments),
        passages=arguments.passages,
        corpus=whole_document_corpus(arguments.prompt_version, corpus_dir),
    )


def _check_generation_options(arguments: argparse.Namespace) -> None:
    """Refuse generation flags that cannot work together, before any client opens.

    :param arguments: Parsed ``run`` arguments.
    :raises ValueError: A generation option without ``--generate``, a missing provider or model, or
        ``--generate`` with ``--embed-ahead``.
    """
    # The ranking file and the generation options only make sense with --generate.
    if not arguments.generate:
        if arguments.ranking is not None:
            raise ValueError("--ranking needs --generate: it gives the pools to generate from")
        if arguments.provider is not None or arguments.model is not None:
            raise ValueError("--provider and --model need --generate: add --generate to write answers")
        return

    # Generation needs a provider and a model, and is not part of the embed-ahead phase.
    if arguments.embed_ahead:
        raise ValueError("--generate cannot run with --embed-ahead: fill the embedding caches first, then generate")
    if arguments.provider is None or arguments.model is None:
        raise ValueError("--generate needs --provider and --model: give the chat provider and the model name")
