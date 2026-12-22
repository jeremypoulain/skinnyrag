"""Command-line entry point. The only module that configures logging and writes to stdout.

Commands: ``search`` (one question), ``ask`` (one generated answer), ``run`` (a question file, bulk or
per question), ``index`` (build an index from documents), ``prepare`` (write one of the five benchmarks),
``eval`` (recall metrics of a run), ``compare`` (paired comparison of runs) and
``serve-decider`` (the self-hosted Decider scoring server).
"""

import argparse
import logging
import sys

from skinnyrag import __version__
from skinnyrag.cli import ask, evaluate, index, search, serve
from skinnyrag.cli._help import MAIN_DESCRIPTION, MAIN_EPILOG
from skinnyrag.errors import SkinnyRAGError

__all__ = ["main"]


def _build_parser() -> argparse.ArgumentParser:
    """Declare the main parser and the subcommands. Each command module holds its own options and help text."""
    # Build the parser with its version flag and its subcommand group.
    parser = argparse.ArgumentParser(
        prog="skinnyrag",
        usage="skinnyrag <command> [arguments]",
        description=MAIN_DESCRIPTION,
        epilog=MAIN_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--version", action="version", version=__version__, help="print the version and exit")
    subparsers = parser.add_subparsers(dest="command", title="commands", metavar="<command>")

    # Each command module declares its commands and the handler that runs each one.
    search.add_parsers(subparsers)
    index.add_parsers(subparsers)
    evaluate.add_parsers(subparsers)
    ask.add_parser(subparsers)
    serve.add_parser(subparsers)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and run one subcommand."""
    # Parse first, so --version and --help work before any logging is configured.
    parser = _build_parser()
    arguments = parser.parse_args(argv)
    if arguments.command is None:
        parser.print_help()
        return

    # The CLI is the only place that configures logging.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # Milvus Lite imports faiss, which logs at INFO each CPU-specific build it cannot find before it falls back.
    logging.getLogger("faiss").setLevel(logging.WARNING)
    try:
        # Run the one subcommand that was named; each handler prints at most one summary line.
        exit_code: int = arguments.handler(arguments)
    except (ImportError, SkinnyRAGError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from None
    if exit_code != 0:
        raise SystemExit(exit_code)
