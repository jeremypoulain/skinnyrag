"""Help texts of the CLI, written so that a person or an AI agent can use each command from ``--help`` alone.

Every command declares its parser through :func:`add_command`, so each ``--help`` has the same parts in the same
order: the usage with the required options, what the command does, what it prints, its options, and examples.
"""

import argparse

__all__ = ["MAIN_DESCRIPTION", "MAIN_EPILOG", "add_command"]

MAIN_DESCRIPTION = """\
SkinnyRAG finds the passages that answer a question, including multi-hop questions, without a knowledge graph.
It needs an index of your documents and two models: an embedder and a decision model (the "Decider").
Both run on your own GPU servers (give their URLs) or on hosted routes (give a route name)."""

MAIN_EPILOG = """\
Typical order on your own documents:
  1. skinnyrag index   build the index (once)
  2. skinnyrag search  print the best passages for one question, as JSON lines
  3. skinnyrag ask     write an answer from these passages with a chat model (optional)

Typical order on a benchmark: prepare, index, run, eval, then compare for two runs.

Examples, without a GPU (needs OPENROUTER_API_KEY):
  skinnyrag index docs/ --out my_index --embedder openrouter
  skinnyrag search my_index "Who directed the sequel?" --embedder openrouter --decider openrouter

Examples, with the two local servers of the NVFP4 setup:
  skinnyrag index docs/ --out my_index --embedder http://127.0.0.1:8001/v1
  skinnyrag search my_index "Who directed the sequel?" --embedder http://127.0.0.1:8001/v1 \\
    --decider http://127.0.0.1:8300/v1

Rules that apply to every command:
  - Search an index with the same embedder that built it.
  - Results go to stdout, or to the --out file. Logs and errors go to stderr.
  - Exit code 0 means success. Exit code 2 means a wrong option, input or server: read the "error:" line on stderr.
  - No command asks a question or waits for input. Only serve-decider keeps running until it is stopped.

API keys, read from environment variables only (a .env file is not read):
  NVIDIA_NIM_API_KEY         --embedder nim, and a Decider URL on NIM
  DEEPINFRA_API_KEY          --embedder deepinfra
  OPENROUTER_API_KEY         --embedder openrouter, --decider openrouter, --provider openrouter
  OPENCODE_GO_API_KEY        --embedder opencode_go, --provider opencode_go
  SKINNYRAG_DECIDER_API_KEY  a serve-decider server that requires a key (optional)

Run "skinnyrag <command> --help" for the options, output format and examples of one command."""


def add_command(
    subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]",
    name: str,
    *,
    summary: str,
    usage: str,
    details: str,
    examples: str,
) -> argparse.ArgumentParser:
    """Declare one command with the help layout shared by all of them.

    :param subparsers: The subcommand group of the main parser.
    :param name: Command name.
    :param summary: One line for the command list of ``skinnyrag --help``.
    :param usage: Arguments of the usage line, required ones first. The usage line argparse builds lists every
        option as optional, also the ones the command refuses to run without.
    :param details: What the command does, needs and prints.
    :param examples: Full command lines, each indented by two spaces. A test parses every one of them.
    :return: The parser of the command, ready for its options.
    """
    return subparsers.add_parser(
        name,
        help=summary,
        usage=f"skinnyrag {name} {usage}",
        description=details,
        epilog=f"examples:\n{examples}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
