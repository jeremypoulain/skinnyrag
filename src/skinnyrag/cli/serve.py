"""The ``serve-decider`` command: the self-hosted Decider scoring server."""

import argparse
from pathlib import Path

from skinnyrag import defaults
from skinnyrag.cli._help import add_command
from skinnyrag.server.decider import serve_decider

__all__ = ["add_parser", "run_serve_decider"]


def add_parser(subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Declare the ``serve-decider`` command.

    :param subparsers: The subcommand group of the main parser.
    """
    # serve-decider: load the Decider checkpoint and serve /health and /score until stopped.
    serve_parser = add_command(
        subparsers,
        "serve-decider",
        summary="serve the Decider of the BF16 setup on this machine (needs a CUDA GPU)",
        usage="[--checkpoint-path DIR] [--port PORT] [options]",
        details="""\
Load Perplexity Decider Flash v1.3 on the GPU and serve it until stopped. It needs the [server] extra:
pip install "skinnyrag[server]". The NVFP4 setup doesn't use this command: its decision model runs on vLLM.

The command doesn't return, so start it in the background or in another terminal. GET /health answers 503 while
the model loads, then 200. Then give the server to the other commands: --decider http://127.0.0.1:8200""",
        examples="""\
  skinnyrag serve-decider --checkpoint-path pplx-decider-flash-v1.3""",
    )
    _add_serve_decider_arguments(serve_parser)
    serve_parser.set_defaults(handler=run_serve_decider)


def _add_serve_decider_arguments(subparser: argparse.ArgumentParser) -> None:
    """Add the options of the ``serve-decider`` command.

    :param subparser: The subparser to extend.
    """
    subparser.add_argument(
        "--host", default=defaults.DECIDER_SERVER_HOST, help="interface to bind (default: 127.0.0.1, local only)"
    )
    subparser.add_argument(
        "--port", type=int, default=defaults.DECIDER_SERVER_PORT, help="TCP port (default: %(default)s)"
    )
    subparser.add_argument(
        "--fast", dest="fast", action="store_true", default=True, help="use the packed fast path (default)"
    )
    subparser.add_argument(
        "--no-fast", dest="fast", action="store_false", help="use the reference path, without the packed fast path"
    )
    subparser.add_argument(
        "--fp8",
        action="store_true",
        help="use FP8 in the fast path (needs an Ada or newer GPU; off by default)",
    )
    subparser.add_argument(
        "--checkpoint-path",
        metavar="DIR",
        default=None,
        help="local Decider checkpoint folder (default: load the pinned revision from Hugging Face)",
    )
    subparser.add_argument(
        "--revision",
        default=defaults.DECIDER_REVISION,
        help="checkpoint revision to load and report in /health (default: the pinned benchmark revision)",
    )


def run_serve_decider(arguments: argparse.Namespace) -> int:
    """Load the Decider checkpoint and serve until stopped with Ctrl-C.

    :param arguments: Parsed ``serve-decider`` arguments.
    :return: The exit code, 0 on a clean stop.
    :raises ImportError: The ``[server]`` extra or the Decider SDK is missing; the message names what to install.
    :raises ValueError: A setting is invalid, for example ``--fp8`` with ``--no-fast``.
    """
    # The server listens and answers 503 while the model loads, then blocks until Ctrl-C.
    serve_decider(
        host=arguments.host,
        port=arguments.port,
        fast=arguments.fast,
        fp8=arguments.fp8,
        checkpoint_path=Path(arguments.checkpoint_path) if arguments.checkpoint_path else None,
        revision=arguments.revision,
    )
    return 0
