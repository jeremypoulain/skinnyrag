"""The help texts: people and AI agents copy their examples, so each example must be a valid command line."""

import re
import shlex

import pytest

from skinnyrag.cli import _build_parser, main

COMMANDS = ["search", "run", "index", "prepare", "eval", "compare", "ask", "serve-decider"]


def _help_text(arguments, capsys):
    """Return what the command prints for ``--help``."""
    with pytest.raises(SystemExit) as exit_info:
        main([*arguments, "--help"])
    assert exit_info.value.code == 0
    return capsys.readouterr().out


@pytest.mark.parametrize("arguments", [[], *([command] for command in COMMANDS)], ids=["main", *COMMANDS])
def test_every_help_example_is_a_command_line_the_parser_accepts(arguments, capsys):
    # Bug caught: an option renamed or removed while the help still shows it, so a copied example fails.
    text = _help_text(arguments, capsys).replace("\\\n", " ")
    examples = re.findall(r"^  skinnyrag (.+)$", text, flags=re.MULTILINE)

    assert examples
    for example in examples:
        _build_parser().parse_args(shlex.split(example))


def test_the_usage_line_names_each_option_the_command_refuses_to_run_without(capsys):
    # Bug caught: --embedder and --decider shown as optional, so a caller learns they are required from an error.
    for command in ("search", "run", "ask"):
        usage = _help_text([command], capsys).split("\n\n")[0]
        assert "--embedder URL_OR_ROUTE --decider URL_OR_ROUTE" in usage
        assert "[--embedder" not in usage
