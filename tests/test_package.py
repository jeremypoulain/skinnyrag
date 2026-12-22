"""Package version: the CLI must print it and exit cleanly."""

import pytest

from skinnyrag import __version__
from skinnyrag.cli import main


def test_cli_prints_version(capsys):
    # Bug caught: a broken --version flag, or a version printed to stderr instead of stdout.
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])

    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == __version__
