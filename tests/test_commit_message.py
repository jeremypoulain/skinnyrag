"""Commit message rules: the script that the commit-msg hook and CI run."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "check_commit_message.py"
SCRIPT_SPEC = importlib.util.spec_from_file_location("check_commit_message", SCRIPT_PATH)
check_commit_message = importlib.util.module_from_spec(SCRIPT_SPEC)
SCRIPT_SPEC.loader.exec_module(check_commit_message)


def test_row_after_a_comment_block_is_the_subject():
    # Bug caught: git's "Please enter the commit message" comment block leaving a blank subject line.
    message = (
        "\n# Please enter the commit message for your changes.\n"
        "# Lines starting with '#' are ignored.\n\nAdd the requery cache\n"
    )
    assert check_commit_message.find_errors(message) == []


@pytest.mark.parametrize(
    "message",
    [
        "Merge the seed hit lists by round-robin interleave",
        "Keep pool order for the Decider inputs\n\nThe pool was resorted by dense score.",
        "Refuse a Decider server that reports another revision",
        'Revert "Add the embedding cache"',
        "Merge branch 'requery' into main",
        "2Wiki: keep the title order in the gold spans",
    ],
)
def test_valid_messages_pass(message):
    # Bug caught: a valid message shape refused, blocking a correct commit or pull request title.
    assert check_commit_message.find_errors(message) == []


@pytest.mark.parametrize(
    ("message", "expected_fragment"),
    [
        ("feat(requery): add round-robin merge", "without a 'type:' prefix"),
        ("add the requery stage", "capital letter"),
        ("Add the requery stage.", "period"),
        ("Add " + "x" * 90, "within 90 characters"),
        ("Add the requery stage\nBody without an empty line", "second line"),
        ("Merge the seed hit lists.", "period"),
        ("", "empty"),
    ],
)
def test_invalid_messages_fail(message, expected_fragment):
    # Bug caught: an invalid message shape accepted, or refused with a message that does not say why.
    errors = check_commit_message.find_errors(message)

    assert any(expected_fragment in error for error in errors)
