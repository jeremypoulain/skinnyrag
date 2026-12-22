"""Check that a commit message follows the repository format (CONTRIBUTING.md).

Run by the ``commit-msg`` pre-commit hook with the path of the message file, and
by the tests workflow on every commit of a pull request. Format:
a subject line in the imperative mood that starts with a capital letter, at most
90 characters and no final period, without a ``type:`` prefix; then an empty
line before any body.
"""

import re
import sys
from pathlib import Path

MAX_SUBJECT_LENGTH = 90
CONVENTIONAL_PREFIX = re.compile(r"^[a-z]+(\([^)]*\))?!?: ")
# Subjects that git itself writes for merges and reverts; a hand-written "Merge the lists" is still checked.
GIT_GENERATED_SUBJECT = re.compile(r"^(Merge (branch|remote-tracking branch|tag) '|Merge pull request #\d+ |Revert \")")


def find_errors(message: str) -> list[str]:
    """Return every rule the commit message breaks, empty when it is valid.

    :param message: Full commit message; lines starting with ``#`` are git comments.
    :return: One readable error per broken rule.
    """
    # Drop git comment lines and blank lines before the subject, then refuse an empty message.
    lines = [line for line in message.splitlines() if not line.startswith("#")]
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines or not lines[0].strip():
        return ["the message is empty"]

    # Merge and revert commits written by git keep their own subject format.
    subject = lines[0]
    if GIT_GENERATED_SUBJECT.match(subject):
        return []

    # Check the subject form and the blank second line, collecting one error per broken rule.
    errors: list[str] = []
    if CONVENTIONAL_PREFIX.match(subject):
        errors.append("write the subject as a sentence, without a 'type:' prefix")
    elif subject[0].isalpha() and not subject[0].isupper():
        errors.append("start the subject with a capital letter")
    if len(subject) > MAX_SUBJECT_LENGTH:
        errors.append(f"keep the subject within {MAX_SUBJECT_LENGTH} characters (got {len(subject)})")
    if subject.rstrip().endswith("."):
        errors.append("do not end the subject with a period")
    if subject != subject.strip():
        errors.append("remove leading or trailing spaces from the subject")
    if len(lines) > 1 and lines[1].strip():
        errors.append("leave the second line empty")
    return errors


def main(argv: list[str]) -> int:
    """Check the message file named on the command line and return the exit code."""
    # Refuse a wrong argument count, then report every format error found in the file.
    if len(argv) != 2:
        print("usage: check_commit_message.py <commit-message-file>", file=sys.stderr)
        return 2

    try:
        message = Path(argv[1]).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as read_error:
        print(f"commit message: cannot read {argv[1]}: {read_error}", file=sys.stderr)
        return 2
    errors = find_errors(message)
    for format_error in errors:
        print(f"commit message: {format_error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
