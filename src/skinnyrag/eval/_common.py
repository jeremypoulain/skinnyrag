"""Shared rules of the benchmark preparation: JSON input and output, and the paragraph records of the corpus.

No triple matching is included, because SkinnyRAG uses no triples. Every rule here is kept byte-identical
to the benchmark runs: the check against those runs compares each output byte.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

__all__: list[str] = []


@dataclass(frozen=True, slots=True)
class _Paragraph:
    """One prepared corpus passage, as the benchmark adapters pass it on.

    :param stem: File stem (without ``.md``). MuSiQue, HotpotQA, NQ and PopQA hash the title and the body;
        2Wiki uses the first 12 hex characters of the SHA-256 of the title.
    :param text: Full Markdown text of the passage file.
    :param sentences: ``(start, end)`` offsets of each sentence, or ``None`` for a blank sentence.
    :param version: First 16 hex characters of the SHA-256 of ``text``.
    """

    stem: str
    text: str
    sentences: list[tuple[int, int] | None]
    version: str

    def span(self, start: int, end: int) -> dict[str, object]:
        """Return the gold span record of ``text[start:end]`` in this passage file."""
        return {"source_id": f"{self.stem}.md", "source_version": self.version, "start": start, "end": end}

    def sentence_alternatives(self) -> list[object]:
        """Return one support alternative per non-blank sentence: any one of them credits the passage."""
        return [[self.span(*sentence_span)] for sentence_span in self.sentences if sentence_span is not None]


def json_line_with_sorted_keys(record: object) -> str:
    """Write one record as JSON with sorted keys, no spaces and UTF-8 characters kept, plus a newline."""
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"


def write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    """Write records as JSON lines with sorted keys, creating the parent folder."""
    # Create the folder first, so the write below is the only step that can fail on the file itself.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json_line_with_sorted_keys(record) for record in records), encoding="utf-8")


def read_json(path: Path) -> object:
    """Read one raw JSON file as UTF-8."""
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[object]:
    """Read one raw JSON Lines file as UTF-8, skipping blank lines."""
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _sentence_offsets(sentences: list[str], heading_length: int, separator: str = " ") -> list[tuple[int, int] | None]:
    """Locate each sentence of a joined paragraph, trimmed of whitespace.

    :param sentences: Context sentences whose join with ``separator`` is the paragraph body.
    :param heading_length: Length of the Markdown heading preceding the body.
    :param separator: Text between two sentences in the body: one space, or nothing for HotpotQA.
    :return: Source offsets per sentence, or ``None`` for a blank sentence.
    """
    # Walk the joined body sentence by sentence, keeping a slot (possibly blank) for every sentence.
    offsets: list[tuple[int, int] | None] = []
    position = heading_length
    for sentence in sentences:
        stripped = sentence.strip()
        if stripped:
            start = position + sentence.index(stripped)
            offsets.append((start, start + len(stripped)))
        else:
            offsets.append(None)
        position += len(sentence) + len(separator)
    return offsets


def _json_text_with_sorted_keys(value: object) -> str:
    """Write JSON with sorted keys and no spaces, without a trailing newline."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_hex(data: bytes) -> str:
    """Return the SHA-256 of some bytes, in hex."""
    return hashlib.sha256(data).hexdigest()


def _as_record_list(value: object, description: str) -> list[dict[str, object]]:
    """Check that a decoded JSON value is a list of objects, and return it as records.

    :param value: Decoded JSON value.
    :param description: What the value should have been, for error messages.
    :return: The records, in order.
    :raises ValueError: The value is not a list of objects.
    """
    # Check that the value is a list, then collect the items that are JSON objects.
    if not isinstance(value, list):
        raise ValueError(f"{description} must be a JSON list of objects: check the raw file against the benchmark")
    records: list[dict[str, object]] = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError(f"{description} must be a JSON list of objects: check the raw file against the benchmark")
        records.append(item)
    return records


def _str_field(record: dict[str, object], field_name: str) -> str:
    """Read one string field of a raw record.

    :param record: Raw record.
    :param field_name: Field to read.
    :return: The field value.
    :raises ValueError: The field is missing or is not a string.
    """
    value = record.get(field_name)
    if not isinstance(value, str):
        raise ValueError(f"raw record field {field_name!r} must be a string: check the raw file against the benchmark")
    return value


def _bool_field(record: dict[str, object], field_name: str) -> bool:
    """Read one boolean field of a raw record, refusing a missing or non-boolean value.

    :param record: Raw record.
    :param field_name: Field to read.
    :return: The field value.
    :raises ValueError: The field is missing or is not a boolean.
    """
    value = record.get(field_name)
    if not isinstance(value, bool):
        raise ValueError(
            f"raw record field {field_name!r} must be true or false: check the raw file against the benchmark"
        )
    return value


def _list_field(record: dict[str, object], field_name: str) -> list[object]:
    """Read one list field of a raw record.

    :param record: Raw record.
    :param field_name: Field to read.
    :return: The field value.
    :raises ValueError: The field is missing or is not a list.
    """
    value = record.get(field_name)
    if not isinstance(value, list):
        raise ValueError(f"raw record field {field_name!r} must be a list: check the raw file against the benchmark")
    return value


def _str_list(value: object, description: str) -> list[str]:
    """Check that a decoded JSON value is a list of strings, and return it.

    :param value: Decoded JSON value.
    :param description: What the value should have been, for error messages.
    :return: The strings, in order.
    :raises ValueError: The value is not a list of strings.
    """
    if not isinstance(value, list):
        raise ValueError(f"{description} must be a list of strings: check the raw file against the benchmark")
    strings: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"{description} must be a list of strings: check the raw file against the benchmark")
        strings.append(item)
    return strings


def _supporting_pair(item: object, error_message: str) -> tuple[str, int]:
    """Return ``(title, sentence index)`` from one ``[title, index]`` supporting fact.

    :param item: One entry of a ``supporting_facts`` list.
    :param error_message: Message of the ``ValueError`` raised when the entry has another shape.
    :raises ValueError: The entry is not a pair of a title string and an integer.
    """
    if not isinstance(item, list) or len(item) != 2:
        raise ValueError(error_message)
    title, sentence_index = item
    if not isinstance(title, str) or type(sentence_index) is not int:
        raise ValueError(error_message)
    return title, sentence_index


def _clean_gold_answers(answers: Sequence[str]) -> list[str]:
    """Drop empty answers and duplicates, keeping the first occurrence and the order.

    Every benchmark builds its gold answer list this way, so the lists are what HippoRAG 2's evaluation uses
    (``main.py`` ``get_gold_answers``, commit ``d5c8329``).
    """
    return list(dict.fromkeys(answer for answer in answers if answer))


def _json_string_list(record: dict[str, object], field_name: str, query_id: str) -> list[str]:
    """Parse one PopQA answer field that holds a JSON list of strings, for example ``'["a", "b"]'``.

    The HippoRAG 2 PopQA release stores ``possible_answers`` and ``o_aliases`` as JSON text, not as a list, so
    they are parsed here rather than kept as one string. An empty or missing value adds nothing; any other
    value must parse to a list of strings, or it is an error naming the question id.

    :param record: Raw question record.
    :param field_name: Field to parse (``possible_answers`` or ``o_aliases``).
    :param query_id: Question id, for the error message.
    :return: The strings, in order.
    :raises ValueError: The value is not a JSON list of strings.
    """
    value = record.get(field_name)
    if value is None or value == "":
        return []
    if not isinstance(value, str):
        raise ValueError(
            f"{query_id}: {field_name} must be a JSON string holding a list of strings, "
            f"got {type(value).__name__}: check the raw file against the benchmark"
        )
    try:
        parsed = json.loads(value)
    except ValueError:
        raise ValueError(f"{query_id}: {field_name} is not a JSON list of strings: check the raw file") from None
    if not isinstance(parsed, list):
        raise ValueError(f"{query_id}: {field_name} must be a JSON list of strings: check the raw file")
    strings: list[str] = []
    for item in parsed:
        if not isinstance(item, str):
            raise ValueError(f"{query_id}: {field_name} must be a JSON list of strings: check the raw file")
        strings.append(item)
    return strings
