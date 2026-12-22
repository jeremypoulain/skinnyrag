"""Load the documents of a corpus: a folder of ``.md`` and ``.txt`` files, or one JSONL file.

The folder rule is copied exactly from the benchmark implementation:
- files are read in ``source_id`` order, where ``source_id`` is the path relative to the folder, with ``/``;
- symbolic links are refused; files are decoded as UTF-8 and refused when they are not valid UTF-8;
- ``source_version`` is the first 16 hex characters of the SHA-256 of the file bytes;
- the text keeps the file bytes, with CRLF and CR line endings changed to LF; passage offsets point into it.

A JSONL row is ``{"id": ..., "text": ..., "title"?, "version"?}``. A row with a title is written as Markdown,
like the benchmark corpora: a ``# {title}`` line, an empty line, the text, then a final newline. An optional
``version`` string sets ``source_version``; without it, the first 16 hex characters of the text SHA-256 are used.
"""

import hashlib
import json
import logging
from collections.abc import Iterator
from pathlib import Path

from skinnyrag.types import Document

__all__ = ["load_documents"]

logger = logging.getLogger(__name__)


def load_documents(path: str | Path) -> Iterator[Document]:
    """Read the documents of a corpus, in ``source_id`` order for a folder and in file order for JSONL.

    :param path: A folder of ``.md`` and ``.txt`` files (other files are ignored), or a ``.jsonl`` file.
    :return: The documents, one at a time.
    :raises ValueError: The path does not exist, a file is a symbolic link or not UTF-8, or a JSONL row has no
        string ``id`` or ``text``, or an ``id`` repeats.
    """
    # A .jsonl suffix selects the JSONL reader and a folder selects the file reader; refuse every other path.
    source_path = Path(path)
    if source_path.suffix.casefold() == ".jsonl":
        yield from _load_jsonl(source_path)
        return
    if source_path.is_dir():
        yield from _load_folder(source_path)
        return
    if not source_path.exists():
        raise ValueError(
            f"documents path {source_path} does not exist: give a folder of .md and .txt files "
            "or a .jsonl file with one document per row"
        )
    raise ValueError(
        f"documents path {source_path} is a file but not a .jsonl file: give a folder of .md and .txt "
        "files or a .jsonl file with one document per row"
    )


def _load_folder(folder: Path) -> Iterator[Document]:
    """Read a folder of ``.md`` and ``.txt`` files with the folder rule (module docstring)."""
    # Collect the files first, in source_id order, refusing symbolic links anywhere in the folder.
    if folder.is_symlink():
        raise ValueError(f"corpus folder {folder} is a symbolic link: use a regular folder of files")
    file_paths: list[Path] = []
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"corpus contains a symbolic link: {path}; use regular files inside the corpus folder")
        if path.is_file() and path.suffix.casefold() in {".md", ".txt"}:
            file_paths.append(path)
    file_paths.sort(key=lambda path: path.relative_to(folder).as_posix())

    # Hash the raw bytes first; the text is those bytes decoded, with line endings changed to LF.
    for path in file_paths:
        raw_bytes = path.read_bytes()
        try:
            decoded = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(f"document {path} is not valid UTF-8: save the file as UTF-8 text") from error
        file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        yield Document(
            source_id=path.relative_to(folder).as_posix(),
            text=decoded.replace("\r\n", "\n").replace("\r", "\n"),
            source_version=file_sha256[:16],
            sha256=file_sha256,
        )


def _load_jsonl(path: Path) -> Iterator[Document]:
    """Read one document per JSONL row, refusing a repeated ``id`` or a symbolic link."""
    # Refuse a symbolic link, a missing file and a folder that happens to end in .jsonl.
    if path.is_symlink():
        raise ValueError(f"documents file {path} is a symbolic link: give a regular .jsonl file")
    if not path.exists():
        raise ValueError(
            f"documents file {path} does not exist: give a .jsonl file with one document per row "
            '({"id": ..., "text": ...})'
        )
    if not path.is_file():
        raise ValueError(f"documents path {path} is not a .jsonl file: give a regular file or a corpus folder")

    # Read rows one line at a time; invalid UTF-8 is reported with the file name.
    seen_ids: set[str] = set()
    try:
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                # Parse each non-blank line as one JSON object.
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"JSONL file {path} line {line_number} is not valid JSON: fix that line"
                    ) from error
                if not isinstance(row, dict):
                    raise ValueError(
                        f"JSONL file {path} line {line_number} is not a JSON object: give one object per line"
                    )

                # Validate and normalize the row fields before building the document.
                document_id, title, row_text, version = _jsonl_record_fields(row, path, line_number, seen_ids)
                seen_ids.add(document_id)
                text = f"# {title}\n\n{row_text}\n" if title is not None else row_text
                text_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
                yield Document(
                    source_id=document_id,
                    text=text,
                    source_version=version if version is not None else text_sha256[:16],
                    title=title,
                    markdown=title is not None,
                    sha256=text_sha256,
                )
    except UnicodeDecodeError as error:
        raise ValueError(f"JSONL file {path} is not valid UTF-8: save the file as UTF-8 text") from error


def _jsonl_record_fields(
    row: dict[str, object], path: Path, line_number: int, seen_ids: set[str]
) -> tuple[str, str | None, str, str | None]:
    """Validate one JSONL row and return its id, title, text and optional version.

    :param row: Decoded JSON object of one line.
    :param path: JSONL file, for error messages.
    :param line_number: 1-based line number, for error messages.
    :param seen_ids: Identifiers already read; the new identifier is not added here.
    :return: ``(document_id, title, text, version)`` with ``title`` and ``version`` ``None`` when absent.
    :raises ValueError: A field is missing or has the wrong type, or the identifier repeats.
    """
    # Every row needs a non-empty unique id.
    document_id = row.get("id")
    if not isinstance(document_id, str) or not document_id:
        raise ValueError(f'JSONL file {path} line {line_number} has no string id: every row needs a non-empty "id"')
    if document_id in seen_ids:
        raise ValueError(
            f"JSONL file {path} repeats id {document_id!r} on line {line_number}: give every row a unique id"
        )

    # The text is required; title and version are optional non-empty strings when present.
    row_text = row.get("text")
    if not isinstance(row_text, str):
        raise ValueError(f'JSONL file {path} line {line_number} has no string text: every row needs a "text" field')
    title_value = row.get("title")
    if title_value is not None and not isinstance(title_value, str):
        raise ValueError(
            f"JSONL file {path} line {line_number} has a title that is not a string: "
            "give the title as text or leave it out"
        )
    version_value = row.get("version")
    if version_value is not None and (not isinstance(version_value, str) or not version_value):
        raise ValueError(
            f"JSONL file {path} line {line_number} has an invalid version: "
            "give a non-empty version string or leave it out"
        )
    title = title_value if title_value else None
    return document_id, title, row_text, version_value if isinstance(version_value, str) else None
