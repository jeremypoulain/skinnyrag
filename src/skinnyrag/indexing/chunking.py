"""Cut documents into passages of at most ``max_tokens`` tokens (384 by default), with exact offsets.

The rules below are copied exactly from the benchmark implementation. Two things differ from its first runs: the
tokenizer, which was EmbeddingGemma2, and documents with only headings, which keep their text here. A check with the
first tokenizer compares every other ``passage_id``, ``start`` and ``end`` with the chunks of those runs:
- a Markdown document is cut into sections at ATX headings (``#`` to ``######``) outside code fences; a leading
  YAML front matter block is skipped; a fenced block that fits in ``max_tokens`` is never split;
- tokens are counted with the Nemotron 3.5 Embed ``tokenizer.json`` of the pinned revision, whose SHA-256 is checked;
- windows overlap by at most ``overlap_tokens`` tokens, and an overlap never starts inside a heading line;
- ``passage_id`` is the first 20 hex characters of
  ``sha256(f"{snapshot_id}|{source_id}|{start}|{end}|{chunk_profile_id}")``.

The tokenizer is the one of the embedding model. It only sets passage boundaries, and the embedding model reads the
passages unchanged. :mod:`skinnyrag.indexing.tokenizer` finds, downloads and checks it.
"""

import hashlib
import json
import logging
import re
from bisect import bisect_left
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from operator import itemgetter
from pathlib import Path

from tokenizers import Tokenizer

from skinnyrag import defaults
from skinnyrag.indexing.tokenizer import load_tokenizer
from skinnyrag.types import Document, Passage

__all__ = ["ChunkingSettings", "chunk_documents", "chunk_profile_id", "snapshot_id"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ChunkingSettings:
    """How documents are cut into passages. The defaults are the benchmark values.

    :param max_tokens: Most tokens in one passage.
    :param overlap_tokens: Most tokens that one passage repeats from the previous one; less than ``max_tokens``.
    :param tokenizer_path: Path to the Nemotron 3.5 Embed ``tokenizer.json``. ``None`` reads
        ``SKINNYRAG_TOKENIZER_PATH``, then the Hugging Face cache at the pinned revision,
        downloading the file into the cache when it is not there yet.
    """

    max_tokens: int = defaults.CHUNK_MAX_TOKENS
    overlap_tokens: int = defaults.CHUNK_OVERLAP_TOKENS
    tokenizer_path: Path | None = None

    def __post_init__(self) -> None:
        """Refuse sizes that cannot make passages: ``max_tokens > 0`` and ``0 <= overlap_tokens < max_tokens``."""
        # Check the types first, so a float or bool cannot slip into the window arithmetic.
        if type(self.max_tokens) is not int or type(self.overlap_tokens) is not int:
            raise ValueError(
                f"max_tokens and overlap_tokens must be integers, got {self.max_tokens!r} and "
                f"{self.overlap_tokens!r}: give whole token counts"
            )

        # Refuse sizes that cannot make a passage, or an overlap that repeats a whole passage.
        if self.max_tokens <= 0 or self.overlap_tokens < 0 or self.overlap_tokens >= self.max_tokens:
            raise ValueError(
                f"require max_tokens > 0 and 0 <= overlap_tokens < max_tokens, got max_tokens="
                f"{self.max_tokens} and overlap_tokens={self.overlap_tokens}: correct the chunking sizes"
            )


@dataclass(frozen=True, slots=True)
class _Section:
    """One Markdown section, as character offsets in the document text.

    :param start: First character of the section, heading line included.
    :param end: Character after the section.
    :param heading: Heading text without the ``#`` marks, or ``None`` for text before the first heading.
    :param body: First character after the heading line; equal to ``start`` without a heading.
    :param fences: ``(start, end)`` of each fenced code block inside the section.
    """

    start: int
    end: int
    heading: str | None
    body: int
    fences: tuple[tuple[int, int], ...]


def snapshot_id(documents: Sequence[Document]) -> str:
    """Return the 16-hex-character id of a corpus: the hash of its ``source_id``, version and SHA-256 list.

    :param documents: Every document of the corpus, in ``source_id`` order.
    :return: The first 16 hex characters of the SHA-256 of the sorted-key JSON of
        ``[[source_id, source_version, sha256], ...]``.
    """
    # Build one ``[source_id, source_version, sha256]`` row per document; a document without a stored hash
    # contributes the hash of its text, exactly as its bytes would.
    source_rows: list[list[str]] = []
    for document in documents:
        document_sha256 = document.sha256
        if document_sha256 is None:
            document_sha256 = _sha256_hex(document.text.encode("utf-8"))
        source_rows.append([document.source_id, document.source_version, document_sha256])

    # Hash the rows as sorted-key JSON; the check against the benchmark runs compares it with the frozen folders.
    return _sha256_hex(_json_with_sorted_keys(source_rows))[:16]


def chunk_profile_id(settings: ChunkingSettings) -> str:
    """Return the 12-hex-character id of the chunking settings.

    :param settings: Chunking settings; only the sizes enter the id, not the tokenizer path.
    :return: The first 12 hex characters of the SHA-256 of the sorted-key JSON of the profile,
        with parser, splitter and tokenizer versions and sizes.
    """
    # The profile fields and their values are the benchmark constants; changing one changes every passage_id.
    profile = {
        "parser_version": defaults.CHUNK_PARSER_VERSION,
        "splitter_version": defaults.CHUNK_SPLITTER_VERSION,
        "tokenizer_name": defaults.CHUNK_TOKENIZER_NAME,
        "tokenizer_version": defaults.CHUNK_TOKENIZER_REVISION,
        "max_tokens": settings.max_tokens,
        "overlap_tokens": settings.overlap_tokens,
    }
    return _sha256_hex(_json_with_sorted_keys(profile))[:12]


def chunk_documents(documents: Iterable[Document], settings: ChunkingSettings | None = None) -> Iterator[Passage]:
    """Cut every document into passages, in ``source_id`` order, then in text order.

    All documents are read first, because the snapshot id that enters every ``passage_id`` depends on all of
    them. Passages are then produced one document at a time.

    :param documents: The documents of one corpus. Each ``source_id`` must be unique.
    :param settings: Chunking settings; ``None`` uses the benchmark values.
    :return: The passages, with ``text == document.text[start:end]``.
    :raises ValueError: A ``source_id`` repeats, or a heading alone has more than ``max_tokens`` tokens.
    """
    # Read every document first: the snapshot id needs them all, and a repeated id is refused here.
    resolved_settings = settings if settings is not None else ChunkingSettings()
    document_list = list(documents)
    seen_ids: set[str] = set()
    for document in document_list:
        if document.source_id in seen_ids:
            raise ValueError(
                f"document source_id {document.source_id!r} repeats: give every document a unique source_id"
            )
        seen_ids.add(document.source_id)
    sorted_documents = sorted(document_list, key=lambda document: document.source_id)

    # Load the tokenizer once for the whole corpus, then cut one document at a time.
    corpus_snapshot_id = snapshot_id(sorted_documents)
    profile_id = chunk_profile_id(resolved_settings)
    tokenizer = load_tokenizer(resolved_settings.tokenizer_path)
    for document in sorted_documents:
        passages = _chunk_document(document, tokenizer, resolved_settings, corpus_snapshot_id, profile_id)

        # A document with text but no passage would be missing from the index without a word: say so.
        if not passages and document.text.strip():
            logger.warning(
                "document %r gives no passage and is not in the index: it has a heading with no text under it. "
                "Add text under the heading to index the document",
                document.source_id,
            )
        yield from passages


def _json_with_sorted_keys(value: object) -> bytes:
    """Write JSON with sorted keys, no spaces and UTF-8 characters kept: the form every id is hashed from."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_hex(value: bytes) -> str:
    """Return the SHA-256 of some bytes, in hex."""
    return hashlib.sha256(value).hexdigest()


def _sections(text: str, markdown: bool) -> list[_Section]:
    """Find the sections of a document; plain text is one section.

    The two patterns live here, as locals: ``^(#{1,6}) (.*)$`` for a heading and
    ``^ {0,3}(`{3,}|~{3,})`` for a code fence.

    :param text: Full document text.
    :param markdown: Whether headings and code fences cut the text into sections.
    :return: Sections in text order, with character offsets into ``text``.
    """
    # Compile the heading and code-fence patterns once for this document.
    heading_pattern = re.compile(r"^(#{1,6}) (.*)$")
    fence_pattern = re.compile(r"^ {0,3}(`{3,}|~{3,})")

    # Plain text is one section with no heading and no fence.
    if not markdown:
        return [_Section(start=0, end=len(text), heading=None, body=0, fences=())]

    # Index the line offsets, then skip a leading YAML front matter block when one is closed.
    lines = text.splitlines(keepends=True)
    offsets: list[int] = []
    character_offset = 0
    for line in lines:
        offsets.append(character_offset)
        character_offset += len(line)
    start_line = _front_matter_end_line(lines)
    start = offsets[start_line] if start_line < len(lines) else len(text)

    # Walk the lines: track one open fence, and cut a new section at each heading outside a fence.
    heading: str | None = None
    body = start
    sections: list[_Section] = []
    fences: list[tuple[int, int]] = []
    fence_start: int | None = None
    fence_character = ""
    fence_length = 0
    for line_index in range(start_line, len(lines)):
        line = lines[line_index].rstrip("\n")
        line_offset = offsets[line_index]
        fence_match = fence_pattern.match(line)
        if fence_start is not None:
            if _closes_fence(fence_match, line, fence_character, fence_length):
                fences.append((fence_start, line_offset + len(lines[line_index])))
                fence_start = None
            continue
        if fence_match:
            fence_start = line_offset
            fence_character = fence_match.group(1)[0]
            fence_length = len(fence_match.group(1))
            continue
        heading_match = heading_pattern.match(line)
        if heading_match:
            sections.append(_Section(start=start, end=line_offset, heading=heading, body=body, fences=tuple(fences)))
            fences = []
            start = line_offset
            body = line_offset + len(lines[line_index])
            heading = heading_match.group(2).strip()

    # Close a fence that runs to the end of the text, then append the final section.
    if fence_start is not None:
        fences.append((fence_start, len(text)))
    sections.append(_Section(start=start, end=len(text), heading=heading, body=body, fences=tuple(fences)))
    return sections


def _with_heading_text(text: str, sections: list[_Section]) -> list[_Section]:
    """Keep the text of a document that has only headings, such as a table row written as ``# Name Years Goals``.

    Without this, every section is blank and the document is missing from the index.

    :param text: Full document text.
    :param sections: Sections of the document, from :func:`_sections`.
    :return: One section when the document has two or more headings and no other text: the first heading is the
        title and the rest is its text. The same sections otherwise.
    """
    if any(text[section.body : section.end].strip() for section in sections):
        return sections
    headings = [section for section in sections if section.heading]
    if len(headings) < 2:
        return sections
    title = headings[0]
    return [_Section(start=title.start, end=len(text), heading=title.heading, body=title.body, fences=())]


def _front_matter_end_line(lines: list[str]) -> int:
    """Return the index of the first line after a closed YAML front matter block, or 0 when there is none."""
    if not lines or lines[0].rstrip("\n") != "---":
        return 0
    for line_index in range(1, len(lines)):
        if lines[line_index].rstrip("\n") == "---":
            return line_index + 1
    return 0


def _closes_fence(fence_match: re.Match[str] | None, line: str, fence_character: str, fence_length: int) -> bool:
    """Return whether ``line`` closes the open code fence.

    A closing fence uses the same character, is at least as long as the opening fence, and has nothing after it.
    """
    if fence_match is None:
        return False
    marker = fence_match.group(1)
    return marker[0] == fence_character and len(marker) >= fence_length and line[fence_match.end() :].strip() == ""


def _token_offsets(tokenizer: Tokenizer, text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Return ``(start, end)`` character offsets in ``text`` of the tokens of ``text[start:end]``.

    Tokens with an empty span are dropped.

    :param tokenizer: Tokenizer that counts the tokens.
    :param text: Full document text.
    :param start: First character of the slice to tokenize.
    :param end: Character after the slice to tokenize.
    :return: One ``(start, end)`` offset pair per token, in text order.
    """
    # Encode the slice alone, drop empty spans, and shift every span back into the full text.
    encoding = tokenizer.encode(text[start:end], add_special_tokens=False)
    token_offsets: list[tuple[int, int]] = []
    for first, last in encoding.offsets:
        if last > first:
            token_offsets.append((start + first, start + last))
    return token_offsets


def _chunk_document(
    document: Document, tokenizer: Tokenizer, settings: ChunkingSettings, corpus_snapshot_id: str, profile_id: str
) -> list[Passage]:
    """Cut one document into passages.

    :param document: Document to cut.
    :param tokenizer: Tokenizer that counts the tokens.
    :param settings: Chunking sizes.
    :param corpus_snapshot_id: Snapshot id of the whole corpus, hashed into each passage id.
    :param profile_id: Id of the chunking settings, hashed into each passage id.
    :return: Passages of this document, in text order.
    :raises ValueError: A heading alone has more than ``max_tokens`` tokens.
    """
    # Markdown follows the explicit flag first, then the .md suffix rule: a source id ending in .md is Markdown.
    markdown = document.markdown if document.markdown is not None else document.source_id.casefold().endswith(".md")

    # Cut section by section: skip blank sections and tokenize each remaining section once.
    passages: list[Passage] = []
    for section in _with_heading_text(document.text, _sections(document.text, markdown)):
        if not document.text[section.body : section.end].strip():
            continue
        tokens = _token_offsets(tokenizer, document.text, section.start, section.end)

        # Refuse a heading that alone has more than max_tokens tokens, so no passage could hold it.
        if section.heading is not None and sum(
            1 for token_start, _token_end in tokens if token_start < section.body
        ) > (settings.max_tokens):
            raise ValueError(
                f"heading of document {document.source_id!r} alone has more than {settings.max_tokens} tokens: "
                "shorten the heading or increase max_tokens"
            )

        # Group tokens into units: a fenced block that fits is one unit; a longer fence is split per token.
        units = _fence_units(tokens, section.fences, settings.max_tokens)

        # Pack units into windows of at most max_tokens, then step forward with at most overlap_tokens repeated.
        unit_index = 0
        while unit_index < len(units):
            stop_units = unit_index
            first_token = units[unit_index][0]
            while stop_units < len(units) and units[stop_units][1] - first_token <= settings.max_tokens:
                stop_units += 1
            last_token = units[stop_units - 1][1]
            begin_offset = tokens[first_token][0]
            end_offset = tokens[last_token - 1][1]
            passage_id = _sha256_hex(
                f"{corpus_snapshot_id}|{document.source_id}|{begin_offset}|{end_offset}|{profile_id}".encode()
            )[:20]
            passages.append(
                Passage(
                    passage_id=passage_id,
                    text=document.text[begin_offset:end_offset],
                    source_id=document.source_id,
                    source_version=document.source_version,
                    start=begin_offset,
                    end=end_offset,
                )
            )
            if stop_units == len(units):
                break

            # Advance with at most overlap_tokens repeated; the overlap must start at or after the section
            # body, never inside the heading line, so find the first unit that satisfies both.
            next_unit_index = stop_units
            for candidate in range(unit_index + 1, stop_units):
                candidate_token = units[candidate][0]
                if (
                    last_token - candidate_token <= settings.overlap_tokens
                    and tokens[candidate_token][0] >= section.body
                ):
                    next_unit_index = candidate
                    break
            unit_index = next_unit_index
    return passages


def _fence_units(
    tokens: list[tuple[int, int]], fences: tuple[tuple[int, int], ...], max_tokens: int
) -> list[tuple[int, int]]:
    """Group token indexes into units: a fenced block that fits in ``max_tokens`` stays one unit.

    :param tokens: Token character spans of one section, in order.
    :param fences: ``(start, end)`` of each fenced code block inside the section, in order, without overlap.
    :param max_tokens: Most tokens in one passage; a longer fence is split into one-token units.
    :return: ``(first, stop)`` token index pairs covering every token once, in order.
    """
    units: list[tuple[int, int]] = []
    next_token = 0
    for fence_begin, fence_end in fences:
        # Find the tokens of this fence by binary search: a scan of the section per token is very slow on long code.
        first = bisect_left(tokens, fence_begin, lo=next_token, key=itemgetter(0))
        stop = bisect_left(tokens, fence_end, lo=first, key=itemgetter(0))
        if first == stop:
            continue

        # The text before the fence gives one unit per token, and so does a fence that is too long.
        units.extend((index, index + 1) for index in range(next_token, first))
        if stop - first <= max_tokens:
            units.append((first, stop))
        else:
            units.extend((index, index + 1) for index in range(first, stop))
        next_token = stop

    # The text after the last fence gives one unit per token.
    units.extend((index, index + 1) for index in range(next_token, len(tokens)))
    return units
