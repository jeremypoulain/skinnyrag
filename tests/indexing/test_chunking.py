"""Chunking rules with hand-built documents: fences, front matter, overlaps and ids."""

import random

import pytest

from fakes import chunking_settings
from skinnyrag.indexing.chunking import (
    ChunkingSettings,
    _fence_units,
    chunk_documents,
    chunk_profile_id,
    snapshot_id,
)
from skinnyrag.types import Document

# One known record. Its ids were computed with hashlib alone, from the documented formulas, and frozen here.
FROZEN_TEXT = (
    "# Harvest festival\n\n"
    "The harvest festival takes place in the village square every autumn "
    "and draws visitors from nearby towns and villages.\n"
)
FROZEN_SHA256 = "0303873f2e97d25a3a0e600f392af810c8dcb6ecd27c76309b158e33bfce7cc5"
FROZEN_VERSION = "0303873f2e97d25a"
FROZEN_SNAPSHOT_ID = "a335a5d84698dadc"
FROZEN_PASSAGE_ID = "2129bfa7d2057f5d0a40"


@pytest.mark.parametrize(
    ("max_tokens", "overlap_tokens"),
    [
        (0, 64),
        (10, 10),
        (10, -1),
    ],
)
def test_settings_refuse_sizes_that_cannot_make_passages(max_tokens, overlap_tokens):
    # Bug caught: max_tokens 0 or overlap >= max_tokens looping forever in the window step.
    with pytest.raises(ValueError, match="max_tokens > 0"):
        ChunkingSettings(max_tokens=max_tokens, overlap_tokens=overlap_tokens)


def test_passage_id_snapshot_and_profile_match_the_benchmark_record():
    # Bug caught: any drift in the id formulas (field order, separators, truncation) moving every passage id.
    document = Document(
        source_id="doc.md",
        text=FROZEN_TEXT,
        source_version=FROZEN_VERSION,
        sha256=FROZEN_SHA256,
    )
    passages = list(chunk_documents([document], chunking_settings()))

    assert snapshot_id([document]) == FROZEN_SNAPSHOT_ID
    assert chunk_profile_id(ChunkingSettings()) == "bfefcecd56de"
    assert len(passages) == 1
    passage = passages[0]
    assert passage.passage_id == FROZEN_PASSAGE_ID
    assert (passage.start, passage.end) == (0, 139)
    assert passage.text == document.text[passage.start : passage.end]


def test_heading_alone_longer_than_max_tokens_is_refused():
    # Bug caught: a heading longer than one passage silently producing an over-long embedding text.
    document = Document(source_id="doc.md", text="# " + "word " * 60 + "\n\nBody follows here.\n")

    with pytest.raises(ValueError, match="heading"):
        list(chunk_documents([document], chunking_settings(max_tokens=10, overlap_tokens=2)))


def test_fence_that_fits_is_never_split_but_a_longer_one_is():
    # Bug caught: cutting a small code block in two (context lost), or keeping an over-long block whole.
    small_fence = "# Title\n\nBefore.\n\n```python\nvalue = compute(alpha, beta)\n```\n\nAfter.\n"
    small_passages = list(
        chunk_documents([Document("a.md", small_fence)], chunking_settings(max_tokens=40, overlap_tokens=5))
    )
    assert len(small_passages) == 1
    assert "```python\nvalue = compute(alpha, beta)\n```" in small_passages[0].text

    long_code = "\n".join(f"line_{index} = value_{index} + other_{index}" for index in range(30))
    big_fence = f"# Title\n\nText.\n\n```\n{long_code}\n```\n"
    big_passages = list(
        chunk_documents([Document("b.md", big_fence)], chunking_settings(max_tokens=20, overlap_tokens=4))
    )
    assert len(big_passages) > 2
    assert all(long_code not in passage.text for passage in big_passages)


@pytest.mark.parametrize("seed", range(50))
def test_fence_units_match_a_simple_count_of_the_tokens_of_each_fence(seed):
    # Bug caught: a wrong bound in the binary search, which moves a token across a fence edge and changes passage ids.
    generator = random.Random(seed)
    starts = sorted(generator.choices(range(60), k=generator.randint(0, 40)))
    tokens = [(start, start + 1) for start in starts]
    edges = sorted(generator.sample(range(62), 2 * generator.randint(0, 4)))
    fences = tuple(zip(edges[::2], edges[1::2], strict=True))
    max_tokens = generator.randint(1, 12)

    # Reference: every token alone, except the tokens of a fence that fits, which stay together.
    expected: list[tuple[int, int]] = []
    grouped: set[int] = set()
    for begin, end in fences:
        inside = [index for index, start in enumerate(starts) if begin <= start < end]
        if inside and len(inside) <= max_tokens:
            expected.append((inside[0], inside[-1] + 1))
            grouped.update(inside)
    expected += [(index, index + 1) for index in range(len(tokens)) if index not in grouped]

    assert _fence_units(tokens, fences, max_tokens) == sorted(expected)


def test_yaml_front_matter_is_skipped():
    # Bug caught: front matter indexed as body text, shifting every offset of the document.
    text = "---\ntitle: Hidden\n---\n# Real heading\n\nVisible body text.\n"
    passages = list(chunk_documents([Document("doc.md", text)], chunking_settings()))

    assert passages
    assert all("Hidden" not in passage.text for passage in passages)
    assert passages[0].start >= text.index("# Real heading")


def test_overlap_never_starts_inside_the_heading_line():
    # Bug caught: the second window restarting inside the heading, repeating heading tokens as body.
    body_words = " ".join(f"word{index}" for index in range(120))
    text = f"# Heading words here\n\n{body_words}\n"
    passages = list(chunk_documents([Document("doc.md", text)], chunking_settings(max_tokens=20, overlap_tokens=5)))

    assert len(passages) > 2
    heading_end = text.index("\n") + 1
    assert passages[0].start == 0
    assert all(passage.start >= heading_end for passage in passages[1:])


def test_heading_inside_a_fence_does_not_start_a_section():
    # Bug caught: a "# ..." line inside code treated as a heading, splitting one section in two.
    text = "# Real\n\n```\n# not a heading\nstill code\n```\n\nTrailing text.\n"
    passages = list(chunk_documents([Document("doc.md", text)], chunking_settings(max_tokens=60, overlap_tokens=5)))

    assert len(passages) == 1
    assert "# not a heading" in passages[0].text


def test_plain_text_is_one_section_even_with_hash_lines():
    # Bug caught: .txt files cut at "#" lines (or refusing them as over-long headings).
    text = "# " + "word " * 40 + "\n\n" + " ".join(f"term{index}" for index in range(40)) + "\n"
    passages = list(chunk_documents([Document("doc.txt", text)], chunking_settings(max_tokens=15, overlap_tokens=3)))

    assert len(passages) > 1


@pytest.mark.parametrize(
    ("text", "warned"),
    [
        # One heading and nothing else: there is no text to index.
        ("# Director\n", True),
        # A blank document has nothing to lose.
        ("   \n", False),
        # A normal document gives passages.
        ("# T\n\nBody.\n", False),
    ],
)
def test_a_document_with_text_but_no_passage_is_logged(caplog, text, warned):
    # Bug caught: a document dropped from the index without a word.
    with caplog.at_level("WARNING", logger="skinnyrag.indexing.chunking"):
        list(chunk_documents([Document("doc.md", text)], chunking_settings()))

    assert ("doc.md" in caplog.text and "not in the index" in caplog.text) is warned


def test_a_document_with_only_headings_keeps_its_text():
    # Bug caught: a table flattened to "# Name Term ..." read as a heading with no text, so the document is missing
    # from the index (two MuSiQue test documents were lost this way). Front matter must stay out of the passage.
    text = "---\ntag: hidden\n---\n# Director\n\n# Name Term President MG Ralph Canine 1952\n"
    passages = list(chunk_documents([Document("doc.md", text)], chunking_settings()))

    assert [passage.text for passage in passages] == [text[text.index("# Director") :]]
    assert text[passages[0].start : passages[0].end] == passages[0].text


def test_a_long_document_with_only_headings_is_cut_into_passages_with_the_title_once():
    # Bug caught: the kept text refused as an over-long heading, or a window restarting inside the title.
    text = "# Title here\n\n# " + " ".join(f"cell{index}" for index in range(60)) + "\n"
    passages = list(chunk_documents([Document("doc.md", text)], chunking_settings(max_tokens=20, overlap_tokens=5)))

    assert len(passages) > 2
    assert "cell59" in passages[-1].text
    assert all("Title" not in passage.text for passage in passages[1:])


def test_whitespace_only_document_gives_no_passage_and_duplicate_ids_are_refused():
    # Bug caught: an empty passage embedded (the embedder would refuse it), or two docs sharing one id.
    assert list(chunk_documents([Document("doc.md", "# Only a heading\n\n   \n")], chunking_settings())) == []
    duplicate = Document("doc.md", "# T\n\nBody.\n")
    with pytest.raises(ValueError, match="repeats"):
        list(chunk_documents([duplicate, duplicate], chunking_settings()))
