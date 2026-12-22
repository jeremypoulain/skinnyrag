"""Corpus files: the start of a pool that a whole-document prompt shows."""

import pytest

from skinnyrag.eval.corpus_files import first_documents
from skinnyrag.eval.runs import RankedSpan


def _pool(*source_ids: str) -> list[RankedSpan]:
    """One span per source id, in rank order, all of version v1."""
    return [RankedSpan(f"p{index}", source_id, "v1", 0, 1) for index, source_id in enumerate(source_ids)]


@pytest.mark.parametrize(
    ("sources", "count", "expected"),
    [
        # Two chunks of document a fill one place: the walk goes on to c.
        (("a", "a", "b", "c", "d"), 3, ["a", "a", "b", "c"]),
        # A later chunk of a document already shown, past the last place, is left out.
        (("a", "b", "a", "c"), 2, ["a", "b", "a"]),
        # The pool ends before count documents are found.
        (("a", "a"), 3, ["a", "a"]),
        # Closed book shows nothing.
        (("a", "b"), 0, []),
    ],
)
def test_first_documents_counts_distinct_documents_not_chunks(sources, count, expected):
    # Bug caught: cutting the pool at count chunks, so a document split into chunks shows fewer documents.
    assert [span.source_id for span in first_documents(_pool(*sources), count)] == expected


def test_first_documents_tells_two_versions_of_one_file_apart():
    # Bug caught: a key on the file name only, so a second version of one file is never shown.
    pool = [RankedSpan("p0", "a", "v1", 0, 1), RankedSpan("p1", "a", "v2", 0, 1)]
    assert first_documents(pool, 2) == pool
