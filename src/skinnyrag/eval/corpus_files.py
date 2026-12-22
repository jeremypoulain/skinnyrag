"""Read the documents of a prepared corpus folder as the indexer reads them, and check their version."""

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, TypeVar

__all__ = ["CorpusFiles", "first_documents"]


class _FromDocument(Protocol):
    """A ranked passage or span: it names its source document and that document's version."""

    @property
    def source_id(self) -> str: ...

    @property
    def source_version(self) -> str: ...


_RankedT = TypeVar("_RankedT", bound=_FromDocument)


def first_documents(ranked: Sequence[_RankedT], count: int) -> list[_RankedT]:
    """Return the start of a ranked pool that covers its first ``count`` distinct source documents.

    A whole-document prompt shows ``count`` documents, as HippoRAG 2 and HyperAddress show ``count`` corpus
    passages. Two chunks of one document fill one place only, so the walk goes on down the pool until ``count``
    documents are found, or the pool ends.

    :param ranked: Passages or spans of one pool, best first.
    :param count: Number of distinct documents to show; 0 gives an empty list.
    :return: The first entries of ``ranked``, up to the last chunk of the ``count``-th document met.
    """
    documents: set[tuple[str, str]] = set()
    shown: list[_RankedT] = []
    for item in ranked:
        key = (item.source_id, item.source_version)
        if key not in documents:
            if len(documents) == count:
                break
            documents.add(key)
        shown.append(item)
    return shown


class CorpusFiles:
    """The documents of a corpus folder written by ``skinnyrag prepare``, read once each.

    A document is decoded as the indexer decodes it: UTF-8, with line endings changed to LF. Its version is the
    first 16 hexadecimal characters of the SHA-256 of the raw bytes, as in the index and the run files.
    """

    def __init__(self, corpus_dir: Path) -> None:
        """Keep the folder; files are read on first use.

        :param corpus_dir: Corpus folder, for example ``data/musique/corpus``.
        """
        self._corpus_dir = corpus_dir
        self._texts: dict[tuple[str, str], str] = {}

    def text(self, source_id: str, source_version: str) -> str:
        """Return the text of one document, refusing a file that is not the version the run was made from.

        :param source_id: Document identifier: its path inside the corpus folder.
        :param source_version: Version recorded in the index or the run file.
        :return: The decoded document text.
        :raises ValueError: The file is missing, or its version differs.
        """
        # The cache is keyed by version too, so a second version of one file is still checked.
        key = (source_id, source_version)
        if key in self._texts:
            return self._texts[key]

        # Read and check the raw bytes, then decode them as the indexer does.
        path = self._corpus_dir / source_id
        if not path.is_file():
            raise ValueError(f"corpus file {path} is missing: give the corpus folder the index was built from")
        raw_bytes = path.read_bytes()
        if hashlib.sha256(raw_bytes).hexdigest()[:16] != source_version:
            raise ValueError(
                f"corpus file {path} is not the version the run was made from: prepare the corpus again, "
                "or give the corpus folder the index was built from"
            )
        text = re.sub(r"\r\n?", "\n", raw_bytes.decode("utf-8"))
        self._texts[key] = text
        return text
