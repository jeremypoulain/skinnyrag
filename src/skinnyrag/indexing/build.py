"""Build a SkinnyRAG index: chunk the documents, embed the passages, write them to Milvus Lite.

The build embeds and inserts ``batch_passages`` passages at a time, so vectors and index rows stay bounded by
the batch size. The documents are read once to build the corpus snapshot id. The embedding client sends each
step in its own batches and fills its cache, so an interrupted build can be run again without paying again for
the passages already embedded. The index is complete only when ``manifest.json`` exists: ``MilvusStore.finish``
writes it last.
"""

import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import skinnyrag
from skinnyrag import defaults
from skinnyrag.indexing.chunking import ChunkingSettings, chunk_documents, chunk_profile_id, snapshot_id
from skinnyrag.retrieval.store import IndexManifest, MilvusStore
from skinnyrag.types import Document, Embedder, Passage

__all__ = ["IndexSettings", "build_index"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class IndexSettings:
    """What a build writes to the manifest, and how it cuts and batches the passages.

    :param embedding_model: Model id written to the manifest, to record which model made the vectors. A search
        checks only the vector dimension for now, not the model.
    :param embedding_route: Route name written to the manifest.
    :param chunking: Chunking settings; the defaults are the benchmark values.
    :param batch_passages: Passages embedded and inserted per step; at least 1.
    """

    embedding_model: str
    embedding_route: str
    chunking: ChunkingSettings = field(default_factory=ChunkingSettings)
    batch_passages: int = defaults.INDEX_BATCH_PASSAGES

    def __post_init__(self) -> None:
        """Refuse an empty model id or route name, and ``batch_passages`` below 1."""
        # The manifest must name the model and route that made its vectors.
        if not isinstance(self.embedding_model, str) or not self.embedding_model:
            raise ValueError("embedding_model must not be empty: give the model id that embeds the passages")
        if not isinstance(self.embedding_route, str) or not self.embedding_route:
            raise ValueError("embedding_route must not be empty: give the embedding route name")
        if type(self.batch_passages) is not int or self.batch_passages < 1:
            raise ValueError(f"batch_passages must be at least 1, got {self.batch_passages}")


def build_index(
    documents: Iterable[Document],
    index_dir: str | Path,
    embedder: Embedder,
    settings: IndexSettings,
) -> IndexManifest:
    """Chunk, embed (passage role) and index documents into a new index folder.

    :param documents: The documents of one corpus.
    :param index_dir: New folder for the index; it must not hold an index already.
    :param embedder: Embeds the passages; its ``dimension`` sets the vector length.
    :param settings: Manifest fields, chunking and batch size.
    :return: The manifest of the finished index, with the passage count, snapshot id and chunk profile id.
    :raises ValueError: The documents give no passage.
    :raises StoreError: ``index_dir`` already holds an index.
    """
    # Read every document first: the snapshot id in the manifest must cover the whole corpus.
    target_dir = Path(index_dir)
    document_list = list(documents)
    sorted_documents = sorted(document_list, key=lambda document: document.source_id)
    manifest = IndexManifest(
        format_version=1,
        embedding_model=settings.embedding_model,
        embedding_route=settings.embedding_route,
        dimension=embedder.dimension,
        chunk_max_tokens=settings.chunking.max_tokens,
        chunk_overlap_tokens=settings.chunking.overlap_tokens,
        passage_count=0,
        skinnyrag_version=skinnyrag.__version__,
        snapshot_id=snapshot_id(sorted_documents),
        chunk_profile_id=chunk_profile_id(settings.chunking),
        metric=defaults.BUILD_INDEX_METRIC,
    )

    # Stream the passages: embed and insert one batch at a time. The store opens before the first batch is
    # embedded, so the finally block closes it even when that first batch fails.
    store: MilvusStore | None = None
    passage_count = 0
    try:
        for batch in _batches(chunk_documents(document_list, settings.chunking), settings.batch_passages):
            if store is None:
                store = MilvusStore.create(target_dir, manifest)
            vectors = embedder.embed_passages([passage.text for passage in batch])
            store.add(batch, vectors)
            passage_count += len(batch)
            logger.info("indexing: %s passages embedded and stored", passage_count)

        # Refuse a corpus with no passages, then finish the index (the store writes its manifest last).
        # No passage means no batch ran, so no store was created either.
        if store is None:
            raise ValueError(
                "the documents give no passage: give documents with text that the chunker can cut "
                "(a heading alone or white space gives no passage)"
            )
        finished_manifest = store.finish()
    finally:
        # The store is owned by this build, on success and on failure alike.
        if store is not None:
            store.close()
    logger.info("indexing: finished index of %s passages in %s", passage_count, target_dir)
    return finished_manifest


def _batches(passages: Iterable[Passage], batch_size: int) -> Iterator[list[Passage]]:
    """Group passages into lists of ``batch_size``, in order; the last list may be shorter."""
    batch: list[Passage] = []
    for passage in passages:
        batch.append(passage)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch
