"""Index building: streamed batches, manifest fields, and the refused builds (empty corpus, existing index)."""

from typing import ClassVar

import pytest

from fakes import FakeEmbedder, chunking_settings
from skinnyrag.indexing.build import IndexSettings, build_index
from skinnyrag.indexing.chunking import chunk_documents
from skinnyrag.retrieval.store import MilvusStore
from skinnyrag.types import Document

DIMENSION = 8


def _documents() -> list[Document]:
    """Two documents giving five passages at the small test window."""
    first_words = " ".join(f"alpha{index}" for index in range(45))
    return [
        Document("one.md", f"# First\n\n{first_words}\n"),
        Document("two.md", "# Second\n\nA short second document body.\n"),
    ]


@pytest.mark.integration
def test_build_streams_batches_and_writes_the_manifest(tmp_path):
    # Bug caught: passages embedded one by one, dropped at a batch boundary, or a manifest
    # without the snapshot and profile ids that the passage ids were computed from.
    chunking = chunking_settings(max_tokens=20, overlap_tokens=4)
    documents = _documents()
    expected_passages = list(chunk_documents(documents, chunking))
    assert len(expected_passages) >= 4
    embedder = FakeEmbedder(dimension=DIMENSION)
    settings = IndexSettings(
        embedding_model="test-model",
        embedding_route="vllm",
        chunking=chunking,
        batch_passages=2,
    )
    index_dir = tmp_path / "index"

    manifest = build_index(documents, index_dir, embedder, settings)

    batch_sizes = [len(texts) for role, texts in embedder.calls if role == "passage"]
    assert batch_sizes == [2] * (len(expected_passages) // 2) + (
        [len(expected_passages) % 2] if len(expected_passages) % 2 else []
    )
    assert manifest.passage_count == len(expected_passages)
    assert manifest.embedding_model == "test-model"
    assert manifest.embedding_route == "vllm"
    assert manifest.dimension == DIMENSION
    assert manifest.snapshot_id
    assert manifest.chunk_profile_id

    with MilvusStore.open(index_dir) as store:
        assert store.manifest.snapshot_id == manifest.snapshot_id
        assert store.manifest.chunk_profile_id == manifest.chunk_profile_id
        assert store.manifest.metric == "IP"
        stored = store.passages([passage.passage_id for passage in expected_passages])
    assert [passage.text for passage in stored] == [passage.text for passage in expected_passages]


@pytest.mark.integration
@pytest.mark.parametrize(
    "documents",
    [
        [],
        [Document("doc.md", "# Just a heading\n\n   \n")],
    ],
)
def test_build_refuses_documents_without_passages(documents, tmp_path):
    # Bug caught: finishing an empty index that later opens as valid but holds nothing.
    embedder = FakeEmbedder(dimension=DIMENSION)
    settings = IndexSettings(
        embedding_model="test-model",
        embedding_route="vllm",
        chunking=chunking_settings(max_tokens=20, overlap_tokens=4),
    )
    index_dir = tmp_path / "empty-index"

    with pytest.raises(ValueError, match="no passage"):
        build_index(documents, index_dir, embedder, settings)
    assert not (index_dir / "manifest.json").exists()


@pytest.mark.parametrize(
    ("overrides", "pattern"),
    [
        ({"embedding_model": "", "embedding_route": "vllm"}, "embedding_model"),
        ({"embedding_model": "test-model", "embedding_route": ""}, "embedding_route"),
        ({"embedding_model": "test-model", "embedding_route": "vllm", "batch_passages": 0}, "batch_passages"),
    ],
)
def test_index_settings_refuse_empty_manifest_names_and_bad_batches(overrides, pattern):
    # Bug caught: a manifest that cannot say which model made its vectors, or a batch size of zero.
    with pytest.raises(ValueError, match=pattern):
        IndexSettings(**overrides)


class _FailingEmbedder(FakeEmbedder):
    """Fake embedder whose passage embedding always fails, as a hosted route that is down."""

    def embed_passages(self, texts):
        raise RuntimeError("embedding route is down")


class _RecordingStore(MilvusStore):
    """Milvus store that records every close call, for the build cleanup test."""

    closed: ClassVar[list["_RecordingStore"]] = []

    def close(self) -> None:
        _RecordingStore.closed.append(self)
        super().close()


@pytest.mark.integration
def test_build_closes_the_new_store_when_the_first_batch_fails(tmp_path, monkeypatch):
    # Bug caught: the store opened for the first batch left open, because the build only knew about it
    # once that batch had been embedded and inserted.
    monkeypatch.setattr("skinnyrag.indexing.build.MilvusStore", _RecordingStore)
    monkeypatch.setattr(_RecordingStore, "closed", [])
    settings = IndexSettings(
        embedding_model="test-model",
        embedding_route="vllm",
        chunking=chunking_settings(max_tokens=20, overlap_tokens=4),
        batch_passages=2,
    )

    with pytest.raises(RuntimeError, match="route is down"):
        build_index(_documents(), tmp_path / "index", _FailingEmbedder(dimension=DIMENSION), settings)
    assert len(_RecordingStore.closed) == 1
