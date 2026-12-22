"""MilvusStore: create/add/search/passages round trip, tie-breaking, manifest checks, benchmark layout."""

import json
import sqlite3
import subprocess
import sys

import numpy as np
import pytest
from pymilvus import DataType, MilvusClient

from skinnyrag import defaults
from skinnyrag.errors import StoreError
from skinnyrag.retrieval.store import IndexManifest, MilvusStore, _open_milvus_client
from skinnyrag.types import Passage

pytestmark = pytest.mark.integration

DIMENSION = 4

OPEN_INDEX_SCRIPT = """
import sys
from pathlib import Path
from skinnyrag.errors import StoreError
from skinnyrag.retrieval.store import MilvusStore
try:
    MilvusStore.open(Path(sys.argv[1]))
except StoreError as error:
    print(error)
"""
"""Opens an index in another process and prints the StoreError it gets."""


def _manifest(passage_count: int, metric: str = defaults.INDEX_METRIC) -> IndexManifest:
    """Build one manifest for a toy index."""
    return IndexManifest(
        metric=metric,
        format_version=1,
        embedding_model="test-model",
        embedding_route="nim",
        dimension=DIMENSION,
        chunk_max_tokens=384,
        chunk_overlap_tokens=64,
        passage_count=passage_count,
        skinnyrag_version="0.0.1",
    )


def _passage(passage_id: str, text: str) -> Passage:
    """Build one passage with a fixed provenance span."""
    return Passage(
        passage_id=passage_id,
        text=text,
        source_id="doc.md",
        source_version="v1",
        start=2,
        end=2 + len(text),
    )


def _unit(index: int) -> np.ndarray:
    """Return one basis vector of the toy dimension."""
    vector = np.zeros(DIMENSION, dtype=np.float32)
    vector[index] = 1.0
    return vector


def test_create_add_search_passages_and_reopen(tmp_path, caplog):
    # Bug caught: vectors or texts stored under the wrong identifier after a reopen; or a finish that waits for
    # the index through a call Milvus Lite does not implement, which logs an alarming ERROR at every build.
    index_dir = tmp_path / "index"
    passages = [_passage("p-one", "first text"), _passage("p-two", "second text"), _passage("p-three", "third")]
    vectors = np.vstack([_unit(0), _unit(1), _unit(0)])
    with MilvusStore.create(index_dir, _manifest(3)) as store:
        store.add(passages, vectors)
        with caplog.at_level("ERROR"):
            store.finish()
        assert [record.getMessage() for record in caplog.records if record.levelname == "ERROR"] == []
        hits = store.search(np.vstack([_unit(0), _unit(1)]), limit=2)

        # Both p-one and p-three sit on e0: passage_id breaks the similarity tie.
        assert [(hit.passage_id, hit.similarity) for hit in hits[0]] == [("p-one", 1.0), ("p-three", 1.0)]
        assert [hit.passage_id for hit in hits[1]] == ["p-two", "p-one"]
        read_back = store.passages(["p-two", "p-one", "p-two"])
        assert [passage.text for passage in read_back] == ["second text", "first text", "second text"]
        assert read_back[0].source_id == "doc.md"
        assert read_back[0].start == 2

    with MilvusStore.open(index_dir) as reopened:
        assert reopened.manifest.passage_count == 3
        hits = reopened.search(_unit(1).reshape(1, DIMENSION), limit=1)
        assert hits[0][0].passage_id == "p-two"
        assert reopened.passages(["p-three"])[0].text == "third"


def test_inner_product_index_stores_unit_vectors_so_scores_equal_cosine(tmp_path):
    # Bug caught: vectors stored at their own length in an inner-product index, so a longer vector outranks a
    # closer one; or the build metric not used for the index or for the search.
    index_dir = tmp_path / "index"
    passages = [_passage("p-long", "long"), _passage("p-close", "close")]
    long_vector = 3.0 * (_unit(0) + _unit(1))  # 45 degrees from e0, length 4.24
    close_vector = 0.5 * (_unit(0) + 0.1 * _unit(1))  # almost along e0, length 0.5
    with MilvusStore.create(index_dir, _manifest(2, metric="IP")) as store:
        store.add(passages, np.vstack([long_vector, close_vector]))
        store.finish()
    with MilvusStore.open(index_dir) as reopened:
        assert reopened.manifest.metric == "IP"
        hits = reopened.search(_unit(0).reshape(1, DIMENSION), limit=2)[0]
    assert [hit.passage_id for hit in hits] == ["p-close", "p-long"]
    assert hits[0].similarity == pytest.approx(1 / np.sqrt(1.01), abs=1e-6)
    assert hits[1].similarity == pytest.approx(1 / np.sqrt(2), abs=1e-6)


@pytest.mark.parametrize(
    ("field_name", "stored_value", "error"),
    [
        ("metric", None, "has metric None"),
        ("metric", "L2", "has metric 'L2'"),
        ("snapshot_id", None, "no string field 'snapshot_id'"),
    ],
)
def test_manifest_without_a_field_or_with_an_unknown_metric_is_refused(tmp_path, field_name, stored_value, error):
    # Bug caught: a missing metric guessed (a wrong guess makes Milvus refuse every search), a metric this code
    # never writes accepted, or a missing snapshot id read as empty, so passage ids can't be checked later.
    index_dir = tmp_path / "index"
    with MilvusStore.create(index_dir, _manifest(1)) as store:
        store.add([_passage("p-one", "first")], _unit(0).reshape(1, DIMENSION))
        store.finish()
    manifest_path = index_dir / "manifest.json"
    data = json.loads(manifest_path.read_text())
    del data[field_name]
    if stored_value is not None:
        data[field_name] = stored_value
    manifest_path.write_text(json.dumps(data))

    with pytest.raises(StoreError, match=error):
        MilvusStore.open(index_dir)


def test_milvus_client_opens_without_keepalive_pings(tmp_path):
    # Bug caught: pymilvus pinging Milvus Lite every 10 s; its gRPC server then closes the connection with
    # "too many pings", and a long run fails when it opens the next index.
    opened: dict[str, object] = {}

    def record(path: str, **options: object) -> str:
        opened.update(path=path, **options)
        return "client"

    assert _open_milvus_client(record, OSError, tmp_path / "milvus.db") == "client"
    grpc_options = opened["grpc_options"]
    assert isinstance(grpc_options, dict)
    assert grpc_options["grpc.keepalive_permit_without_calls"] is False
    assert grpc_options["grpc.keepalive_time_ms"] >= 3_600_000


def test_open_names_the_other_process_when_the_index_is_locked(tmp_path):
    # Bug caught: a second process that opens an index in use gets only pymilvus's "Open local milvus failed",
    # which says neither the cause nor the fix.
    index_dir = tmp_path / "index"
    with MilvusStore.create(index_dir, _manifest(1)) as store:
        store.add([_passage("p-one", "one")], _unit(0).reshape(1, DIMENSION))
        store.finish()

    # This process still holds the Milvus Lite lock of the index, so a second process can't open it.
    opened = subprocess.run(
        [sys.executable, "-c", OPEN_INDEX_SCRIPT, str(index_dir)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "another process has this index open" in opened.stdout


def test_create_refuses_a_finished_index_and_open_refuses_a_missing_one(tmp_path):
    # Bug caught: overwriting a built index, or "opening" a directory that was never built.
    with pytest.raises(StoreError, match="does not exist"):
        MilvusStore.open(tmp_path / "nowhere")
    with MilvusStore.create(tmp_path / "index", _manifest(1)) as store:
        store.add([_passage("p-one", "only text")], _unit(0).reshape(1, DIMENSION))
        store.finish()
    with pytest.raises(StoreError, match="already holds"):
        MilvusStore.create(tmp_path / "index", _manifest(1))


def test_create_starts_again_after_an_interrupted_build(tmp_path):
    # Bug caught: a rerun of an interrupted build refused because the vector files exist without a manifest,
    # or passages of the first attempt left in the new index.
    index_dir = tmp_path / "index"
    (index_dir).mkdir()
    (index_dir / "notes.txt").write_text("kept")
    with MilvusStore.create(index_dir, _manifest(2)) as store:
        store.add([_passage("p-old", "first attempt")], _unit(0).reshape(1, DIMENSION))

    with MilvusStore.create(index_dir, _manifest(1)) as store:
        store.add([_passage("p-new", "second attempt")], _unit(1).reshape(1, DIMENSION))
        store.finish()
    with MilvusStore.open(index_dir) as reopened:
        assert reopened.manifest.passage_count == 1
        assert [hit.passage_id for hit in reopened.search(_unit(0).reshape(1, DIMENSION), limit=5)[0]] == ["p-new"]
    assert (index_dir / "notes.txt").read_text() == "kept"
    assert not (index_dir / ".skinnyrag-build").exists()


@pytest.mark.parametrize("foreign_name", ["milvus.db", "passages.sqlite"])
def test_create_refuses_index_files_that_no_build_marked(tmp_path, foreign_name):
    # Bug caught: a build pointed at a folder of another program, or at a finished index whose manifest was lost,
    # deletes that data because the file names match.
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    (index_dir / foreign_name).write_text("someone else's data")

    with pytest.raises(StoreError, match="no SkinnyRAG build marker"):
        MilvusStore.create(index_dir, _manifest(1))
    assert (index_dir / foreign_name).read_text() == "someone else's data"


def test_open_refuses_a_manifest_that_disagrees_with_the_passage_table(tmp_path):
    # Bug caught: searching an index whose manifest was edited or built from another corpus.
    index_dir = tmp_path / "index"
    with MilvusStore.create(index_dir, _manifest(1)) as store:
        store.add([_passage("p-one", "only text")], _unit(0).reshape(1, DIMENSION))
        store.finish()
    manifest_path = index_dir / "manifest.json"
    data = json.loads(manifest_path.read_text())
    data["passage_count"] = 99
    manifest_path.write_text(json.dumps(data))
    with pytest.raises(StoreError, match="passage table holds"):
        MilvusStore.open(index_dir)


def test_open_refuses_a_passage_file_that_is_not_sqlite(tmp_path):
    # Bug caught: a damaged passages.sqlite escaping as a raw sqlite3 error, with no advice to rebuild.
    index_dir = tmp_path / "index"
    with MilvusStore.create(index_dir, _manifest(1)) as store:
        store.add([_passage("p-one", "only text")], _unit(0).reshape(1, DIMENSION))
        store.finish()
    (index_dir / "passages.sqlite").write_bytes(b"not a database file" * 100)
    with pytest.raises(StoreError, match="not a readable SQLite file"):
        MilvusStore.open(index_dir)


def test_passages_refuses_an_unknown_identifier(tmp_path):
    # Bug caught: returning a shorter list than asked, misaligning passages with pool positions.
    with MilvusStore.create(tmp_path / "index", _manifest(1)) as store:
        store.add([_passage("known", "known text")], _unit(0).reshape(1, DIMENSION))
        with pytest.raises(StoreError, match="not in the index"):
            store.passages(["known", "unknown"])


def test_add_refuses_misaligned_vectors_and_search_refuses_a_wrong_dimension(tmp_path):
    # Bug caught: storing row i's vector under passage j, or searching with another model's vectors.
    with MilvusStore.create(tmp_path / "index", _manifest(2)) as store:
        with pytest.raises(ValueError, match="one vector per passage"):
            store.add([_passage("a", "text a"), _passage("b", "text b")], _unit(0).reshape(1, DIMENSION))
        with pytest.raises(ValueError, match="expected"):
            store.search(np.zeros((1, 3), dtype=np.float32), limit=1)


def test_benchmark_layout_index_is_read_directly(tmp_path):
    # Bug caught: requiring passages.sqlite/manifest format_version for a frozen benchmark index,
    # or reading its passage span wrongly (the check against the benchmark runs depends on both).
    index_dir = tmp_path / "benchmark-index"
    index_dir.mkdir()

    # Create the benchmark-layout collection (passage_id, text, vector) with a FLAT cosine index.
    client = MilvusClient(str(index_dir / "milvus.db"))
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("passage_id", DataType.VARCHAR, is_primary=True, max_length=20)
    schema.add_field("text", DataType.VARCHAR, max_length=65535)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=DIMENSION)
    params = client.prepare_index_params()
    params.add_index(field_name="vector", index_type="FLAT", metric_type="COSINE")
    client.create_collection(collection_name="idx_deadbeef", schema=schema, index_params=params)

    # Insert two passages with basis vectors, then flush and close the client.
    client.insert(
        collection_name="idx_deadbeef",
        data=[
            {"passage_id": "aaaaaaaaaaaaaaaaaaaa", "text": "alpha body", "vector": _unit(0).tolist()},
            {"passage_id": "bbbbbbbbbbbbbbbbbbbb", "text": "beta body", "vector": _unit(1).tolist()},
        ],
    )
    client.flush("idx_deadbeef")
    client.close()

    # Write the benchmark manifest: identity holds dimension, embedding and one span record per passage.
    # Span record shape: [passage_id, source_id, source_version, start, end, text_digest].
    (index_dir / "manifest.json").write_text(
        json.dumps(
            {
                "index_id": "deadbeef",
                "passage_count": 2,
                "identity": {
                    "dimension": DIMENSION,
                    "embedding": {"model_id": "nvidia/nemotron-3.5-embed-8b", "provider": "openrouter_nemotron"},
                    "passages": [
                        ["aaaaaaaaaaaaaaaaaaaa", "a.md", "va", 0, 10, "digest-a"],
                        ["bbbbbbbbbbbbbbbbbbbb", "b.md", "vb", 5, 14, "digest-b"],
                    ],
                },
            }
        )
    )

    # Open it through MilvusStore and check search, passage text and span end to end.
    with MilvusStore.open(index_dir) as store:
        assert store.manifest.dimension == DIMENSION
        assert store.manifest.passage_count == 2
        hits = store.search(_unit(1).reshape(1, DIMENSION), limit=2)
        assert hits[0][0].passage_id == "bbbbbbbbbbbbbbbbbbbb"
        passage = store.passages(["bbbbbbbbbbbbbbbbbbbb"])[0]
        assert passage.text == "beta body"
        assert (passage.source_id, passage.source_version, passage.start, passage.end) == ("b.md", "vb", 5, 14)
        with pytest.raises(StoreError, match="not being built"):
            store.add([_passage("cccc", "gamma")], _unit(2).reshape(1, DIMENSION))


def test_passage_texts_are_read_on_demand_not_at_open(tmp_path):
    # Bug caught: loading every passage text at open (memory then grows with the corpus).
    # A row changed *after* open, while the store is open, is seen by the next read only when
    # texts are fetched on demand instead of cached at open.
    index_dir = tmp_path / "index"
    with MilvusStore.create(index_dir, _manifest(1)) as store:
        store.add([_passage("p-one", "only text")], _unit(0).reshape(1, DIMENSION))
        store.finish()
    with MilvusStore.open(index_dir) as store:
        connection = sqlite3.connect(index_dir / "passages.sqlite")
        connection.execute("UPDATE passages SET text = 'changed while open'")
        connection.commit()
        connection.close()
        assert store.passages(["p-one"])[0].text == "changed while open"


def test_build_refuses_duplicate_identifiers_and_an_unfinished_build_cannot_be_opened(tmp_path):
    # Bug caught: a duplicate passage_id stored twice in Milvus but once in SQLite (counts disagree),
    # or an interrupted build opened as if complete (no manifest until finish()).
    index_dir = tmp_path / "index"
    with MilvusStore.create(index_dir, _manifest(2)) as store:
        store.add([_passage("p-one", "first")], _unit(0).reshape(1, DIMENSION))
        with pytest.raises(StoreError, match="unique passage_id"):
            store.add([_passage("p-one", "again")], _unit(1).reshape(1, DIMENSION))
    with pytest.raises(StoreError, match="no manifest"):
        MilvusStore.open(index_dir)
