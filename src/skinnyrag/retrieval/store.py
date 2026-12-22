"""Milvus Lite vector index plus a SQLite table of passages.

On disk, an index directory holds:
- ``milvus.db``: Milvus Lite, FLAT index, the metric of the manifest (IP when built here, COSINE for the benchmark
  indexes); only ``passage_id`` and ``vector``;
- ``passages.sqlite``: table ``passages`` keyed by ``passage_id``, with text and source span;
- ``manifest.json``: how the index was built, checked when it is opened.

Opening an index reads no passage text. A question reads only the passages it needs, in one query per step.
"""

import json
import logging
import shutil
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np

from skinnyrag import defaults
from skinnyrag.errors import StoreError
from skinnyrag.retrieval.benchmark_layout import BenchmarkLayout
from skinnyrag.types import FloatMatrix, Passage, SearchHit

__all__ = ["IndexManifest", "MilvusStore"]

logger = logging.getLogger(__name__)

_COLLECTION_NAME = "passages_idx"
_MILVUS_DB_NAME = "milvus.db"
_PASSAGES_DB_NAME = "passages.sqlite"
_MANIFEST_NAME = "manifest.json"
_BUILD_MARKER_NAME = ".skinnyrag-build"  # present from create() until finish() writes the manifest


@dataclass(frozen=True, slots=True)
class IndexManifest:
    """How an index was built. Written by :meth:`MilvusStore.create`, checked by :meth:`MilvusStore.open`.

    :param format_version: Layout version of the index directory.
    :param embedding_model: Model id of the passage vectors.
    :param embedding_route: Route that embedded the passages.
    :param dimension: Vector length.
    :param chunk_max_tokens: Chunk size used at indexing.
    :param chunk_overlap_tokens: Chunk overlap used at indexing.
    :param passage_count: Number of passages stored.
    :param skinnyrag_version: Package version that built the index.
    :param snapshot_id: Snapshot id of the chunked corpus (hash of its source ids and versions); empty when
        unknown, for example for an index read in the benchmark layout.
    :param chunk_profile_id: Id of the chunking settings that made the passage ids; empty when unknown.
    :param metric: Similarity of the vector index: ``"IP"`` (inner product) for indexes built by SkinnyRAG,
        which store unit vectors; ``"COSINE"`` for the benchmark indexes.
    """

    format_version: int
    embedding_model: str
    embedding_route: str
    dimension: int
    chunk_max_tokens: int
    chunk_overlap_tokens: int
    passage_count: int
    skinnyrag_version: str
    snapshot_id: str = ""
    chunk_profile_id: str = ""
    metric: str = defaults.INDEX_METRIC

    def __post_init__(self) -> None:
        """Refuse a manifest that cannot describe a searchable index."""
        if type(self.format_version) is not int or self.format_version < 1:
            raise ValueError(f"format_version must be a positive integer, got {self.format_version!r}")
        if not isinstance(self.embedding_model, str) or not self.embedding_model:
            raise ValueError("embedding_model must be a non-empty string")
        if not isinstance(self.embedding_route, str) or not self.embedding_route:
            raise ValueError("embedding_route must be a non-empty string")
        if not isinstance(self.skinnyrag_version, str) or not self.skinnyrag_version:
            raise ValueError("skinnyrag_version must be a non-empty string")
        if type(self.dimension) is not int or self.dimension < 1:
            raise ValueError(f"dimension must be a positive integer, got {self.dimension!r}")
        if (
            type(self.chunk_max_tokens) is not int
            or self.chunk_max_tokens < 1
            or type(self.chunk_overlap_tokens) is not int
            or self.chunk_overlap_tokens < 0
            or self.chunk_overlap_tokens >= self.chunk_max_tokens
        ):
            raise ValueError(
                "chunk sizes must satisfy chunk_max_tokens > 0 and 0 <= chunk_overlap_tokens < chunk_max_tokens"
            )
        if type(self.passage_count) is not int or self.passage_count < 0:
            raise ValueError(f"passage_count must be a non-negative integer, got {self.passage_count!r}")
        if self.metric not in (defaults.INDEX_METRIC, defaults.BUILD_INDEX_METRIC):
            raise ValueError(
                f"metric must be {defaults.BUILD_INDEX_METRIC!r} or {defaults.INDEX_METRIC!r}, got {self.metric!r}"
            )


def _load_milvus() -> tuple[Any, Any, type[Exception]]:
    """Load pymilvus lazily, naming the package to install when it is missing.

    :return: The ``MilvusClient`` class, the ``DataType`` enum, and the error pymilvus raises when Milvus Lite
        can't open its database file.
    :raises ImportError: pymilvus is not installed; the message names the core dependency.
    """
    try:
        from pymilvus import DataType, MilvusClient  # type: ignore[import-untyped]  # noqa: PLC0415 - lazy loader: importing skinnyrag must not need pymilvus; pymilvus ships no stubs
        from pymilvus.exceptions import ConnectionConfigException  # type: ignore[import-untyped]  # noqa: PLC0415 - same lazy loader
    except ImportError as error:
        raise ImportError(
            'MilvusStore needs pymilvus (Milvus Lite): install it with `pip install "skinnyrag"` '
            "or run `uv sync` in the repository"
        ) from error
    return MilvusClient, DataType, ConnectionConfigException


def _open_milvus_client(milvus_client_type: Any, open_error_type: type[Exception], database_path: Path) -> Any:
    """Open Milvus Lite on one database file, without gRPC keep-alive pings.

    pymilvus pings its server every 10 seconds, even between requests. The Milvus Lite gRPC server accepts
    far fewer pings, so after a while it closes the connection with "too many pings", and opening the next
    client can then fail. A local file needs no keep-alive, so the pings are turned off.

    Milvus Lite lets one process at a time open a database file. A second process gets only "Open local milvus
    failed" from pymilvus, so this error is replaced by one that names the usual cause.

    :param milvus_client_type: The ``MilvusClient`` class from the lazy loader.
    :param open_error_type: The pymilvus error raised when Milvus Lite can't open the file.
    :param database_path: The ``milvus.db`` file of the index.
    :return: The open client.
    :raises StoreError: Milvus Lite can't open the file, most often because another process has it open.
    """
    no_pings = {"grpc.keepalive_time_ms": 2**31 - 1, "grpc.keepalive_permit_without_calls": False}
    try:
        return milvus_client_type(str(database_path), grpc_options=no_pings)
    except open_error_type as error:
        raise StoreError(
            f"Milvus Lite can't open {database_path}. Most often another process has this index open: Milvus "
            "Lite allows one process per index. Wait for that process to end, or copy the index folder for the "
            "second process. The Milvus Lite log above gives the exact reason."
        ) from error


def _manifest_from_dict(data: Mapping[str, object], manifest_path: Path) -> IndexManifest:
    """Build one manifest from its JSON object, refusing missing or wrongly typed fields.

    :param data: Decoded ``manifest.json`` of a SkinnyRAG index.
    :param manifest_path: Path of the file, for error messages.
    :return: The parsed manifest.
    :raises StoreError: A field is missing or has the wrong type.
    """
    # Read the integer fields with their expected types; a wrong type is a mismatched index, not a silent default.
    int_fields = ("format_version", "dimension", "chunk_max_tokens", "chunk_overlap_tokens", "passage_count")
    int_values: dict[str, int] = {}
    for field_name in int_fields:
        value = data.get(field_name)
        if type(value) is not int:
            raise StoreError(f"manifest {manifest_path} has no integer field {field_name!r}: rebuild the index")
        int_values[field_name] = value

    # Read the non-empty string fields the same way.
    str_fields = ("embedding_model", "embedding_route", "skinnyrag_version")
    str_values: dict[str, str] = {}
    for field_name in str_fields:
        value = data.get(field_name)
        if not isinstance(value, str) or not value:
            raise StoreError(f"manifest {manifest_path} has no non-empty field {field_name!r}: rebuild the index")
        str_values[field_name] = value

    # Snapshot and profile ids are strings, empty only when the build didn't know them.
    snapshot_id = data.get("snapshot_id")
    if not isinstance(snapshot_id, str):
        raise StoreError(f"manifest {manifest_path} has no string field 'snapshot_id': rebuild the index")
    chunk_profile_id = data.get("chunk_profile_id")
    if not isinstance(chunk_profile_id, str):
        raise StoreError(f"manifest {manifest_path} has no string field 'chunk_profile_id': rebuild the index")

    # Only the two metrics SkinnyRAG writes are read.
    metric = data.get("metric")
    if metric not in (defaults.INDEX_METRIC, defaults.BUILD_INDEX_METRIC):
        raise StoreError(
            f"manifest {manifest_path} has metric {metric!r}: expected "
            f"{defaults.BUILD_INDEX_METRIC!r} or {defaults.INDEX_METRIC!r}; rebuild the index"
        )

    # Build the manifest from the checked values.
    return IndexManifest(
        format_version=int_values["format_version"],
        embedding_model=str_values["embedding_model"],
        embedding_route=str_values["embedding_route"],
        dimension=int_values["dimension"],
        chunk_max_tokens=int_values["chunk_max_tokens"],
        chunk_overlap_tokens=int_values["chunk_overlap_tokens"],
        passage_count=int_values["passage_count"],
        skinnyrag_version=str_values["skinnyrag_version"],
        snapshot_id=snapshot_id,
        chunk_profile_id=chunk_profile_id,
        metric=str(metric),
    )


def _write_manifest(manifest_path: Path, manifest: IndexManifest) -> None:
    """Write one manifest as JSON, with the dataclass fields as keys.

    :param manifest_path: Destination file.
    :param manifest: Manifest to write.
    """
    # Payload shape: one JSON key per manifest field, in field order.
    payload = {
        "format_version": manifest.format_version,
        "embedding_model": manifest.embedding_model,
        "embedding_route": manifest.embedding_route,
        "dimension": manifest.dimension,
        "chunk_max_tokens": manifest.chunk_max_tokens,
        "chunk_overlap_tokens": manifest.chunk_overlap_tokens,
        "passage_count": manifest.passage_count,
        "skinnyrag_version": manifest.skinnyrag_version,
        "snapshot_id": manifest.snapshot_id,
        "chunk_profile_id": manifest.chunk_profile_id,
        "metric": manifest.metric,
    }
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _read_manifest_object(index_dir: Path) -> dict[str, object]:
    """Check that the index files exist, then read manifest.json as a JSON object.

    :param index_dir: Index directory.
    :return: The decoded manifest.
    :raises StoreError: The directory, the manifest or milvus.db is missing, or the manifest is not a JSON object.
    """
    # A missing directory or manifest means there is no index to open.
    manifest_path = index_dir / _MANIFEST_NAME
    if not index_dir.is_dir():
        raise StoreError(f"index directory {index_dir} does not exist: build the index first")
    if not manifest_path.is_file():
        raise StoreError(f"index at {index_dir} has no manifest.json: build the index first")
    if not (index_dir / _MILVUS_DB_NAME).exists():
        raise StoreError(f"index at {index_dir} has no milvus.db: rebuild the index")

    # Read and decode the manifest JSON; an unreadable or non-object manifest asks for a rebuild.
    try:
        decoded: object = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise StoreError(f"manifest {manifest_path} is not readable JSON: rebuild the index") from error
    if not isinstance(decoded, dict):
        raise StoreError(f"manifest {manifest_path} is not a JSON object: rebuild the index")
    return decoded


def _hit_field(hit: Any, field_name: str) -> Any:
    """Read one field of a Milvus search or query hit, at the top level or under ``entity``.

    :param hit: One hit returned by pymilvus.
    :param field_name: Field to read, for example ``"passage_id"``.
    :return: The field value.
    """
    # Search hits carry output fields at the top level; fall back to the nested entity.
    try:
        return hit[field_name]
    except (KeyError, IndexError, TypeError):
        return hit["entity"][field_name]


def _benchmark_manifest(layout: BenchmarkLayout) -> IndexManifest:
    """Describe a frozen benchmark index in our manifest terms; its chunks used the benchmark sizes."""
    return IndexManifest(
        format_version=1,
        embedding_model=layout.embedding_model,
        embedding_route=layout.embedding_route,
        dimension=layout.dimension,
        chunk_max_tokens=defaults.CHUNK_MAX_TOKENS,
        chunk_overlap_tokens=defaults.CHUNK_OVERLAP_TOKENS,
        passage_count=layout.passage_count,
        skinnyrag_version="benchmark",
    )


def _deduped_chunks(passage_ids: Sequence[str]) -> Iterator[list[str]]:
    """Yield the identifiers in chunks below SQLite's bound-parameter limit, each chunk without repeats.

    :param passage_ids: Identifiers to read, in order.
    :return: Chunks of unique identifiers, in first-appearance order.
    """
    for start in range(0, len(passage_ids), defaults.SQLITE_MAX_KEYS_PER_QUERY):
        yield list(dict.fromkeys(passage_ids[start : start + defaults.SQLITE_MAX_KEYS_PER_QUERY]))


def _remove_unfinished_build(index_dir: Path) -> None:
    """Delete the files of an interrupted SkinnyRAG build in ``index_dir``, so a rerun can start again.

    A build writes a marker file before any other file, and removes it only after the manifest is written. So the
    files are removed only when the marker is there: files with the same names but no marker may belong to another
    program (``milvus.db`` is the default name of Milvus Lite), and they are never deleted.

    Only the files a build writes are removed: the Milvus Lite data (a folder or a file, by version), the passage
    table with its SQLite side files, and the marker. Nothing else in the folder is touched.

    :param index_dir: Index folder that holds no manifest.
    :raises StoreError: The folder holds build file names but no build marker.
    """
    # Find the build files that are there.
    milvus_path = index_dir / _MILVUS_DB_NAME
    passage_paths = [index_dir / (_PASSAGES_DB_NAME + suffix) for suffix in ("", "-journal", "-wal", "-shm")]
    leftovers = [path for path in (milvus_path, *passage_paths) if path.exists()]
    marker_path = index_dir / _BUILD_MARKER_NAME

    # Refuse files that no SkinnyRAG build marked as its own.
    if not marker_path.exists():
        if leftovers:
            names = ", ".join(path.name for path in leftovers)
            raise StoreError(
                f"index directory {index_dir} holds {names} but no manifest and no SkinnyRAG build marker, so these "
                "files may belong to another program: choose a new directory, or delete them yourself"
            )
        return

    # Remove the marked build, the marker last, so a crash during the cleanup leaves the build marked.
    logger.warning("index directory %s holds an unfinished build: removing it and starting again", index_dir)
    for path in leftovers:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    marker_path.unlink()


class MilvusStore:
    """Vector index and passage table of one corpus. Implements :class:`~skinnyrag.types.VectorStore`.

    Not shared across threads: one instance serves one question at a time.
    """

    def __init__(self, index_dir: Path, manifest: IndexManifest) -> None:
        """Use :meth:`create` or :meth:`open` instead."""
        # Start closed and empty: create() and open() fill the client and the flags below.
        self._index_dir = index_dir
        self.manifest = manifest
        self._client: Any = None
        self._passages_connection: sqlite3.Connection | None = None
        self._collection_name = _COLLECTION_NAME
        self._benchmark_layout: BenchmarkLayout | None = None
        self._filter_refusals = False
        self._building = False
        self._added_count = 0

    @classmethod
    def create(cls, index_dir: Path, manifest: IndexManifest) -> Self:
        """Create an empty index directory for a build: call :meth:`add` in batches, then :meth:`finish`.

        No vector index and no manifest exist until :meth:`finish`, so an interrupted build cannot be opened.

        An unfinished SkinnyRAG build in the same folder (its build marker, but no manifest) is removed and the
        build starts again: the vectors of a rerun come back from the embedding cache.

        :param index_dir: New folder for the index; it must not hold a finished index.
        :param manifest: Manifest fields of the new index, with passage count still to be filled.
        :return: A store in build mode, ready for :meth:`add` calls.
        :raises StoreError: The directory already holds a finished index, or index files that no SkinnyRAG build
            marked as its own.
        """
        # Refuse a finished index, then clear an unfinished build and mark the new folder.
        if (index_dir / _MANIFEST_NAME).exists():
            raise StoreError(
                f"index directory {index_dir} already holds an index: "
                "open it with MilvusStore.open or choose a new directory"
            )
        _remove_unfinished_build(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        (index_dir / _BUILD_MARKER_NAME).touch()

        # Create the Milvus collection and the passage table; close both again when either step fails.
        with ExitStack() as stack:
            # Passage ids are short hex strings in the benchmark indexes; 256 characters leave room for other corpora.
            passage_id_max_length = 256
            milvus_client_type, data_type, open_error_type = _load_milvus()
            client = _open_milvus_client(milvus_client_type, open_error_type, index_dir / _MILVUS_DB_NAME)
            stack.callback(client.close)
            schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
            schema.add_field("passage_id", data_type.VARCHAR, is_primary=True, max_length=passage_id_max_length)
            schema.add_field("vector", data_type.FLOAT_VECTOR, dim=manifest.dimension)
            client.create_collection(collection_name=_COLLECTION_NAME, schema=schema)

            # Create the passage table. The vector index and the manifest wait for finish().
            connection = sqlite3.connect(index_dir / _PASSAGES_DB_NAME, check_same_thread=False)
            stack.callback(connection.close)
            connection.execute(
                "CREATE TABLE passages (passage_id TEXT PRIMARY KEY, text TEXT NOT NULL, "
                "source_id TEXT NOT NULL, source_version TEXT NOT NULL, "
                "start INTEGER NOT NULL, end INTEGER NOT NULL) WITHOUT ROWID"
            )
            connection.commit()

            # Return a store in build mode that owns both connections and cancels their cleanup.
            store = cls(index_dir, manifest)
            store._client = client
            store._passages_connection = connection
            store._building = True
            stack.pop_all()
            return store

    @classmethod
    def open(cls, index_dir: Path) -> Self:
        """Open an existing index and check its manifest.

        :param index_dir: Folder of a finished index.
        :return: An open, read-only store.
        :raises StoreError: A file is missing or the manifest does not match the files.
        """
        # Read the manifest; a missing file or an unreadable manifest stops here.
        decoded = _read_manifest_object(index_dir)

        # A frozen benchmark index is read in place: its texts are in the collection, its spans in the manifest.
        if BenchmarkLayout.matches(decoded):
            layout = BenchmarkLayout.from_manifest(decoded, index_dir / _MANIFEST_NAME)
            store = cls(index_dir, _benchmark_manifest(layout))
            store._collection_name = layout.collection_name
            store._benchmark_layout = layout
            store._open_client_and_check()
            return store

        # Otherwise the manifest is ours, and the passage table must be there and agree with it.
        manifest = _manifest_from_dict(decoded, index_dir / _MANIFEST_NAME)
        store = cls(index_dir, manifest)
        with ExitStack() as stack:
            store._open_passages_and_check()
            stack.callback(store.close)
            store._open_client_and_check()
            stack.pop_all()
        return store

    def _open_passages_and_check(self) -> None:
        """Open passages.sqlite and check that its passage count equals the manifest count.

        :raises StoreError: The file is missing or unreadable, its table is missing, or the counts differ. The
            connection is then closed.
        """
        # A missing file means a partial index; the connection is only kept when every check passes.
        passages_path = self._index_dir / _PASSAGES_DB_NAME
        if not passages_path.is_file():
            raise StoreError(f"index at {self._index_dir} has no passages.sqlite: rebuild the index")
        connection = sqlite3.connect(passages_path, check_same_thread=False)
        try:
            table_row = connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'passages'"
            ).fetchone()
            if table_row is None:
                raise StoreError(f"passages.sqlite in {self._index_dir} has no passages table: rebuild the index")
            stored_count = int(connection.execute("SELECT COUNT(*) FROM passages").fetchone()[0])
            if stored_count != self.manifest.passage_count:
                raise StoreError(
                    f"manifest of {self._index_dir} says {self.manifest.passage_count} passages but the "
                    f"passage table holds {stored_count}: rebuild the index"
                )
        except StoreError:
            connection.close()
            raise
        except sqlite3.DatabaseError as error:
            connection.close()
            raise StoreError(
                f"passages.sqlite in {self._index_dir} is not a readable SQLite file: rebuild the index"
            ) from error
        self._passages_connection = connection

    def _open_client_and_check(self) -> None:
        """Open the Milvus client, check the collection schema and row count, and load the collection.

        :raises StoreError: The collection is missing or its dimension differs from the manifest. On any error,
            the Milvus client and the passage table are closed.
        """
        # Open Milvus Lite on the existing database; no passage text is read here.
        milvus_client_type, _data_type, open_error_type = _load_milvus()
        client = _open_milvus_client(milvus_client_type, open_error_type, self._index_dir / _MILVUS_DB_NAME)
        self._client = client
        opened = False
        try:
            # Check that the collection exists, holds passage_id and vector, and matches the manifest dimension.
            if not client.has_collection(self._collection_name):
                raise StoreError(
                    f"index at {self._index_dir} has no collection {self._collection_name!r}: rebuild the index"
                )
            described = client.describe_collection(self._collection_name)
            fields = {field["name"]: field for field in described["fields"]}
            if "vector" not in fields or "passage_id" not in fields:
                raise StoreError(
                    f"collection {self._collection_name!r} in {self._index_dir} misses passage_id or vector: "
                    "rebuild the index"
                )
            vector_dim = int(fields["vector"].get("params", {}).get("dim", 0))
            if vector_dim != self.manifest.dimension:
                raise StoreError(
                    f"collection {self._collection_name!r} in {self._index_dir} has dimension {vector_dim}, "
                    f"manifest says {self.manifest.dimension}: rebuild the index with the embedder dimension"
                )

            # Benchmark collections may mark refused passages; searches then skip them.
            self._filter_refusals = BenchmarkLayout.REFUSAL_FIELD in fields

            # Check the row count against the manifest, then load the collection for searching.
            row_count = int(client.get_collection_stats(self._collection_name)["row_count"])
            if row_count != self.manifest.passage_count:
                raise StoreError(
                    f"collection {self._collection_name!r} in {self._index_dir} holds {row_count} rows, "
                    f"manifest says {self.manifest.passage_count}: rebuild the index"
                )
            client.load_collection(self._collection_name)
            opened = True
        finally:
            # Any failure, expected or not, closes both connections before the error goes on.
            if not opened:
                client.close()
                self._client = None
                if self._passages_connection is not None:
                    self._passages_connection.close()
                    self._passages_connection = None

    def _require_client(self) -> Any:
        """Return the open Milvus client.

        :return: The Milvus client of this store.
        :raises StoreError: The store is closed.
        """
        if self._client is None:
            raise StoreError(f"index at {self._index_dir} is closed: open it again with MilvusStore.open")
        return self._client

    def add(self, passages: Sequence[Passage], vectors: FloatMatrix) -> None:
        """Insert one batch of passages and their vectors, row ``i`` of ``vectors`` for ``passages[i]``.

        Only during a build started by :meth:`create`. Nothing is flushed or indexed here: :meth:`finish` does
        that once. A passage identifier already stored raises :class:`StoreError`.

        :param passages: Passages of this batch, in order.
        :param vectors: One vector row per passage, of the manifest dimension.
        :raises StoreError: The store is not being built, is closed, or a passage identifier repeats.
        :raises ValueError: The vectors do not have one finite row per passage.
        """
        # Only a build started by create() accepts passages; opened indexes are read-only.
        if not self._building:
            raise StoreError(
                f"index at {self._index_dir} is not being built: create a new index with MilvusStore.create "
                "to add passages"
            )
        client = self._require_client()
        if self._passages_connection is None:
            raise StoreError(f"index at {self._index_dir} is closed: open it again with MilvusStore.open")

        # One vector row per passage, of the manifest dimension, with finite values.
        vector_array = np.asarray(vectors, dtype=np.float32)
        if vector_array.shape != (len(passages), self.manifest.dimension):
            raise ValueError(
                f"vectors have shape {vector_array.shape} for {len(passages)} passages at dimension "
                f"{self.manifest.dimension}: pass one vector per passage"
            )
        if len(passages) and not bool(np.all(np.isfinite(vector_array))):
            raise ValueError("passage vectors have NaN or infinite values: refuse these vectors")
        if not passages:
            return

        # An inner-product index equals cosine only on unit vectors: scale each row to length 1 exactly.
        if self.manifest.metric == defaults.BUILD_INDEX_METRIC:
            norms = np.linalg.norm(vector_array, axis=1, keepdims=True)
            if not bool(np.all(norms > 0)):
                raise ValueError("a passage vector is all zeros: it has no direction to search by")
            vector_array = vector_array / norms

        # Write the passage rows first: a duplicate identifier fails here, before Milvus gets a second row.
        try:
            with self._passages_connection:
                self._passages_connection.executemany(
                    "INSERT INTO passages "
                    "(passage_id, text, source_id, source_version, start, end) VALUES (?, ?, ?, ?, ?, ?)",
                    [
                        (
                            passage.passage_id,
                            passage.text,
                            passage.source_id,
                            passage.source_version,
                            passage.start,
                            passage.end,
                        )
                        for passage in passages
                    ],
                )
        except sqlite3.IntegrityError as error:
            raise StoreError(
                f"a passage identifier of this batch is already in the index at {self._index_dir}: "
                "give every passage a unique passage_id"
            ) from error

        # Then the vectors, in one insert for the whole batch. The rows stay NumPy arrays: as Python lists, they
        # would take 8 times the memory.
        rows = [
            {"passage_id": passage.passage_id, "vector": vector_array[row_index]}
            for row_index, passage in enumerate(passages)
        ]
        client.insert(collection_name=self._collection_name, data=rows)
        self._added_count += len(passages)

    def finish(self) -> IndexManifest:
        """End a build: flush once, create the FLAT index with the manifest metric, load it, write the manifest.

        :return: The final manifest, with the number of passages stored.
        :raises StoreError: The store is not being built.
        """
        # Only a build started by create() can be finished, and only once.
        if not self._building:
            raise StoreError(f"index at {self._index_dir} is not being built: nothing to finish")
        client = self._require_client()

        # Flush and index once, then load for searching. sync=False: waiting for the index asks the server for a
        # timestamp, which Milvus Lite does not implement (it logs an error with a traceback). A FLAT index has
        # nothing to build, and load_collection below waits until the collection can be searched.
        client.flush(self._collection_name)
        index_params = client.prepare_index_params()
        index_params.add_index(field_name="vector", index_type="FLAT", metric_type=self.manifest.metric)
        client.create_index(self._collection_name, index_params, sync=False)
        client.load_collection(self._collection_name)

        # The manifest is written last: its presence marks a complete index. Only then is the build marker removed.
        self.manifest = replace(self.manifest, passage_count=self._added_count)
        _write_manifest(self._index_dir / _MANIFEST_NAME, self.manifest)
        (self._index_dir / _BUILD_MARKER_NAME).unlink(missing_ok=True)
        self._building = False
        return self.manifest

    def search(self, vectors: FloatMatrix, limit: int) -> list[list[SearchHit]]:
        """Search every row in one Milvus call; sort each list by ``(-similarity, passage_id)``.

        :param vectors: Query matrix, one row per search, of the manifest dimension.
        :param limit: Hits kept per row.
        :return: One hit list per row, best first.
        :raises ValueError: The limit is below 1, or a row has the wrong dimension.
        :raises StoreError: The store is closed.
        """
        # Refuse a limit or a matrix the collection cannot answer.
        if limit < 1:
            raise ValueError(f"search limit must be at least 1, got {limit}")
        vector_array = np.asarray(vectors, dtype=np.float32)
        if vector_array.ndim != 2 or vector_array.shape[1] != self.manifest.dimension:
            raise ValueError(f"search vectors have shape {vector_array.shape}, expected (n, {self.manifest.dimension})")
        if vector_array.shape[0] == 0:
            return []
        client = self._require_client()

        # One Milvus call for every row; refused rows are filtered out only in benchmark collections.
        search_kwargs: dict[str, Any] = {}
        if self._filter_refusals:
            search_kwargs["filter"] = f"{BenchmarkLayout.REFUSAL_FIELD} == true"
        results = client.search(
            self._collection_name,
            data=vector_array.tolist(),
            anns_field="vector",
            search_params={"metric_type": self.manifest.metric},
            limit=limit,
            output_fields=["passage_id"],
            **search_kwargs,
        )

        # Sort every hit list by (-similarity, passage_id), as in the benchmark runs. Milvus returns exactly `limit`
        # hits, so a tie at the cutoff is decided by Milvus before this sort. The benchmark runs did the same, and
        # asking for more hits would change the pool, so this is kept to match them.
        ranked: list[list[SearchHit]] = []
        for hits in results:
            sorted_hits = sorted(
                hits,
                key=lambda hit: (-float(_hit_field(hit, "distance")), str(_hit_field(hit, "passage_id"))),
            )
            ranked.append(
                [
                    SearchHit(
                        passage_id=str(_hit_field(hit, "passage_id")),
                        similarity=float(_hit_field(hit, "distance")),
                    )
                    for hit in sorted_hits
                ]
            )
        return ranked

    def passages(self, passage_ids: Sequence[str]) -> list[Passage]:
        """Read passages with one ``SELECT ... WHERE passage_id IN (...)``, in the order of ``passage_ids``.

        :param passage_ids: Identifiers to read, in the order wanted back.
        :return: Passages in input order, duplicates included.
        :raises StoreError: An identifier is not in the index, or the store is closed.
        """
        # An empty read needs no query.
        if not passage_ids:
            return []

        # Benchmark-layout indexes read texts from Milvus instead of the passage table.
        if self._benchmark_layout is not None:
            return self._in_order(passage_ids, self._benchmark_layout.passages(self._collection_texts(passage_ids)))

        # A closed store in our layout has no passage table to read.
        if self._passages_connection is None:
            raise StoreError(f"index at {self._index_dir} is closed: open it again with MilvusStore.open")

        # Read in chunks below SQLite's bound-parameter limit, then return in input order.
        found: dict[str, Passage] = {}
        for chunk in _deduped_chunks(passage_ids):
            placeholders = ",".join("?" * len(chunk))
            rows = self._passages_connection.execute(
                "SELECT passage_id, text, source_id, source_version, start, end FROM passages "
                f"WHERE passage_id IN ({placeholders})",
                chunk,
            ).fetchall()
            for passage_id, text, source_id, source_version, span_start, span_end in rows:
                found[str(passage_id)] = Passage(
                    passage_id=str(passage_id),
                    text=str(text),
                    source_id=str(source_id),
                    source_version=str(source_version),
                    start=int(span_start),
                    end=int(span_end),
                )
        return self._in_order(passage_ids, found)

    def _collection_texts(self, passage_ids: Sequence[str]) -> dict[str, str]:
        """Read passage texts from the Milvus collection, as a benchmark index stores them.

        :param passage_ids: Identifiers to read.
        :return: The texts found, by passage id.
        """
        client = self._require_client()
        texts: dict[str, str] = {}
        for chunk in _deduped_chunks(passage_ids):
            result = client.query(
                self._collection_name,
                filter=f"passage_id in {json.dumps(chunk)}",
                output_fields=["passage_id", "text"],
                limit=len(chunk),
            )
            for row in result:
                texts[str(_hit_field(row, "passage_id"))] = str(_hit_field(row, "text"))
        return texts

    def _in_order(self, passage_ids: Sequence[str], found: Mapping[str, Passage]) -> list[Passage]:
        """Return found passages in the order of ``passage_ids``, refusing a missing identifier.

        :param passage_ids: Identifiers in the requested order.
        :param found: Passages read from the index, by identifier.
        :return: Passages in input order, duplicates included.
        :raises StoreError: An identifier is not in the index.
        """
        # Walk the identifiers in the requested order, refusing the first one the index does not hold.
        ordered: list[Passage] = []
        for passage_id in passage_ids:
            passage = found.get(passage_id)
            if passage is None:
                raise StoreError(
                    f"passage {passage_id!r} is not in the index at {self._index_dir}: "
                    "the index and the search results disagree; rebuild the index"
                )
            ordered.append(passage)
        return ordered

    def close(self) -> None:
        """Close Milvus and the passage table."""
        # Closing is idempotent, so owners can call it in a finally block.
        if self._client is not None:
            self._client.close()
            self._client = None
        if self._passages_connection is not None:
            self._passages_connection.close()
            self._passages_connection = None

    def __enter__(self) -> Self:
        """Return the store itself."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the store."""
        self.close()
