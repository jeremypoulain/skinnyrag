"""The layout of the frozen benchmark indexes, which :class:`~skinnyrag.retrieval.store.MilvusStore` reads in place.

The benchmark runs built their indexes with another program. Such an index folder holds a Milvus Lite database
and a ``manifest.json`` with an ``identity`` block, but no ``passages.sqlite``:

- the collection is ``idx_<index_id>``, and it holds the passage texts next to the vectors;
- the manifest lists one span per passage: ``[passage_id, source_id, source_version, start, end, text_digest]``;
- a collection may mark passages the embedder refused with ``has_embedding == false``. Searches skip them.

This module reads that manifest and joins the texts with their spans. The store does the Milvus calls.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, NamedTuple, Self

from skinnyrag.errors import StoreError
from skinnyrag.types import Passage

__all__ = ["BenchmarkLayout", "PassageSpan"]


class PassageSpan(NamedTuple):
    """Where one passage of a benchmark index comes from: its source document and character offsets."""

    source_id: str
    source_version: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class BenchmarkLayout:
    """What the store needs to read one frozen benchmark index.

    :param collection_name: The Milvus collection, ``idx_<index_id>``.
    :param dimension: The vector dimension.
    :param embedding_model: The embedding model named by the manifest, or ``"benchmark"``.
    :param embedding_route: The embedding route (or provider) named by the manifest, or ``"benchmark"``.
    :param passage_count: The passage count of the manifest, or the number of spans when it has none.
    :param spans: The span of every passage, by passage id.
    """

    REFUSAL_FIELD: ClassVar[str] = "has_embedding"
    """Collection field that marks passages the embedder refused; a search keeps only rows where it is true."""

    collection_name: str
    dimension: int
    embedding_model: str
    embedding_route: str
    passage_count: int
    spans: dict[str, PassageSpan]

    @staticmethod
    def matches(manifest_data: Mapping[str, object]) -> bool:
        """Return whether a decoded ``manifest.json`` is a benchmark manifest: an identity block, no format version."""
        return "identity" in manifest_data and "format_version" not in manifest_data

    @classmethod
    def from_manifest(cls, data: Mapping[str, object], manifest_path: Path) -> Self:
        """Read a benchmark ``manifest.json``.

        :param data: The decoded manifest, with ``index_id`` and ``identity``.
        :param manifest_path: Path of the file, for error messages.
        :return: The layout of the index.
        :raises StoreError: The manifest doesn't have the expected shape.
        """
        # Read the identity: embedding description, dimension and one span record per passage.
        index_id = data.get("index_id")
        identity = data.get("identity")
        if not isinstance(index_id, str) or not index_id or not isinstance(identity, Mapping):
            raise StoreError(f"benchmark manifest {manifest_path} has no index_id and identity: rebuild the index")
        embedding = identity.get("embedding")
        if not isinstance(embedding, Mapping):
            embedding = {}
        dimension = identity.get("dimension")
        if type(dimension) is not int:
            embedded_dimension = embedding.get("dimension")
            if type(embedded_dimension) is not int:
                raise StoreError(f"benchmark manifest {manifest_path} has no dimension: rebuild the index")
            dimension = embedded_dimension
        passage_records = identity.get("passages")
        if not isinstance(passage_records, list):
            raise StoreError(f"benchmark manifest {manifest_path} has no passage list: rebuild the index")

        # Passage records are [passage_id, source_id, source_version, start, end, text_digest].
        spans: dict[str, PassageSpan] = {}
        for record in passage_records:
            if not isinstance(record, list) or len(record) < 5:
                raise StoreError(
                    f"benchmark manifest {manifest_path} has a malformed passage record: rebuild the index"
                )
            passage_id, source_id, source_version, start, end = record[:5]
            if (
                not isinstance(passage_id, str)
                or not isinstance(source_id, str)
                or not isinstance(source_version, str)
                or type(start) is not int
                or type(end) is not int
            ):
                raise StoreError(
                    f"benchmark manifest {manifest_path} has a malformed passage record: rebuild the index"
                )
            spans[passage_id] = PassageSpan(source_id, source_version, start, end)

        # Name the embedding as the manifest does; the vectors were built by the benchmark implementation.
        model_id = embedding.get("model_id")
        route_provider = embedding.get("route_provider")
        provider = embedding.get("provider")
        if isinstance(route_provider, str) and route_provider:
            embedding_route = route_provider
        elif isinstance(provider, str) and provider:
            embedding_route = provider
        else:
            embedding_route = "benchmark"
        passage_count = data.get("passage_count")
        return cls(
            collection_name=f"idx_{index_id}",
            dimension=dimension,
            embedding_model=model_id if isinstance(model_id, str) and model_id else "benchmark",
            embedding_route=embedding_route,
            passage_count=passage_count if type(passage_count) is int else len(spans),
            spans=spans,
        )

    def passages(self, texts: Mapping[str, str]) -> dict[str, Passage]:
        """Join passage texts read from the collection with their spans.

        :param texts: Passage texts by passage id, as read from the collection.
        :return: The passages by passage id. A passage with no span in the manifest is left out, so the store
            reports it as missing.
        """
        found: dict[str, Passage] = {}
        for passage_id, text in texts.items():
            span = self.spans.get(passage_id)
            if span is None:
                continue
            found[passage_id] = Passage(
                passage_id=passage_id,
                text=text,
                source_id=span.source_id,
                source_version=span.source_version,
                start=span.start,
                end=span.end,
            )
        return found
