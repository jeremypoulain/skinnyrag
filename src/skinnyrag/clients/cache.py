"""SQLite caches for vectors, Decider scores and generated answers.

One class serves the three caches; only the table layout differs. The embeddings and Decider tables keep
the benchmark layout, so the frozen benchmark caches can be read as they are. Keys are computed by each client.
"""

import sqlite3
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import TracebackType
from typing import Literal, Self, TypeAlias, cast

from skinnyrag import defaults

__all__ = [
    "CacheMode",
    "CacheSettings",
    "CacheTable",
    "SqliteCache",
]

CacheMode: TypeAlias = Literal["read_write", "read_only"]
"""``read_only`` is the cache-only mode: the file is never created or written, and a miss is an error."""


@dataclass(frozen=True, slots=True)
class CacheSettings:
    """Where a cache lives and whether it may be written.

    :param path: SQLite file.
    :param mode: ``read_write`` (default) or ``read_only`` (cache-only: a miss raises ``CacheMissError``).
    """

    path: Path
    mode: CacheMode = "read_write"

    def __post_init__(self) -> None:
        """Refuse a non-Path file or an unknown mode."""
        if not isinstance(self.path, Path):
            raise ValueError(f"cache path must be a pathlib.Path, got {type(self.path).__name__}")
        if self.mode not in ("read_write", "read_only"):
            raise ValueError(f"cache mode must be 'read_write' or 'read_only', got {self.mode!r}")


class CacheTable(Enum):
    """Layout of one cache table: ``(key BLOB PRIMARY KEY, <value_column> <value_type> NOT NULL) WITHOUT ROWID``."""

    EMBEDDINGS = ("embeddings", "vector", "BLOB")  # benchmark layout: little-endian float32 blob
    DECIDER = ("jina_scores", "scores", "TEXT")  # benchmark layout: JSON list of floats
    ANSWERS = ("answers", "answer", "TEXT")  # new: JSON of GeneratedText

    def __init__(self, table_name: str, value_column: str, value_type: Literal["BLOB", "TEXT"]) -> None:
        """Expose the three parts of the layout as attributes."""
        self.table_name = table_name
        self.value_column = value_column
        self.value_type = value_type


class SqliteCache:
    """Key-value cache in one SQLite table, with one connection kept for the cache's lifetime.

    - The connection opens lazily, on first use. ``read_write`` uses WAL and ``synchronous=NORMAL``;
      ``read_only`` opens the file with a ``mode=ro`` URI and never creates it.
    - Reads batch the keys: one ``SELECT ... WHERE key IN (...)`` per ``defaults.SQLITE_MAX_KEYS_PER_QUERY`` keys.
    - Writes use one transaction per call and ``INSERT OR IGNORE``, under a lock, so parallel embedding
      workers can store their batches.
    """

    def __init__(self, settings: CacheSettings, table: CacheTable) -> None:
        """Keep the settings; nothing is opened here.

        :param settings: File and mode.
        :param table: Table layout.
        """
        self._settings = settings
        self._table = table
        self._connection: sqlite3.Connection | None = None
        self._write_lock = threading.Lock()

    @property
    def read_only(self) -> bool:
        """``True`` in cache-only mode."""
        return self._settings.mode == "read_only"

    def get_many(self, keys: Sequence[bytes]) -> list[bytes | str | None]:
        """Return the stored value of each key, or ``None`` for a miss, in the order of ``keys``.

        :param keys: Cache keys to read.
        :return: One value per key, in key order; ``None`` for a miss.
        """
        # An empty request needs no connection.
        if not keys:
            return []

        # A read-only cache whose file does not exist is all misses, and the file is never created.
        if self.read_only and not self._settings.path.exists():
            return [None] * len(keys)

        # Read the values by key, then return them in key order below.
        found: dict[bytes, bytes | str] = {}
        with self._write_lock:
            connection = self._ensure_connection()
            if connection is None:
                return [None] * len(keys)

            # A read-only file without this table (for example a new empty cache) is all misses.
            table_row = connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
                (self._table.table_name,),
            ).fetchone()
            if table_row is None:
                return [None] * len(keys)

            # Read in chunks below SQLite's bound-parameter limit.
            for start in range(0, len(keys), defaults.SQLITE_MAX_KEYS_PER_QUERY):
                chunk = keys[start : start + defaults.SQLITE_MAX_KEYS_PER_QUERY]
                placeholders = ",".join("?" * len(chunk))
                sql = (
                    f"SELECT key, {self._table.value_column} FROM {self._table.table_name} "
                    f"WHERE key IN ({placeholders})"
                )
                for key_value, stored in connection.execute(sql, chunk):
                    found[cast(bytes, key_value)] = cast("bytes | str", stored)
        return [found.get(key) for key in keys]

    def put_many(self, items: Sequence[tuple[bytes, bytes | str]]) -> None:
        """Store values in one transaction; existing keys keep their value.

        :param items: ``(key, value)`` pairs to store.
        :raises ValueError: The cache is read-only.
        """
        # A read-only cache never writes.
        if self.read_only:
            raise ValueError(
                f"cache {self._settings.path} is read-only (cache-only mode): "
                "open it with mode 'read_write' to store values"
            )
        if not items:
            return

        # Write the whole batch in one transaction, under the lock parallel workers share.
        with self._write_lock:
            connection = self._ensure_connection()
            if connection is None:  # pragma: no cover - read_write always returns a connection
                raise ValueError(f"cache {self._settings.path} could not be opened for writing")
            sql = f"INSERT OR IGNORE INTO {self._table.table_name} (key, {self._table.value_column}) VALUES (?, ?)"
            with connection:
                connection.executemany(sql, items)

    def _ensure_connection(self) -> sqlite3.Connection | None:
        """Open the one connection of this cache on first use, or return ``None`` for a missing read-only file.

        :return: The shared connection, or ``None`` when a read-only cache file does not exist.
        :raises ValueError: The file is not a readable SQLite file.
        """
        # Reuse the connection opened by an earlier call.
        if self._connection is not None:
            return self._connection

        # A read-only cache opens an existing file and never creates one. A frozen benchmark cache file may hold
        # every table we need; a missing table is read as all misses by the caller, never as an error here.
        if self.read_only:
            if not self._settings.path.exists():
                return None
            connection = sqlite3.connect(
                f"{self._settings.path.absolute().as_uri()}?mode=ro", uri=True, check_same_thread=False
            )
            _run_or_close(connection, self._settings.path, ["SELECT name FROM sqlite_master LIMIT 1"])
            self._connection = connection
            return connection

        # A writable cache creates its directory, its table, and uses WAL with NORMAL sync.
        self._settings.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self._settings.path, check_same_thread=False)
        _run_or_close(
            connection,
            self._settings.path,
            [
                "PRAGMA journal_mode=WAL",
                "PRAGMA synchronous=NORMAL",
                f"CREATE TABLE IF NOT EXISTS {self._table.table_name} "
                f"(key BLOB PRIMARY KEY, {self._table.value_column} {self._table.value_type} NOT NULL) WITHOUT ROWID",
            ],
        )
        connection.commit()
        self._connection = connection
        return connection

    def close(self) -> None:
        """Close the connection if it was opened."""
        # Closing is idempotent, so owners can call it in a finally block.
        with self._write_lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def __enter__(self) -> Self:
        """Return the cache itself."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the cache."""
        self.close()


def _run_or_close(connection: sqlite3.Connection, path: Path, statements: list[str]) -> None:
    """Run the first statements on a new connection; a damaged file closes it and raises a clear error.

    SQLite opens any file without complaint and only fails at the first statement, so this is where a
    damaged cache file shows up.

    :param connection: The connection just opened on ``path``.
    :param path: Cache file, for the message.
    :param statements: SQL statements to run, in order.
    :raises ValueError: The file is not a readable SQLite file.
    """
    try:
        for statement in statements:
            connection.execute(statement)
    except sqlite3.DatabaseError as error:
        connection.close()
        raise ValueError(
            f"cache file {path} is not a readable SQLite file: delete it or move it away, then run again"
        ) from error
