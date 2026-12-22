"""SQLite cache: batched reads in key order, one transaction writes, read-only never creates."""

import sqlite3

import pytest

from skinnyrag.clients.cache import CacheSettings, CacheTable, SqliteCache


def test_round_trip_returns_values_in_key_order_with_misses_as_none(tmp_path):
    # Bug caught: returning rows in SELECT order instead of the caller's key order.
    cache = SqliteCache(CacheSettings(tmp_path / "cache.sqlite3"), CacheTable.EMBEDDINGS)
    cache.put_many([(b"beta", b"2"), (b"alpha", b"1")])
    assert cache.get_many([b"alpha", b"missing", b"beta"]) == [b"1", None, b"2"]
    cache.close()


def test_get_many_reads_more_keys_than_one_sqlite_query_holds(tmp_path):
    # Bug caught: one IN (...) query over SQLite's 999 bound-parameter limit (or ours, 900).
    cache = SqliteCache(CacheSettings(tmp_path / "cache.sqlite3"), CacheTable.DECIDER)
    items = [(f"key-{index:04d}".encode(), f"value-{index}") for index in range(1900)]
    cache.put_many(items)
    values = cache.get_many([key for key, _value in items])
    assert values == [value for _key, value in items]
    cache.close()


def test_put_many_keeps_the_first_value_of_a_key(tmp_path):
    # Bug caught: overwriting a frozen vector with a recomputed one (INSERT OR IGNORE is the contract).
    cache = SqliteCache(CacheSettings(tmp_path / "cache.sqlite3"), CacheTable.EMBEDDINGS)
    cache.put_many([(b"key", b"first")])
    cache.put_many([(b"key", b"second")])
    assert cache.get_many([b"key"]) == [b"first"]
    cache.close()


def test_read_only_missing_file_is_all_misses_and_is_never_created(tmp_path):
    # Bug caught: cache-only mode creating an empty file, hiding a wrong cache path.
    path = tmp_path / "absent.sqlite3"
    cache = SqliteCache(CacheSettings(path, mode="read_only"), CacheTable.EMBEDDINGS)
    assert cache.get_many([b"a", b"b"]) == [None, None]
    assert not path.exists()
    cache.close()


def test_read_only_put_is_refused(tmp_path):
    # Bug caught: writing through a cache-only (read_only) settings object.
    cache = SqliteCache(CacheSettings(tmp_path / "cache.sqlite3", mode="read_only"), CacheTable.EMBEDDINGS)
    with pytest.raises(ValueError, match="read-only"):
        cache.put_many([(b"key", b"value")])
    cache.close()


def test_read_only_reads_a_frozen_layout_file(tmp_path):
    # Bug caught: creating/changing the table in read-only mode (the frozen caches must open as-is).
    path = tmp_path / "frozen.sqlite3"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE embeddings (key BLOB PRIMARY KEY, vector BLOB NOT NULL) WITHOUT ROWID")
    connection.execute("INSERT INTO embeddings VALUES (?, ?)", (b"k", b"v"))
    connection.commit()
    connection.close()
    cache = SqliteCache(CacheSettings(path, mode="read_only"), CacheTable.EMBEDDINGS)
    assert cache.get_many([b"k"]) == [b"v"]
    cache.close()

    # The file still has exactly the benchmark layout, untouched tables included.
    check = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    schema = check.execute("SELECT sql FROM sqlite_master WHERE name = 'embeddings'").fetchone()[0]
    assert "WITHOUT ROWID" in schema
    check.close()


@pytest.mark.parametrize("mode", ["read_only", "read_write"])
def test_a_damaged_cache_file_gives_a_clear_error(tmp_path, mode):
    # Bug caught: a raw sqlite3.DatabaseError ("file is not a database") with no advice, and an open connection.
    cache_path = tmp_path / "cache.sqlite3"
    cache_path.write_bytes(b"not a database file" * 100)
    cache = SqliteCache(CacheSettings(cache_path, mode=mode), CacheTable.EMBEDDINGS)
    with pytest.raises(ValueError, match="not a readable SQLite file"):
        cache.get_many([b"key"])
