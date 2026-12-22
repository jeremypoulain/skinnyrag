"""The index and prepare commands: build an index, refuse to overwrite it, and name missing raw files."""

import json

import pytest

from cli_support import DIMENSION
from fakes import FakeEmbeddingServer, pinned_tokenizer_path
from skinnyrag import defaults
from skinnyrag.cli import main


@pytest.mark.integration
def test_index_builds_an_index_and_refuses_to_overwrite_it(tmp_path, capsys, monkeypatch):
    # Bug caught: index writing no manifest, its summary disagreeing with the store, or overwriting in place.
    tokenizer_path = pinned_tokenizer_path()
    if tokenizer_path is None:
        pytest.skip("pinned tokenizer.json not found (set SKINNYRAG_TOKENIZER_PATH or download it)")
    monkeypatch.setenv("SKINNYRAG_TOKENIZER_PATH", str(tokenizer_path))
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "one.md").write_text("# First\n\nA short first document about cats and dogs.\n", encoding="utf-8")
    (docs_dir / "two.md").write_text("# Second\n\nA short second document about birds.\n", encoding="utf-8")
    index_dir = tmp_path / "index"
    cache_path = tmp_path / "embeddings.sqlite3"

    with FakeEmbeddingServer(dimension=DIMENSION) as embedding_server:
        arguments = [
            "index",
            str(docs_dir),
            "--out",
            str(index_dir),
            "--embedder",
            embedding_server.base_url,
            "--embedder-dimension",
            str(DIMENSION),
            "--cache",
            str(cache_path),
        ]
        main(arguments)
        summary = capsys.readouterr().out.strip().splitlines()[-1]
        manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
        assert "indexed" in summary
        assert "2 documents" in summary
        assert manifest["passage_count"] >= 2
        assert manifest["snapshot_id"]
        assert manifest["embedding_route"] == "vllm"
        assert manifest["embedding_model"] == defaults.VLLM_SERVED_MODEL
        assert cache_path.exists()

        # Building over the finished index must fail with exit code 2, not mix two snapshots.
        with pytest.raises(SystemExit) as exit_info:
            main(arguments)
        assert exit_info.value.code == 2


def test_prepare_without_download_refuses_missing_raw_files_and_names_the_flag(tmp_path, capsys):
    # Bug caught: prepare downloading by itself, or failing without saying how to get the raw files.
    out_dir = tmp_path / "data"

    with pytest.raises(SystemExit) as exit_info:
        main(["prepare", "nq", "--out", str(out_dir)])

    assert exit_info.value.code == 2
    error_text = capsys.readouterr().err
    assert "--download" in error_text
    assert "nq_rear.json" in error_text
    raw_dir = out_dir / "raw"
    assert not raw_dir.is_dir() or not list(raw_dir.glob("*"))


def test_prepare_refuses_an_unknown_benchmark_name(tmp_path, capsys):
    # Bug caught: a typo preparing a different benchmark, or an error that does not list the valid names.
    with pytest.raises(SystemExit) as exit_info:
        main(["prepare", "hover", "--out", str(tmp_path / "data")])

    assert exit_info.value.code == 2
    error_text = capsys.readouterr().err
    assert "musique" in error_text
    assert "popqa" in error_text
