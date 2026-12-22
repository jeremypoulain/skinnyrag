"""The chunk tokenizer file: the pinned hash, the download command, and the download into the cache."""

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from skinnyrag import defaults
from skinnyrag.indexing import tokenizer as tokenizer_module
from skinnyrag.indexing.tokenizer import load_tokenizer


class _TokenizerHandler(BaseHTTPRequestHandler):
    """Serve the fixed bytes of the owning fake server for every GET."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        """Silence the default request logging."""
        return

    def do_GET(self) -> None:
        """Send the registered bytes with an explicit content length."""
        # Send the fixed body; the path is never inspected by the download tests.
        server: _BytesServer = self.server.fake  # type: ignore[attr-defined]
        body = server.body
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _BytesServer:
    """Local HTTP server on 127.0.0.1 with a random port, serving one fixed body."""

    def __init__(self, body: bytes) -> None:
        """Start listening; every GET answers with ``body``."""
        # Start the serving thread on an ephemeral loopback port.
        self.body = body
        self._http_server = ThreadingHTTPServer(("127.0.0.1", 0), _TokenizerHandler)
        self._http_server.fake = self  # type: ignore[attr-defined]
        self._thread = threading.Thread(target=self._http_server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        """HTTP base URL of this server, without a trailing slash."""
        host, port = self._http_server.server_address[:2]
        return f"http://{host}:{port}"

    def close(self) -> None:
        """Stop listening and join the serving thread."""
        self._http_server.shutdown()
        self._http_server.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> "_BytesServer":
        """Return the server itself."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Close the server."""
        self.close()


def _mini_tokenizer_bytes(tmp_path: Path) -> bytes:
    """Build the bytes of a minimal valid ``tokenizer.json`` (a WordLevel tokenizer saved to a file)."""
    # Build a Whitespace WordLevel tokenizer over three tokens, save it, and return its bytes.
    tokenizer = Tokenizer(models.WordLevel(vocab={"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    saved_path = tmp_path / "mini-tokenizer.json"
    tokenizer.save(str(saved_path))
    return saved_path.read_bytes()


def _use_fake_tokenizer_download(monkeypatch, tmp_path: Path, server: _BytesServer, expected_sha256: str) -> Path:
    """Redirect cache roots, pinned hash and download URL to fakes, and return the expected cache target."""
    # Point every cache root at the temporary folder, hide the home cache, and drop the environment path.
    hub_cache = tmp_path / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(hub_cache))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf-home"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv(defaults.TOKENIZER_PATH_VARIABLE, raising=False)

    # Patch the pinned hash and the download URL to the local fake server.
    monkeypatch.setattr(defaults, "CHUNK_TOKENIZER_SHA256", expected_sha256)
    monkeypatch.setattr(tokenizer_module, "_tokenizer_download_url", lambda: f"{server.base_url}/tokenizer.json")
    repository_folder = defaults.CHUNK_TOKENIZER_REPO.replace("/", "--")
    return (
        hub_cache / f"models--{repository_folder}" / "snapshots" / defaults.CHUNK_TOKENIZER_REVISION / "tokenizer.json"
    )


def test_missing_tokenizer_message_gives_the_download_command(tmp_path):
    # Bug caught: a bare "file not found" that leaves the user with no way to get the pinned file.
    with pytest.raises(FileNotFoundError) as error_info:
        load_tokenizer(tmp_path / "absent-tokenizer.json")
    message = str(error_info.value)
    assert "hf download" in message
    assert defaults.CHUNK_TOKENIZER_REPO in message
    assert defaults.CHUNK_TOKENIZER_REVISION in message


def test_tokenizer_with_a_wrong_hash_is_refused(tmp_path):
    # Bug caught: a different tokenizer file silently changing every token count and offset.
    fake_tokenizer = tmp_path / "tokenizer.json"
    fake_tokenizer.write_bytes(b"not the pinned tokenizer")
    if hashlib.sha256(b"not the pinned tokenizer").hexdigest() == defaults.CHUNK_TOKENIZER_SHA256:
        pytest.skip("test bytes collide with the pinned hash")
    with pytest.raises(ValueError, match="SHA-256"):
        load_tokenizer(fake_tokenizer)


@pytest.mark.integration
def test_missing_cached_tokenizer_is_downloaded_into_the_cache(tmp_path, monkeypatch):
    # Bug caught: a cache miss leaving the user to download by hand, or unchecked bytes entering the cache.
    body = _mini_tokenizer_bytes(tmp_path)
    expected_sha256 = hashlib.sha256(body).hexdigest()

    # Serve the mini tokenizer locally, redirect the download there, and load with no given path.
    with _BytesServer(body) as server:
        target_path = _use_fake_tokenizer_download(monkeypatch, tmp_path, server, expected_sha256)
        tokenizer = load_tokenizer()

    # The checked file lands at the cache target and loads as a working tokenizer.
    assert target_path.is_file()
    assert target_path.read_bytes() == body
    assert tokenizer.encode("hello world", add_special_tokens=False).offsets == [(0, 5), (6, 11)]


@pytest.mark.integration
def test_downloaded_tokenizer_with_a_wrong_hash_writes_nothing(tmp_path, monkeypatch):
    # Bug caught: wrong bytes renamed into the cache, poisoning every later token count.
    expected_sha256 = hashlib.sha256(_mini_tokenizer_bytes(tmp_path)).hexdigest()

    # Serve different bytes than the pinned hash expects, then load with no given path.
    with _BytesServer(b"not the pinned tokenizer") as server:
        target_path = _use_fake_tokenizer_download(monkeypatch, tmp_path, server, expected_sha256)
        with pytest.raises(ValueError, match="SHA-256"):
            load_tokenizer()

    # Nothing is left at the target, and no temporary download file remains beside it.
    assert not target_path.exists()
    assert not list(target_path.parent.iterdir())
