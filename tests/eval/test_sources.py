"""Benchmark source files: the pinned checks, and downloads that only rename after the hash matches."""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from fakes import sha256_hex
from skinnyrag.eval.sources import Benchmark, DrawSource, SourceFile, download_sources, verify_sources

CONTENT_A = b'{"questions": []}'
CONTENT_B = b'{"corpus": []}'


class _FileHandler(BaseHTTPRequestHandler):
    """Serve fixed bytes per path, counting the requests, for the download tests."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        """Silence the default request logging."""
        return

    def do_GET(self) -> None:
        """Send the bytes registered for this path, or a 404."""
        # Record the path and look up its registered body; send the body, or 404 when missing.
        server: _FileServer = self.server.fake  # type: ignore[attr-defined]
        with server.lock:
            server.requests.append(self.path)
            body = server.files.get(self.path)
        if body is None:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _FileServer:
    """Local HTTP server on 127.0.0.1 with a random port, serving registered files."""

    def __init__(self, files: dict[str, bytes]) -> None:
        """Start listening; ``files`` maps URL paths to response bytes."""
        self.files = files
        self.requests: list[str] = []
        self.lock = threading.Lock()
        self._http_server = ThreadingHTTPServer(("127.0.0.1", 0), _FileHandler)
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

    def __enter__(self) -> "_FileServer":
        """Return the server itself."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Close the server."""
        self.close()


def _use_local_files(monkeypatch, server: _FileServer) -> None:
    """Point one benchmark at the local server for a test, restored by monkeypatch afterwards."""
    local_files = (
        SourceFile("a.json", f"{server.base_url}/a.json", sha256_hex(CONTENT_A)),
        SourceFile("b.json", f"{server.base_url}/b.json", sha256_hex(CONTENT_B)),
    )
    monkeypatch.setattr(Benchmark.NQ, "_value_", local_files)


def test_verify_sources_missing_file_names_the_download_command(tmp_path):
    # Bug caught: a missing raw file reported as an unrelated IO error, with no way forward.
    with pytest.raises(FileNotFoundError) as error_info:
        verify_sources(Benchmark.NQ, tmp_path)
    message = str(error_info.value)
    assert "nq_rear.json" in message
    assert "--download" in message
    assert "skinnyrag prepare" in message


def test_verify_sources_hash_mismatch_names_the_file_and_its_url(tmp_path):
    # Bug caught: a wrong-version file silently accepted, which would shift every gold span.
    (tmp_path / "nq_rear.json").write_bytes(b"wrong bytes")
    pinned_url = Benchmark.NQ.files[0].url

    with pytest.raises(ValueError, match="SHA-256") as error_info:
        verify_sources(Benchmark.NQ, tmp_path)
    message = str(error_info.value)
    assert "nq_rear.json" in message
    assert pinned_url in message


@pytest.mark.integration
def test_download_sources_writes_checked_files(tmp_path, monkeypatch):
    # Bug caught: files saved without the hash check, or renamed before the check.
    with _FileServer({"/a.json": CONTENT_A, "/b.json": CONTENT_B}) as server:
        _use_local_files(monkeypatch, server)
        download_sources(Benchmark.NQ, tmp_path)

        assert (tmp_path / "a.json").read_bytes() == CONTENT_A
        assert (tmp_path / "b.json").read_bytes() == CONTENT_B
        assert sorted(server.requests) == ["/a.json", "/b.json"]


@pytest.mark.integration
def test_download_sources_writes_nothing_on_a_bad_hash(tmp_path, monkeypatch):
    # Bug caught: a truncated or wrong download left in place under the real file name.
    with _FileServer({"/a.json": b"not the pinned bytes", "/b.json": CONTENT_B}) as server:
        _use_local_files(monkeypatch, server)

        with pytest.raises(ValueError, match="SHA-256"):
            download_sources(Benchmark.NQ, tmp_path)

        assert list(tmp_path.iterdir()) == []


@pytest.mark.integration
def test_download_sources_skips_a_file_that_already_matches(tmp_path, monkeypatch):
    # Bug caught: re-downloading a good file, wasting bandwidth and breaking offline reruns.
    (tmp_path / "a.json").write_bytes(CONTENT_A)
    with _FileServer({"/a.json": CONTENT_A, "/b.json": CONTENT_B}) as server:
        _use_local_files(monkeypatch, server)
        download_sources(Benchmark.NQ, tmp_path)

        assert server.requests == ["/b.json"]
        assert (tmp_path / "a.json").read_bytes() == CONTENT_A
        assert (tmp_path / "b.json").read_bytes() == CONTENT_B


def test_verify_sources_checks_the_draw_source_only_when_asked(tmp_path, monkeypatch):
    # Bug caught: dev or select drawn from an unchecked file, or a test preparation that needs the draw file.
    files = (
        SourceFile("q.json", "https://example.invalid/q.json", sha256_hex(CONTENT_A)),
        SourceFile("c.json", "https://example.invalid/c.json", sha256_hex(CONTENT_B)),
    )
    monkeypatch.setattr(Benchmark.HOTPOTQA, "_value_", files)
    (tmp_path / "q.json").write_bytes(CONTENT_A)
    (tmp_path / "c.json").write_bytes(CONTENT_B)

    verify_sources(Benchmark.HOTPOTQA, tmp_path)
    with pytest.raises(FileNotFoundError) as error_info:
        verify_sources(Benchmark.HOTPOTQA, tmp_path, include_draw_source=True)
    message = str(error_info.value)
    assert DrawSource.HOTPOTQA.file.name in message
    assert "--set dev" in message


@pytest.mark.parametrize("benchmark", [Benchmark.NQ, Benchmark.POPQA])
def test_single_hop_benchmarks_have_no_draw_source(tmp_path, benchmark):
    # Bug caught: NQ or PopQA dev questions prepared from a file that does not exist, instead of a clear refusal.
    with pytest.raises(ValueError, match="only test questions"):
        verify_sources(benchmark, tmp_path, include_draw_source=True)


def test_benchmark_name_is_case_insensitive_and_unknown_names_are_refused():
    # Bug caught: a CLI name rejected for its case, or a typo silently preparing another corpus.
    assert Benchmark.from_name("NQ").cli_name == "nq"
    with pytest.raises(ValueError, match="unknown benchmark"):
        Benchmark.from_name("hover")
