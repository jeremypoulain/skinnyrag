"""Find, download and check the tokenizer that counts the tokens of each passage.

Chunks are counted with the ``tokenizer.json`` of the embedding model, Nemotron 3.5 Embed, at a pinned revision whose
SHA-256 is checked. It only sets passage boundaries; the embedding model reads the passages unchanged.

The file is found in this order: an explicit path, ``SKINNYRAG_TOKENIZER_PATH``, then the Hugging Face cache at the
pinned revision. When it is not in the cache, it is downloaded once from that revision, checked against its pinned
SHA-256, and only then written into the cache.
"""

import hashlib
import logging
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

from tokenizers import Tokenizer

from skinnyrag import defaults

__all__ = ["load_tokenizer"]

logger = logging.getLogger(__name__)


def load_tokenizer(tokenizer_path: Path | None = None) -> Tokenizer:
    """Load the Nemotron 3.5 Embed tokenizer after checking the SHA-256 of its file.

    It only sets passage boundaries; the embedding model reads the passages unchanged.

    :param tokenizer_path: Path to ``tokenizer.json``; ``None`` reads ``SKINNYRAG_TOKENIZER_PATH``, then the
        Hugging Face cache (``HF_HUB_CACHE``, ``HF_HOME``, then ``~/.cache/huggingface``) at the pinned revision.
        When no path is given and the file is not in the cache, it is downloaded once from the pinned revision
        and written into the cache.
    :return: The loaded tokenizer.
    :raises FileNotFoundError: A given path (explicit or from the environment variable) is missing; the message
        gives the ``hf download`` command.
    :raises ValueError: The file, given or downloaded, has another SHA-256 than
        ``defaults.CHUNK_TOKENIZER_SHA256``.
    """
    # Resolve the file: a given path is used as given, otherwise the cache is searched, and a file that is
    # not in the cache is downloaded into it.
    given_path = _given_tokenizer_path(tokenizer_path)
    resolved_path: Path | None
    if given_path is not None:
        resolved_path = given_path if given_path.is_file() else None
    else:
        resolved_path = _cached_tokenizer_path()
        if resolved_path is None:
            resolved_path = _download_tokenizer(_tokenizer_cache_path())

    # A given path that does not exist is an error; the message names the download command.
    if resolved_path is None:
        download_command = (
            f"hf download {defaults.CHUNK_TOKENIZER_REPO} tokenizer.json --revision {defaults.CHUNK_TOKENIZER_REVISION}"
        )
        raise FileNotFoundError(
            "no Nemotron 3.5 Embed tokenizer.json found: download it with "
            f"`{download_command}`, or give its path with ChunkingSettings(tokenizer_path=...) "
            f"or the {defaults.TOKENIZER_PATH_VARIABLE} environment variable"
        )

    # Check the hash before loading, then parse the same verified bytes, so the file cannot change in between.
    tokenizer_bytes = resolved_path.read_bytes()
    file_sha256 = hashlib.sha256(tokenizer_bytes).hexdigest()
    if file_sha256 != defaults.CHUNK_TOKENIZER_SHA256:
        raise ValueError(
            f"tokenizer file {resolved_path} has SHA-256 {file_sha256}, expected "
            f"{defaults.CHUNK_TOKENIZER_SHA256}: give the original tokenizer.json of revision "
            f"{defaults.CHUNK_TOKENIZER_REVISION} (see `hf download {defaults.CHUNK_TOKENIZER_REPO} "
            "tokenizer.json --revision " + defaults.CHUNK_TOKENIZER_REVISION + "`)"
        )
    return Tokenizer.from_buffer(tokenizer_bytes)


def _given_tokenizer_path(tokenizer_path: Path | None) -> Path | None:
    """Return the path given explicitly or by the environment variable, or ``None`` when neither is given."""
    # An explicit path wins over the environment variable.
    if tokenizer_path is not None:
        return Path(tokenizer_path)
    environment_path = os.environ.get(defaults.TOKENIZER_PATH_VARIABLE)
    return Path(environment_path) if environment_path else None


def _cached_tokenizer_path() -> Path | None:
    """Return the first cache location that holds the pinned tokenizer, or ``None`` when the cache misses."""
    # Take the first cache location, in search order, that holds the pinned revision.
    for candidate in _huggingface_cache_candidates():
        if candidate.is_file():
            return candidate
    return None


def _tokenizer_cache_path() -> Path:
    """Return the download target: the pinned path under the first Hugging Face cache root."""
    # The first root in search order receives the download: ``HF_HUB_CACHE`` when set, else
    # ``HF_HOME/hub`` when set, else ``~/.cache/huggingface/hub``.
    return _huggingface_cache_candidates()[0]


def _tokenizer_download_url() -> str:
    """Return the pinned ``tokenizer.json`` URL on Hugging Face (a public repository, no login)."""
    return f"https://huggingface.co/{defaults.CHUNK_TOKENIZER_REPO}/resolve/{defaults.CHUNK_TOKENIZER_REVISION}/tokenizer.json"


def _download_tokenizer(target_path: Path) -> Path:
    """Download the pinned tokenizer into the Hugging Face cache layout, after checking its SHA-256.

    :param target_path: Destination file, ``snapshots/<revision>/tokenizer.json`` under one cache root.
    :return: The destination path, written only when the downloaded bytes match the pinned SHA-256.
    :raises ValueError: The downloaded file has another SHA-256; no file is left at the target.
    """
    # Download to a temporary file next to the target, so the rename below stays on one file system.
    download_url = _tokenizer_download_url()
    target_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("downloading tokenizer.json from %s to %s", download_url, target_path)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{target_path.name}.", suffix=".part", dir=target_path.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            with urlopen(download_url, timeout=defaults.DOWNLOAD_TIMEOUT_SEC) as response:
                shutil.copyfileobj(response, temporary)

        # Check the SHA-256 of the downloaded file before it may take the target name.
        downloaded_sha256 = hashlib.sha256(temporary_path.read_bytes()).hexdigest()
        if downloaded_sha256 != defaults.CHUNK_TOKENIZER_SHA256:
            raise ValueError(
                f"downloaded tokenizer file from {download_url} has SHA-256 {downloaded_sha256}, expected "
                f"{defaults.CHUNK_TOKENIZER_SHA256}: nothing was saved; check the connection and try again"
            )

        # Rename the checked file into the cache layout.
        temporary_path.replace(target_path)
        temporary_path = None
    finally:
        # A failed download leaves neither the destination nor the temporary file behind.
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return target_path


def _huggingface_cache_candidates() -> list[Path]:
    """List the pinned tokenizer path under each Hugging Face cache root, in search order."""
    # Collect the cache roots in search order: ``HF_HUB_CACHE``, then ``HF_HOME/hub``, then the home cache.
    hub_roots: list[Path] = []
    hub_cache = os.environ.get("HF_HUB_CACHE")
    if hub_cache:
        hub_roots.append(Path(hub_cache))
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        hub_roots.append(Path(hf_home) / "hub")
    hub_roots.append(Path.home() / ".cache" / "huggingface" / "hub")

    # Build the pinned path under each root. The repository folder inside a hub cache always has this name
    # for the pinned model: the repository name with ``/`` changed to ``--``.
    repository_folder = defaults.CHUNK_TOKENIZER_REPO.replace("/", "--")
    return [
        hub_root / f"models--{repository_folder}" / "snapshots" / defaults.CHUNK_TOKENIZER_REVISION / "tokenizer.json"
        for hub_root in hub_roots
    ]
