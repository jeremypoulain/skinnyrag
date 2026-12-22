"""The raw files of the five benchmarks, pinned by URL and SHA-256, and their check and download.

The test files are the HippoRAG 2 release of each benchmark. MuSiQue and 2Wiki come through a copy in the Zilliz
`vector-graph-rag` repository, with the same questions and passages. HotpotQA, NQ and PopQA come from the HippoRAG 2
dataset on Hugging Face. SkinnyRAG keeps only the question and corpus files: the HippoRAG OpenIE triple files of
MuSiQue, 2Wiki and HotpotQA are not needed, because SkinnyRAG uses no triples.

The dev and select questions of the three multi-hop benchmarks are drawn from one more file each
(``DrawSource``): the MuSiQue train set, and the official 2Wiki and HotpotQA dev sets. HippoRAG 2 drew its
1,000 test questions from the MuSiQue, 2Wiki and HotpotQA dev sets, and tuned its own settings on MuSiQue
train questions. MuSiQue train shares no paragraph with MuSiQue dev, so it is the only MuSiQue source with
enough questions that share no gold passage with the test questions.
"""

import hashlib
import logging
import shutil
import tempfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from urllib.request import urlopen

from skinnyrag import defaults

__all__ = ["Benchmark", "DrawSource", "SourceFile", "download_sources", "verify_sources"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SourceFile:
    """One raw file of a benchmark.

    :param name: File name in the source folder.
    :param url: Pinned download URL (a commit, not a branch, when the host allows it).
    :param sha256: SHA-256 of the file, in hex.
    """

    name: str
    url: str
    sha256: str

    def __post_init__(self) -> None:
        """Refuse an empty file name, URL or checksum."""
        if not self.name or not self.url or not self.sha256:
            raise ValueError("source file needs non-empty name, url and sha256 strings")


class Benchmark(Enum):
    """The five benchmarks. Each value is its ordered tuple of raw files (questions first, then corpus).

    The files are listed in reading order: questions first, then corpus.
    """

    MUSIQUE = (
        SourceFile(
            "musique.json",
            "https://raw.githubusercontent.com/zilliztech/vector-graph-rag/1c034849fb36a104dadb1ddf967abcfe5bbd99b7/evaluation/data/musique.json",
            "a1883c5edf273160a24d01f52b0b8e463d9e06ba023aeffb9bc40321af794c5f",
        ),
        SourceFile(
            "musique_corpus.json",
            "https://raw.githubusercontent.com/zilliztech/vector-graph-rag/1c034849fb36a104dadb1ddf967abcfe5bbd99b7/evaluation/data/musique_corpus.json",
            "73157a03ce3f0b1a5673dd5dc12bb970c24976dbffc688af9eecdd758c97ffcb",
        ),
    )
    TWOWIKI = (
        SourceFile(
            "2wikimultihopqa.json",
            "https://raw.githubusercontent.com/zilliztech/vector-graph-rag/1c034849fb36a104dadb1ddf967abcfe5bbd99b7/evaluation/data/2wikimultihopqa.json",
            "895cba294064df0c3302c76847b1fc08d99b5619f7663dfaa3b65cd780f1cac4",
        ),
        SourceFile(
            "2wikimultihopqa_corpus.json",
            "https://raw.githubusercontent.com/zilliztech/vector-graph-rag/1c034849fb36a104dadb1ddf967abcfe5bbd99b7/evaluation/data/2wikimultihopqa_corpus.json",
            "9d6e352952aafb18dab22bf8195039461321a44a949df902ae83bce134ad238a",
        ),
    )
    HOTPOTQA = (
        SourceFile(
            "hotpotqa.json",
            "https://huggingface.co/datasets/osunlp/HippoRAG_2/resolve/5ec05b38deecc3318bb432c69865959c56058990/hotpotqa.json",
            "3ad9c0bcbf93f41d7004ca6007049c904d2605046b314a2f7ecfb379c64cba6d",
        ),
        SourceFile(
            "hotpotqa_corpus.json",
            "https://huggingface.co/datasets/osunlp/HippoRAG_2/resolve/5ec05b38deecc3318bb432c69865959c56058990/hotpotqa_corpus.json",
            "9333647b922382776cd2cb02893b390d77984df85a91bfa8be411284978aca7d",
        ),
    )
    NQ = (
        SourceFile(
            "nq_rear.json",
            "https://huggingface.co/datasets/osunlp/HippoRAG_2/resolve/5ec05b38deecc3318bb432c69865959c56058990/nq_rear.json",
            "8acadaeff625790e8e10764d660d9ec46de6ac24eb241ac584c0171deca1d9cd",
        ),
        SourceFile(
            "nq_rear_corpus.json",
            "https://huggingface.co/datasets/osunlp/HippoRAG_2/resolve/5ec05b38deecc3318bb432c69865959c56058990/nq_rear_corpus.json",
            "c672a7c1813f1a3e1e7a0b1a29784bf7c5cf2d7a2934cb3ffc3b347843b42864",
        ),
    )
    POPQA = (
        SourceFile(
            "popqa.json",
            "https://huggingface.co/datasets/osunlp/HippoRAG_2/resolve/5ec05b38deecc3318bb432c69865959c56058990/popqa.json",
            "e0874255f9acff5f2de0a7b8ab9782558db31d9a364fee6c84519510955880b2",
        ),
        SourceFile(
            "popqa_corpus.json",
            "https://huggingface.co/datasets/osunlp/HippoRAG_2/resolve/5ec05b38deecc3318bb432c69865959c56058990/popqa_corpus.json",
            "16ccbb71d84c5c6e6d4073ef9b860a79f8f2c3869ce8f1ade85d3285c440ccd8",
        ),
    )

    @property
    def files(self) -> tuple[SourceFile, ...]:
        """Raw files of this benchmark, in reading order."""
        return self.value

    @property
    def cli_name(self) -> str:
        """Name used on the command line and in query ids: musique, 2wiki, hotpotqa, nq or popqa."""
        # One name per member, written here so the mapping stays next to the enum values.
        names = {
            Benchmark.MUSIQUE: "musique",
            Benchmark.TWOWIKI: "2wiki",
            Benchmark.HOTPOTQA: "hotpotqa",
            Benchmark.NQ: "nq",
            Benchmark.POPQA: "popqa",
        }
        return names[self]

    @classmethod
    def from_name(cls, name: str) -> "Benchmark":
        """Find a benchmark by its command-line name, case ignored.

        :param name: Command-line name, such as ``"nq"``.
        :return: The named benchmark.
        :raises ValueError: Unknown name; the message lists the five names.
        """
        # Match the five command-line names without regard to case or surrounding spaces.
        benchmarks_by_name = {benchmark.cli_name: benchmark for benchmark in cls}
        benchmark = benchmarks_by_name.get(name.strip().casefold())
        if benchmark is None:
            raise ValueError(f"unknown benchmark {name!r}: use one of 'musique', '2wiki', 'hotpotqa', 'nq', 'popqa'")
        return benchmark


class DrawSource(Enum):
    """The raw file from which the dev and select questions of a multi-hop benchmark are drawn.

    NQ and PopQA have no member: they keep only their test questions.
    """

    MUSIQUE = SourceFile(
        "musique_ans_v1.0_train.jsonl",
        "https://huggingface.co/datasets/bdsaglam/musique/resolve/22873a405dd809893b22ada0b499299fb612d2df/musique_ans_v1.0_train.jsonl",
        "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a",
    )
    TWOWIKI = SourceFile(
        "2wikimultihopqa_dev.json",
        "https://huggingface.co/datasets/voidful/2WikiMultihopQA/resolve/16852fde9d85cba158cf7e6517e7a3f9415a28c0/dev.json",
        "48b9bdc69654dc580fda5f935a48b88cb89f11887587310af60d406c8d0111a6",
    )
    # The original CMU server no longer answers; the archived copy has the original bytes.
    HOTPOTQA = SourceFile(
        "hotpot_dev_distractor_v1.json",
        "https://web.archive.org/web/20250512032701id_/http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json",
        "4e9ecb5c8d3b719f624d66b60f8d56bf227f03914f5f0753d6fa1b359d7104ea",
    )

    @property
    def file(self) -> SourceFile:
        """The pinned raw file of this source."""
        return self.value

    @classmethod
    def for_benchmark(cls, benchmark: Benchmark) -> "DrawSource | None":
        """Return the draw source of a benchmark, or ``None`` for NQ and PopQA, which have only test questions."""
        sources = {
            Benchmark.MUSIQUE: cls.MUSIQUE,
            Benchmark.TWOWIKI: cls.TWOWIKI,
            Benchmark.HOTPOTQA: cls.HOTPOTQA,
        }
        return sources.get(benchmark)


def verify_sources(benchmark: Benchmark, source_dir: Path, *, include_draw_source: bool = False) -> None:
    """Check that every raw file of a benchmark is present with its pinned SHA-256.

    :param benchmark: Benchmark to check.
    :param source_dir: Folder that holds the raw files.
    :param include_draw_source: Also check the file of the dev and select questions (``DrawSource``).
    :raises FileNotFoundError: A file is missing; the message says to run ``skinnyrag prepare --download``.
    :raises ValueError: A file has another SHA-256; the message names the file and its pinned URL. Also raised
        when ``include_draw_source`` is set for NQ or PopQA.
    """
    # Check the files in reading order; the first problem found is the one reported.
    command = f"skinnyrag prepare {benchmark.cli_name} --out <data-dir> --download"
    if include_draw_source:
        command += " --set dev"
    for source_file in _source_files(benchmark, include_draw_source):
        source_path = source_dir / source_file.name
        if not source_path.is_file():
            raise FileNotFoundError(
                f"raw file {source_file.name} is missing in {source_dir}: download it with "
                f"`{command}` or copy the file from {source_file.url} into that folder"
            )
        file_sha256 = _sha256_of_file(source_path)
        if file_sha256 != source_file.sha256:
            raise ValueError(
                f"raw file {source_file.name} in {source_dir} has SHA-256 {file_sha256}, expected "
                f"{source_file.sha256}: download it again with "
                f"`{command}` (pinned file: {source_file.url})"
            )


def download_sources(
    benchmark: Benchmark,
    source_dir: Path,
    *,
    include_draw_source: bool = False,
    timeout_sec: float = defaults.DOWNLOAD_TIMEOUT_SEC,
) -> None:
    """Download the raw files of a benchmark that are missing, then check them all.

    Each file is written to a temporary name in ``source_dir`` and renamed only after its SHA-256 matches, so a
    failed download never writes wrong bytes under the real file name. A file already present with its pinned
    SHA-256 is not downloaded again.

    :param benchmark: Benchmark to download.
    :param source_dir: Folder for the raw files; created when missing.
    :param include_draw_source: Also download the file of the dev and select questions (``DrawSource``).
    :param timeout_sec: Timeout of one download.
    :raises ValueError: A downloaded file has another SHA-256, or ``include_draw_source`` is set for NQ or PopQA.
    """
    # Create the folder, fetch each missing or wrong file to a temporary name, and rename after the hash check.
    source_files = _source_files(benchmark, include_draw_source)
    source_dir.mkdir(parents=True, exist_ok=True)
    for source_file in source_files:
        destination = source_dir / source_file.name
        if destination.is_file() and _sha256_of_file(destination) == source_file.sha256:
            continue
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=f".{source_file.name}.", suffix=".part", dir=source_dir, delete=False
            ) as temporary:
                temporary_path = Path(temporary.name)
                try:
                    with urlopen(source_file.url, timeout=timeout_sec) as response:
                        shutil.copyfileobj(response, temporary)
                except OSError as error:
                    raise OSError(
                        f"could not download {source_file.name} from {source_file.url}: {error}; "
                        "check the network connection and try again"
                    ) from error

            # Check the downloaded hash before the file may take its real name.
            downloaded_sha256 = _sha256_of_file(temporary_path)
            if downloaded_sha256 != source_file.sha256:
                raise ValueError(
                    f"downloaded file {source_file.name} from {source_file.url} has SHA-256 "
                    f"{downloaded_sha256}, expected {source_file.sha256}: nothing was saved; "
                    "check the pinned URL and try again"
                )
            temporary_path.replace(destination)
            temporary_path = None
        finally:
            # A failed download leaves neither the destination nor the temporary file behind.
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    # Check every file once more, so the caller can rely on the whole set.
    verify_sources(benchmark, source_dir, include_draw_source=include_draw_source)


def _source_files(benchmark: Benchmark, include_draw_source: bool) -> tuple[SourceFile, ...]:
    """Return the raw files of a benchmark, with its draw source last when asked.

    :param benchmark: Benchmark whose files are wanted.
    :param include_draw_source: Add the file of the dev and select questions.
    :return: The files in reading order.
    :raises ValueError: ``include_draw_source`` is set for NQ or PopQA, which have no dev or select questions.
    """
    if not include_draw_source:
        return benchmark.files
    draw_source = DrawSource.for_benchmark(benchmark)
    if draw_source is None:
        raise ValueError(
            f"{benchmark.cli_name} has only test questions: prepare it with `--set test`; "
            "dev and select questions exist for musique, 2wiki and hotpotqa"
        )
    return (*benchmark.files, draw_source.file)


def _sha256_of_file(path: Path) -> str:
    """Return the SHA-256 of one file, read in chunks so a large raw file stays out of memory."""
    # Hash in 1 MiB chunks; the largest benchmark file is about 100 MB.
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while True:
            chunk = source.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()
