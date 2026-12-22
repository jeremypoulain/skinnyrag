"""The Decider model behind ``skinnyrag serve-decider``: loading the pinned checkpoint, warmup and scoring.

It needs the ``[server]`` extra and a CUDA GPU. torch, transformers and the ``pplx_decider`` SDK are loaded only
when a model is loaded, so the HTTP server and its tests run without them.

A score is the readout logit margin of true minus false, for one yes-or-no question per passage, all inside one
numbered state (:func:`skinnyrag.decider_request.context_decision_request`).
"""

import importlib
import importlib.util
import logging
import os
import sys
import time
from collections.abc import Mapping, MutableMapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Protocol

from skinnyrag import defaults
from skinnyrag.decider_request import context_decision_request
from skinnyrag.errors import GpuMemoryError

__all__ = [
    "GPU_MEMORY_MESSAGE",
    "DeciderModel",
    "context_scores",
    "load_decider_model",
    "missing_fast_kernels",
]

logger = logging.getLogger(__name__)

# The two readout options of a yes-or-no question, in checkpoint order: false first, true second.
_FALSE_INDEX = 0
_TRUE_INDEX = 1
# cuBLAS allocates outside of torch. When that fails, torch raises a plain RuntimeError with this status in its text.
_CUBLAS_MEMORY_STATUS = "CUBLAS_STATUS_ALLOC_FAILED"
GPU_MEMORY_MESSAGE = (
    "the GPU ran out of memory while scoring: the client retries; if it keeps failing, give the Decider more "
    "GPU memory, for example start vLLM with a lower --gpu-memory-utilization (see docs/serving.md)"
)


def _load_torch() -> Any:
    """Load torch lazily, naming the extra to install when it is missing.

    :return: The torch module.
    :raises ImportError: torch is not installed.
    """
    # Imported by name, so mypy does not need the optional package to check this module.
    try:
        return importlib.import_module("torch")
    except ImportError as error:
        raise ImportError(
            'the Decider server needs torch: install the server extra with `pip install "skinnyrag[server]"`'
        ) from error


def _load_transformers() -> Any:
    """Load transformers lazily, naming the extra to install when it is missing.

    The SDK itself imports transformers. Loading it here first turns a missing package into an error that
    names the extra, instead of a raw import error from inside the SDK.

    :return: The transformers module.
    :raises ImportError: transformers is not installed.
    """
    try:
        return importlib.import_module("transformers")
    except ImportError as error:
        raise ImportError(
            'the Decider server needs transformers: install the server extra with `pip install "skinnyrag[server]"`'
        ) from error


def _load_pplx_decider(checkpoint_path: Path | None) -> Any:
    """Load the Decider SDK lazily, naming the extra and the SDK install step when it is missing.

    The SDK is not on PyPI. It ships in the ``source`` folder of the checkpoint: when a checkpoint path is
    given and holds that folder, it is put on ``sys.path``, as the benchmark server does.

    :param checkpoint_path: Local checkpoint folder, or ``None`` when the SDK is already installed.
    :return: The ``pplx_decider`` module.
    :raises ImportError: The SDK is not installed and the checkpoint path holds no ``source`` folder.
    """
    # Put the SDK source of this checkpoint first on the path, when the folder is there.
    try:
        if checkpoint_path is not None:
            source_text = str(checkpoint_path / "source" / "src")
            if Path(source_text).is_dir() and source_text not in sys.path:
                sys.path.insert(0, source_text)
        return importlib.import_module("pplx_decider")
    except ImportError as error:
        raise ImportError(
            "the Decider server needs the pplx_decider SDK: it is not on PyPI and ships in the source folder "
            "of the checkpoint; download the checkpoint and start the server with --checkpoint-path <folder>, "
            'and install the server extra with `pip install "skinnyrag[server]"` (see docs/serving.md)'
        ) from error


def missing_fast_kernels() -> list[str]:
    """Return the GPU kernel packages of the fast path that are not installed, by install name.

    Without them the fast path still runs, but slowly: transformers falls back to a PyTorch loop for the
    causal convolution, and the SDK needs flash-linear-attention for the gated delta rule. In the benchmark runs
    both kernels were installed; the fast path then scored 15 passages in about 240 ms on an RTX 4090.

    :return: Install names of the missing packages, empty when both are installed.
    """
    # Module name to look for, then the name to give to pip.
    kernel_packages = (("fla", "flash-linear-attention"), ("causal_conv1d", "causal-conv1d"))
    return [
        install_name for module_name, install_name in kernel_packages if importlib.util.find_spec(module_name) is None
    ]


def _inference_mode() -> AbstractContextManager[object]:
    """Return the torch no-gradient context for one model call."""
    result: AbstractContextManager[object] = _load_torch().inference_mode()
    return result


class _LogitsDecider(Protocol):
    """The part of the SDK model that scoring uses: raw readout logits per question."""

    def logits(self, requests: Sequence[Mapping[str, object]]) -> Sequence[Mapping[str, Sequence[float]]]:
        """Return the raw readout logits of every question, options in checkpoint order."""
        ...


def context_scores(decider: _LogitsDecider, query: str, passages: Sequence[str]) -> list[float]:
    """Score every passage inside one numbered state, one question each.

    :param decider: Loaded SDK model with a ``logits`` method.
    :param query: Question text.
    :param passages: Passages in the order the state must list them.
    :return: One true-minus-false logit margin per passage, in input order.
    """
    # No passage means no model call, as in the benchmark server.
    if not passages:
        return []

    # Send the whole list as one context request, under torch.inference_mode().
    request = context_decision_request(query, passages)
    with _inference_mode():
        logits = decider.logits([request])[0]
    return [
        float(logits[f"p{number}"][_TRUE_INDEX] - logits[f"p{number}"][_FALSE_INDEX])
        for number in range(1, len(passages) + 1)
    ]


class DeciderModel:
    """The loaded Decider checkpoint behind the :class:`DeciderScorer` protocol."""

    def __init__(self, decider: _LogitsDecider, *, device_name: str = "unknown") -> None:
        """Keep the loaded SDK model and the name of its GPU.

        :param decider: Loaded SDK model with a ``logits`` method.
        :param device_name: Name of the CUDA device, reported in ``/health``.
        """
        self._decider = decider
        self.device_name = device_name

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Return one true-minus-false margin per passage, in input order.

        :param query: Question text.
        :param passages: Passages in pool order.
        :return: One score per passage, in input order.
        :raises GpuMemoryError: The GPU ran out of memory. The memory cached by torch is freed first, so a
            retry can succeed when another process on the card has gone back below its peak.
        """
        torch_module = _load_torch()
        try:
            return context_scores(self._decider, query, passages)
        except RuntimeError as error:
            # torch's OutOfMemoryError is a RuntimeError too. Any other RuntimeError is a real failure.
            is_torch_memory_error = isinstance(error, torch_module.cuda.OutOfMemoryError)
            if not is_torch_memory_error and _CUBLAS_MEMORY_STATUS not in str(error):
                raise

            torch_module.cuda.empty_cache()
            raise GpuMemoryError(GPU_MEMORY_MESSAGE) from error

    def warmup(self) -> None:
        """Compile the fast path once, then score one full question through the real context path.

        The warmup question has the full 15 passages of a real question, at a realistic length, so the first
        scored question pays no compilation and compiles no new shape.
        """
        # The SDK warmup compiles the fast path buckets when the model provides it.
        sdk_warmup = getattr(self._decider, "warmup", None)
        if callable(sdk_warmup):
            sdk_warmup()

        # Score one full question through the same context path as a real request.
        warmup_passages = [
            "Warmup passage with a realistic length for a first scored question."
            for _passage_number in range(defaults.DECIDER_INPUTS)
        ]
        self.score("Warmup question?", warmup_passages)


def _pin_triton_fp_fusion(environment: MutableMapping[str, str]) -> None:
    """Keep Triton's FP fusion on, as in the benchmark runs, unless the user already chose a value.

    FP fusion merges a multiply and an add into one rounding step in the Triton kernels of the fast path.
    Triton 3.9 turns it on when ``TRITON_DEFAULT_FP_FUSION`` is unset, and warns that 3.10 will turn it off.
    Setting it here keeps the scores of a later Triton the same as the ones checked against the benchmark runs.

    :param environment: The process environment (``os.environ``), changed in place before torch is loaded.
    """
    variable = "TRITON_DEFAULT_FP_FUSION"
    environment.setdefault(variable, "1")


def load_decider_model(
    checkpoint_path: Path | None,
    *,
    revision: str = defaults.DECIDER_REVISION,
    fast: bool = defaults.DECIDER_FAST,
    fp8: bool = False,
) -> DeciderModel:
    """Load the pinned Decider checkpoint in isolated mode, warm it up, and return it.

    :param checkpoint_path: Local checkpoint folder, or ``None`` to load the model from Hugging Face at
        ``revision``.
    :param revision: Checkpoint revision to load and to report in ``/health``.
    :param fast: Use the packed fast path. ``False`` uses the reference path.
    :param fp8: Use FP8 matmuls in the fast path. Off by default: it needs an Ada or newer GPU.
    :return: The warmed-up model, ready to score.
    :raises ImportError: torch, transformers, or the SDK is missing; the message names the extra to install.
    :raises ValueError: The revision is empty, the checkpoint path is not a folder, or FP8 is asked for
        without the fast path.
    """
    # Refuse settings that cannot give the checkpoint the client checks before any package is loaded.
    if not revision.strip():
        raise ValueError("the Decider revision is empty: give the pinned revision to load and report in /health")
    if checkpoint_path is not None and not checkpoint_path.is_dir():
        raise ValueError(
            f"checkpoint path {checkpoint_path} is not a folder: give a local Decider checkpoint folder, "
            "or omit --checkpoint-path to load the pinned revision from Hugging Face"
        )
    if fp8 and not fast:
        raise ValueError(
            "FP8 needs the fast path: start the server without --no-fast, or without --fp8 to use the reference path"
        )

    # The fast path without its kernels is several times slower: say so before the long load starts.
    missing_kernels = missing_fast_kernels() if fast else []
    if missing_kernels:
        logger.warning(
            "the Decider fast path will be slow: %s not installed; see docs/serving.md to install the kernels",
            ", ".join(missing_kernels),
        )

    # Pin the Triton setting that can change scores, then load the three optional packages in this order.
    _pin_triton_fp_fusion(os.environ)
    torch_module = _load_torch()
    _load_transformers()
    sdk = _load_pplx_decider(checkpoint_path)

    # Load the checkpoint: a local folder when given, else the model id at the pinned revision.
    fast_option = sdk.FastOptions(fp8=True) if fp8 else fast
    source: Path | str = checkpoint_path if checkpoint_path is not None else defaults.DECIDER_MODEL_ID
    decider = sdk.Decider.from_pretrained(
        source,
        device="cuda",
        mode=defaults.DECIDER_MODE,
        fast=fast_option,
        locate=False,
        revision=revision,
    )
    device_name = str(torch_module.cuda.get_device_name()) if torch_module.cuda.is_available() else "cuda"
    model = DeciderModel(decider, device_name=device_name)

    # Warm the model up now, so no scored question pays for compilation.
    warmup_started = time.perf_counter()
    model.warmup()
    logger.info("Decider warmup done in %.0f ms", (time.perf_counter() - warmup_started) * 1000)
    return model
