"""The Decider model: true-minus-false margins, out-of-memory handling, warmup, and the lazy loaders."""

import importlib.util
import sys
import types
from contextlib import contextmanager

import pytest

from skinnyrag.errors import GpuMemoryError
from skinnyrag.server.model import (
    DeciderModel,
    _load_pplx_decider,
    _load_torch,
    _pin_triton_fp_fusion,
    missing_fast_kernels,
)


class _FakeOutOfMemoryError(RuntimeError):
    """Stand-in for torch.cuda.OutOfMemoryError."""


class _FailingLogitsDecider:
    """SDK model stand-in whose every call raises the given error."""

    def __init__(self, error: Exception) -> None:
        """Keep the error to raise."""
        self._error = error

    def logits(self, requests: list[dict]) -> list[dict[str, list[float]]]:
        """Raise the error."""
        raise self._error


class _FakeLogitsDecider:
    """Stand-in for the SDK model: fixed false/true logits per question number, recording every request."""

    def __init__(self, logits_by_number: dict[int, tuple[float, float]]) -> None:
        """Keep the fixed logits; question numbers are the ones of the context request (p1, p2, ...)."""
        self._logits_by_number = logits_by_number
        self.calls: list[list[dict]] = []
        self.warmup_calls = 0

    def warmup(self) -> None:
        """Record one SDK warmup call."""
        self.warmup_calls += 1

    def logits(self, requests: list[dict]) -> list[dict[str, list[float]]]:
        """Return the fixed logits of the asked questions as [false, true] lists, and record the request."""
        self.calls.append([dict(request) for request in requests])
        answers = []
        for request in requests:
            answers.append({key: list(self._logits_by_number[int(key[1:])]) for key in request["questions"]})
        return answers


@contextmanager
def _fake_inference_mode():
    """Do nothing, as a stand-in for torch.inference_mode."""
    yield


def _install_fake_torch(monkeypatch) -> None:
    """Put a fake torch module in sys.modules, so the model path needs no installed torch."""
    fake_torch = types.ModuleType("torch")
    fake_torch.inference_mode = _fake_inference_mode
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        get_device_name=lambda: "Fake GPU",
        OutOfMemoryError=_FakeOutOfMemoryError,
        empty_cache=lambda: fake_torch.empty_cache_calls.append(True),
    )
    fake_torch.empty_cache_calls = []
    monkeypatch.setitem(sys.modules, "torch", fake_torch)


def test_model_scores_are_true_minus_false_in_passage_order(monkeypatch):
    # Bug caught: swapped readout indices (false minus true) inverting the ranking, margins read in
    # question-dict order instead of passage order, or a model call for an empty passage list.
    _install_fake_torch(monkeypatch)
    fake = _FakeLogitsDecider({1: (10.0, 12.5), 2: (5.0, 4.0), 3: (0.0, 0.0)})
    model = DeciderModel(fake)

    assert model.score("q", ["a", "b", "c"]) == [2.5, -1.0, 0.0]
    assert fake.calls[0][0] == {
        "state": "Question: q\n\nPassages:\n[1] a\n\n[2] b\n\n[3] c",
        "questions": {
            "p1": {"type": "noul", "instructions": "Is passage [1] relevant to the question?"},
            "p2": {"type": "noul", "instructions": "Is passage [2] relevant to the question?"},
            "p3": {"type": "noul", "instructions": "Is passage [3] relevant to the question?"},
        },
    }
    assert model.score("q", []) == []
    assert len(fake.calls) == 1


@pytest.mark.parametrize(
    "error",
    [
        _FakeOutOfMemoryError("CUDA out of memory. Tried to allocate 144.00 MiB"),
        RuntimeError("cuBLAS error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`"),
    ],
    ids=["torch", "cublas"],
)
def test_model_turns_gpu_out_of_memory_into_a_retryable_error_and_frees_the_cache(monkeypatch, error):
    # Bug caught: the raw torch or cuBLAS error reaching the handler, which answers 500 and ends the run; or the
    # memory cached by torch kept, so the retry fails the same way.
    _install_fake_torch(monkeypatch)
    model = DeciderModel(_FailingLogitsDecider(error))

    with pytest.raises(GpuMemoryError, match="lower --gpu-memory-utilization"):
        model.score("q", ["a"])
    assert sys.modules["torch"].empty_cache_calls == [True]


def test_model_lets_other_runtime_errors_through(monkeypatch):
    # Bug caught: a real failure reported as a lack of memory, so the client retries it and the message misleads.
    _install_fake_torch(monkeypatch)
    model = DeciderModel(_FailingLogitsDecider(RuntimeError("shape mismatch")))

    with pytest.raises(RuntimeError, match="shape mismatch"):
        model.score("q", ["a"])
    assert sys.modules["torch"].empty_cache_calls == []


def test_warmup_compiles_once_and_scores_a_full_question(monkeypatch):
    # Bug caught: no warmup, so the first real question pays compilation; or a one-passage warmup, so that
    # first question compiles a new shape anyway.
    _install_fake_torch(monkeypatch)
    fake = _FakeLogitsDecider({number: (0.0, 1.0) for number in range(1, 16)})
    DeciderModel(fake).warmup()

    assert fake.warmup_calls == 1
    assert len(fake.calls) == 1
    state = fake.calls[0][0]["state"]
    assert state.startswith("Question: Warmup question?")
    assert "[15] Warmup passage" in state
    assert len(fake.calls[0][0]["questions"]) == 15


@pytest.mark.parametrize(("environment", "expected"), [({}, "1"), ({"TRITON_DEFAULT_FP_FUSION": "0"}, "0")])
def test_triton_fp_fusion_is_pinned_on_unless_the_user_chose(environment, expected):
    # Bug caught: the setting left unset, so Triton 3.10 turns FP fusion off and moves scores without notice;
    # or a value the user set on purpose overwritten.
    _pin_triton_fp_fusion(environment)
    assert environment["TRITON_DEFAULT_FP_FUSION"] == expected


@pytest.mark.parametrize(
    ("installed", "expected"),
    [
        ({"fla", "causal_conv1d"}, []),
        ({"fla"}, ["causal-conv1d"]),
        (set(), ["flash-linear-attention", "causal-conv1d"]),
    ],
)
def test_missing_fast_kernels_looks_up_the_real_module_names(monkeypatch, installed, expected):
    # Bug caught: a wrong module name (the pip name instead of the import name) reports an installed kernel as
    # missing, or a missing causal-conv1d goes unreported and the fast path runs several times slower.
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name in installed else None)
    assert missing_fast_kernels() == expected


def test_missing_torch_loader_names_the_server_extra(monkeypatch):
    # Bug caught: a raw ModuleNotFoundError for torch, which does not tell the user to install the extra.
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match=r"torch.*skinnyrag\[server\]"):
        _load_torch()


def test_missing_sdk_loader_names_the_extra_and_how_to_install_the_sdk(monkeypatch):
    # Bug caught: a raw ModuleNotFoundError for pplx_decider, which does not say that the SDK is not on
    # PyPI and ships in the checkpoint source folder, or that sends users to a pip install of the SDK.
    monkeypatch.setitem(sys.modules, "pplx_decider", None)
    with pytest.raises(ImportError) as error_info:
        _load_pplx_decider(None)
    message = str(error_info.value)
    assert "not on PyPI" in message
    assert "--checkpoint-path" in message
    assert 'pip install "skinnyrag[server]"' in message
