"""GPU test of the Decider server: a real load of the pinned checkpoint, skipped without CUDA."""

import json
import threading
from urllib.request import Request, urlopen

import pytest

from skinnyrag import defaults
from skinnyrag.server.decider import build_server, health_payload
from skinnyrag.server.model import load_decider_model

pytestmark = pytest.mark.gpu


def _require_cuda():
    """Return torch when a CUDA GPU is usable, and skip the test otherwise (no server extra, or no GPU)."""
    try:
        import torch
    except ImportError:
        pytest.skip('the [server] extra is not installed: install it with `pip install "skinnyrag[server]"`')
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU available")
    return torch


def test_real_model_serves_health_and_scores_one_context():
    # Bug caught: a load that reports the pinned identity but scores with the reference shape, the wrong
    # revision on disk, or margins in the wrong order on the real GPU path.
    _require_cuda()
    model = load_decider_model(None, revision=defaults.DECIDER_REVISION, fast=True)
    server = build_server(
        "127.0.0.1",
        0,
        model,
        health_payload(revision=defaults.DECIDER_REVISION, fast=True, fp8=False, device=model.device_name),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        base_url = f"http://{host}:{port}"
        with urlopen(f"{base_url}/health", timeout=30) as reply:
            health = json.loads(reply.read().decode("utf-8"))
        payload = json.dumps(
            {"query": "Who wrote it?", "passages": ["A passage about the author.", "A passage about cooking."]}
        ).encode("utf-8")
        request = Request(base_url + "/score", data=payload, headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=120) as reply:
            body = json.loads(reply.read().decode("utf-8"))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert health["model_id"] == defaults.DECIDER_MODEL_ID
    assert health["revision"] == defaults.DECIDER_REVISION
    assert health["mode"] == defaults.DECIDER_MODE
    assert health["context"] is True
    assert health["fast"] is True
    assert len(body["scores"]) == 2
    assert all(isinstance(score, float) for score in body["scores"])
    assert body["elapsed_ms"] >= 0
