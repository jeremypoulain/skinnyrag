"""Shared helpers of the CLI tests: the toy index, the endpoint options and the two-question file."""

import json

from fakes import FakeDeciderServer, FakeEmbeddingServer, write_six_passage_index

DIMENSION = 8
QUESTIONS = [
    {"query_id": "q1", "question": "Tell me about topic 2 cats", "split": "dev"},
    {"query_id": "q2", "question": "Tell me about topic 4 cats", "split": "dev"},
]


def build_index(tmp_path, embedding_server: FakeEmbeddingServer) -> str:
    """Build a six-passage toy index whose vectors match the fake embedding server."""
    index_dir = tmp_path / "index"
    write_six_passage_index(index_dir, embedding_server, dimension=DIMENSION, route="vllm")
    return str(index_dir)


def endpoint_args(embedding_server: FakeEmbeddingServer, decider_server: FakeDeciderServer) -> list[str]:
    """Endpoint arguments for a local fake vLLM URL and decider URL."""
    return [
        "--embedder",
        embedding_server.base_url,
        "--embedder-dimension",
        str(DIMENSION),
        "--decider",
        decider_server.base_url,
    ]


def write_questions(tmp_path) -> str:
    """Write the two-question file used by the run tests."""
    path = tmp_path / "questions.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in QUESTIONS))
    return str(path)
