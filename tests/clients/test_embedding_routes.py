"""Embedding routes: the payload of each route, the answer parsers, and route names."""

import numpy as np
import pytest

from skinnyrag import defaults
from skinnyrag.clients.embedding_routes import EmbeddingRoute, build_payload, parse_vectors


@pytest.mark.parametrize(
    ("route", "role", "expected"),
    [
        (
            EmbeddingRoute.VLLM,
            "query",
            {
                "model": "test-model",
                "input_type": "query",
                "inputs": [{"content": [{"type": "text", "text": "alpha"}]}],
                "embedding_types": ["float"],
                "truncate": "NONE",
            },
        ),
        (
            EmbeddingRoute.VLLM,
            "passage",
            {
                "model": "test-model",
                "input_type": "document",
                "inputs": [{"content": [{"type": "text", "text": "alpha"}]}],
                "embedding_types": ["float"],
                "truncate": "NONE",
            },
        ),
        (
            EmbeddingRoute.NIM,
            "passage",
            {
                "model": "test-model",
                "input": ["alpha"],
                "input_type": "passage",
                "encoding_format": "float",
                "dimensions": defaults.EMBEDDING_DIMENSION,
            },
        ),
        (
            EmbeddingRoute.DEEPINFRA,
            "query",
            {"model": "test-model", "input": ["query: alpha"], "encoding_format": "float"},
        ),
        (
            EmbeddingRoute.DEEPINFRA,
            "passage",
            {"model": "test-model", "input": ["passage: alpha"], "encoding_format": "float"},
        ),
        (
            EmbeddingRoute.OPENROUTER,
            "query",
            {
                "model": "test-model",
                "input": ["alpha"],
                "input_type": "query",
                "encoding_format": "float",
                "provider": {"order": ["nvidia"], "allow_fallbacks": False},
            },
        ),
    ],
)
def testbuild_payload_matches_the_benchmark_shape_per_route(route, role, expected):
    # Bug caught: a swapped input_type, a missing DeepInfra prefix, or an unpinned OpenRouter provider.
    assert build_payload(route, "test-model", ["alpha"], role) == expected


@pytest.mark.parametrize("route", [EmbeddingRoute.OPENCODE_GO, EmbeddingRoute.OPENAI_COMPATIBLE])
def test_other_model_routes_put_the_instruction_in_front_of_every_text(route):
    # Bug caught: the instruction sent after the text, as a separate field the server ignores, or on one text only.
    payload = build_payload(route, "test-model", ["alpha", "beta"], "query", "Instruct: find\nQuery:")
    expected_input = ["Instruct: find\nQuery:alpha", "Instruct: find\nQuery:beta"]
    assert payload == {"model": "test-model", "input": expected_input, "encoding_format": "float"}


# --- Response parsing. ---


def testparse_vectors_orders_data_rows_by_index_not_arrival():
    # Bug caught: trusting the order rows arrive in when the server returns them shuffled.
    response = {
        "data": [
            {"index": 1, "embedding": [0.0, 1.0]},
            {"index": 0, "embedding": [1.0, 0.0]},
        ]
    }
    vectors = parse_vectors(EmbeddingRoute.NIM, response, expected_count=2, dimension=2)
    assert vectors.tolist() == [[1.0, 0.0], [0.0, 1.0]]


def testparse_vectors_reads_the_vllm_float_list():
    # Bug caught: reading data[*] on the vLLM route, which answers embeddings.float instead.
    response = {"embeddings": {"float": [[1.0, 0.0], [0.0, 1.0]]}}
    vectors = parse_vectors(EmbeddingRoute.VLLM, response, expected_count=2, dimension=2)
    assert vectors.tolist() == [[1.0, 0.0], [0.0, 1.0]]
    assert vectors.dtype == np.float32


@pytest.mark.parametrize(
    ("route", "response", "expected_count"),
    [
        (EmbeddingRoute.NIM, {"data": [{"index": 0, "embedding": [1.0, 0.0]}]}, 2),
        (
            EmbeddingRoute.NIM,
            {"data": [{"index": 0, "embedding": [1.0, 0.0]}, {"index": 0, "embedding": [0.0, 1.0]}]},
            2,
        ),
        (EmbeddingRoute.VLLM, {"embeddings": {"float": [[1.0, 0.0]]}}, 2),
    ],
)
def testparse_vectors_refuses_a_wrong_count_or_duplicate_index(route, response, expected_count):
    # Bug caught: silently misaligning vectors with texts when the server answer is short or duplicated.
    with pytest.raises(TypeError):
        parse_vectors(route, response, expected_count=expected_count, dimension=2)


@pytest.mark.parametrize(
    ("embedding", "pattern"),
    [
        ([1.0, 0.0, 0.0], "shape"),
        ([float("nan"), 0.0], "NaN"),
    ],
)
def testparse_vectors_refuses_the_wrong_dimension_or_a_bad_value(embedding, pattern):
    # Bug caught: accepting a shorter vector (or a NaN) into the index, where it ruins every search.
    with pytest.raises(ValueError, match=pattern):
        parse_vectors(
            EmbeddingRoute.NIM,
            {"data": [{"index": 0, "embedding": embedding}]},
            expected_count=1,
            dimension=2,
        )


@pytest.mark.parametrize("dimension", [2, defaults.EMBEDDING_DIMENSION])
def test_parse_vectors_scales_other_model_vectors_to_unit_length(dimension):
    # Bug caught: raw vectors of a server that does not normalise stored as they are, so the inner product of the
    # index is no longer the cosine; or a 4096-d Qwen3 vector refused by the benchmark unit-norm check.
    raw = [3.0, 4.0] + [0.0] * (dimension - 2)
    vectors = parse_vectors(EmbeddingRoute.OPENCODE_GO, {"data": [{"index": 0, "embedding": raw}]}, 1, dimension)
    assert np.allclose(vectors[0, :2], [0.6, 0.8])
    with pytest.raises(ValueError, match="length 0"):
        parse_vectors(
            EmbeddingRoute.OPENAI_COMPATIBLE, {"data": [{"index": 0, "embedding": [0.0] * dimension}]}, 1, dimension
        )


def testparse_vectors_checks_unit_norm_only_at_the_benchmark_dimension():
    # Bug caught: applying the unit-norm rule to experiment dimensions (or dropping it at 4096 dimensions).
    benchmark_row = [2.0] + [0.0] * (defaults.EMBEDDING_DIMENSION - 1)
    with pytest.raises(ValueError, match="unit norm"):
        parse_vectors(
            EmbeddingRoute.NIM,
            {"data": [{"index": 0, "embedding": benchmark_row}]},
            expected_count=1,
            dimension=defaults.EMBEDDING_DIMENSION,
        )
    small = parse_vectors(
        EmbeddingRoute.NIM,
        {"data": [{"index": 0, "embedding": [2.0, 0.0]}]},
        expected_count=1,
        dimension=2,
    )
    assert small.tolist() == [[2.0, 0.0]]


# --- Cache namespaces, pinned byte for byte against the benchmark computation. ---


def test_route_from_name_is_case_insensitive_and_lists_the_names_on_error():
    # Bug caught: rejecting "NIM" from a CLI user, or an error that does not say the valid names.
    assert EmbeddingRoute.from_name("NIM") is EmbeddingRoute.NIM
    with pytest.raises(ValueError, match=r"vllm.*nim.*deepinfra.*openrouter"):
        EmbeddingRoute.from_name("cohere")


# --- Client against the fake servers. ---
