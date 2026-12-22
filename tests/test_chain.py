"""SkinnyRAG chain: exact pool and ranking on controlled vectors, search/search_many equivalence, traces."""

import numpy as np
import pytest

from fakes import (
    FakeChatServer,
    FakeDecider,
    FakeDeciderServer,
    FakeEmbedder,
    FakeEmbeddingServer,
    FakeGenerator,
    FakeStore,
    write_six_passage_index,
)
from skinnyrag import defaults
from skinnyrag.chain import ChainSettings, SkinnyRAG
from skinnyrag.clients.cache import CacheSettings
from skinnyrag.clients.decider import DeciderClient, DeciderSettings
from skinnyrag.clients.embedding_routes import EmbeddingRoute
from skinnyrag.clients.embeddings import EmbedderSettings, EmbeddingClient
from skinnyrag.clients.generation import ChatClient, GeneratorSettings
from skinnyrag.clients.transport import HttpSettings, JsonHttpClient, RetryPolicy
from skinnyrag.errors import ConfigurationError
from skinnyrag.retrieval.store import IndexManifest, MilvusStore
from skinnyrag.types import Passage

DIMENSION = 4
TEXTS = {
    "p01": "Alpha story about cats",
    "p02": "Beta story about dogs",
    "p03": "Gamma story about birds",
    "p04": "Delta story about fish",
    "p05": "Epsilon story about horses",
    "p06": "Zeta story about goats",
}
VECTORS = {
    "p01": [1.0, 0.0, 0.0, 0.0],
    "p02": [0.8, 0.6, 0.0, 0.0],
    "p03": [0.6, 0.8, 0.0, 0.0],
    "p04": [0.0, 0.0, 1.0, 0.0],
    "p05": [0.0, 0.0, 0.0, 1.0],
    "p06": [0.0, 0.0, 0.6, 0.8],
}
QUESTION_ONE = "Which animal story mentions cats?"
QUESTION_TWO = "Which story mentions fish?"


def _passage(passage_id: str) -> Passage:
    """Build one toy passage with a fixed span."""
    return Passage(
        passage_id=passage_id,
        text=TEXTS[passage_id],
        source_id="toy.md",
        source_version="1",
        start=0,
        end=len(TEXTS[passage_id]),
    )


def _toy_rag() -> tuple[SkinnyRAG, FakeStore, FakeEmbedder, FakeDecider]:
    """Build a chain on controlled vectors, where every ranking below is computable by hand."""
    # Question and requery vectors, keyed by the exact texts the chain will embed.
    vectors_by_text: dict[str, np.ndarray] = {
        QUESTION_ONE: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        QUESTION_TWO: np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        # Question one, seeds p01/p02/p03 in dense order.
        f"{QUESTION_ONE}\n{TEXTS['p01']}": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        f"{QUESTION_ONE}\n{TEXTS['p02']}": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        f"{QUESTION_ONE}\n{TEXTS['p03']}": np.array([0.0, 0.0, 0.6, 0.8], dtype=np.float32),
        # Question two, seeds p04/p06/p01 in dense order.
        f"{QUESTION_TWO}\n{TEXTS['p04']}": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        f"{QUESTION_TWO}\n{TEXTS['p06']}": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        f"{QUESTION_TWO}\n{TEXTS['p01']}": np.array([0.6, 0.8, 0.0, 0.0], dtype=np.float32),
    }

    # Build the embedder and the store holding the six toy passages with their vectors.
    embedder = FakeEmbedder(DIMENSION, vectors_by_text=vectors_by_text, has_cache=True)
    store = FakeStore(DIMENSION)
    for passage_id, _text in TEXTS.items():
        store.add(_passage(passage_id), np.array(VECTORS[passage_id], dtype=np.float32))
    # p04 wins, p01/p02 tie (passage_id breaks it), then p05, p03, p06.
    decider = FakeDecider(
        score_by_text={
            TEXTS["p04"]: 10.0,
            TEXTS["p01"]: 5.0,
            TEXTS["p02"]: 5.0,
            TEXTS["p05"]: 3.0,
            TEXTS["p03"]: 2.0,
            TEXTS["p06"]: 1.0,
        }
    )
    return SkinnyRAG(store, embedder, decider), store, embedder, decider


def test_search_pool_and_hits_match_the_hand_computed_merge():
    # Bug caught: a wrong seed choice, interleave order, or Decider tie-break changing the top 5.
    # Question one dense order is p01,p02,p03,p04,p05,p06; its pool (hand-computed in the
    # fixture vectors) is p01,p04,p02,p05,p03,p06 before the Decider reorders the head.
    rag, _store, _embedder, _decider = _toy_rag()
    result = rag.search(QUESTION_ONE, top_k=5)
    assert [hit.passage.passage_id for hit in result.hits] == ["p04", "p01", "p02", "p05", "p03"]
    assert [hit.scored_by for hit in result.hits] == ["decider"] * 5
    assert result.pool_ids == ("p04", "p01", "p02", "p05", "p03", "p06")
    assert result.timings is None


def test_search_many_matches_search_question_by_question():
    # Bug caught: bulk stages (batched embeds, chunked searches, one passage read per chunk)
    # diverging from the per-question path in any ranking.
    rag, _store, _embedder, _decider = _toy_rag()
    bulk = rag.search_many([QUESTION_ONE, QUESTION_TWO], top_k=5)
    singles = [rag.search(QUESTION_ONE, top_k=5), rag.search(QUESTION_TWO, top_k=5)]
    assert [[hit.passage.passage_id for hit in result.hits] for result in bulk] == [
        [hit.passage.passage_id for hit in result.hits] for result in singles
    ]
    assert [result.pool_ids for result in bulk] == [result.pool_ids for result in singles]

    # The bulk path also lands on the hand-computed second pool: dense p04,p06,p01,p02,p03,p05
    # merged with its three seed searches gives p04,p01,p06,p05,p03,p02 before the Decider.
    assert bulk[1].pool_ids == ("p04", "p01", "p02", "p05", "p03", "p06")


def test_search_reads_passages_twice_and_the_bulk_chunk_reads_twice_per_chunk():
    # Bug caught: one passage read per question in bulk mode (the chunking bug the bulk path exists to avoid).
    rag, store, _embedder, _decider = _toy_rag()
    rag.search(QUESTION_ONE, top_k=5)
    assert len(store.passage_calls) == 2
    store.passage_calls.clear()
    rag.search_many([QUESTION_ONE, QUESTION_TWO], top_k=5, chunk_size=10)
    assert len(store.passage_calls) == 2


def test_ranked_pool_extends_past_the_scored_head_in_pool_order():
    # Bug caught: zipping the whole pool with the shorter score list, losing the pool tail.
    _rag, store, embedder, decider = _toy_rag()
    rag = SkinnyRAG(store, embedder, decider, settings=ChainSettings(decider_inputs=2))
    result = rag.search(QUESTION_ONE, top_k=5)

    # Only p01/p04 are scored (10 beats 5); the rest of the pool keeps its pool order.
    assert [hit.scored_by for hit in result.hits] == ["decider", "decider", "dense", "dense", "dense"]
    assert [hit.passage.passage_id for hit in result.hits] == ["p04", "p01", "p02", "p05", "p03"]
    assert result.pool_ids == ("p04", "p01", "p02", "p05", "p03", "p06")


def test_trace_records_every_stage_and_no_generation():
    # Bug caught: a stage timer never marked (zero where work happened) or timings without trace.
    rag, _store, _embedder, _decider = _toy_rag()
    traced = rag.search(QUESTION_ONE, top_k=5, trace=True)
    assert traced.timings is not None
    assert traced.timings.generate is None
    assert traced.timings.total >= traced.timings.decider >= 0.0
    assert traced.timings.embed_query >= 0.0
    assert traced.timings.mdr_search >= 0.0


@pytest.mark.parametrize(
    ("question", "top_k", "pattern"),
    [
        ("  ", 5, "non-empty"),
        (QUESTION_ONE, 0, "top_k"),
        (QUESTION_ONE, 51, "top_k"),
    ],
)
def test_search_rejects_an_empty_question_and_a_top_k_outside_the_pool(question, top_k, pattern):
    # Bug caught: embedding an empty question, or returning hits past the end of the pool.
    rag, _store, _embedder, _decider = _toy_rag()
    with pytest.raises(ValueError, match=pattern):
        rag.search(question, top_k=top_k)


def test_answer_without_a_generator_raises_configuration_error():
    # Bug caught: an answer silently returning retrieval results as if generation had run.
    rag, _store, _embedder, _decider = _toy_rag()
    with pytest.raises(ConfigurationError, match="generator"):
        rag.answer(QUESTION_ONE)


def test_answer_generates_from_the_top_passages():
    # Bug caught: the generator getting the wrong passages, or the Answer dropping text, provider, model or flags.
    _rag, store, embedder, decider = _toy_rag()
    generator = FakeGenerator(text="Cats.")
    rag = SkinnyRAG(store, embedder, decider, generator=generator)
    answer = rag.answer(QUESTION_ONE)

    # The generator received the ranked passages, and the Answer wraps its output and the shown passages.
    assert answer.text == "Cats."
    assert answer.provider == "openrouter"
    assert answer.model == "test-model"
    assert answer.truncated is False
    assert answer.timings is None
    assert len(generator.calls) == 1
    question, passages = generator.calls[0]
    assert question == QUESTION_ONE
    assert [hit.passage.passage_id for hit in answer.hits] == [passage.passage_id for passage in passages]


def test_answer_citations_name_the_hits_the_generator_cited():
    # Bug caught: cited positions mapped to the wrong hits (off by one, or by passage list instead of rank), so a
    # user shows the wrong source for a claim.
    _rag, store, embedder, decider = _toy_rag()
    generator = FakeGenerator(text="Cats [2] and more [1].", cited_passages=(1, 0), citation_error=False)
    answer = SkinnyRAG(store, embedder, decider, generator=generator).answer(QUESTION_ONE)

    assert answer.citations == (answer.hits[1], answer.hits[0])
    assert answer.citation_error is False
    assert answer.abstained is False


def test_a_chain_built_around_a_chat_client_uses_its_prompt_and_passages_and_build_context_accepts_zero(
    monkeypatch,
):
    # Bug caught: a chain built with __init__ ignoring the client's settings, so build_context shows rag_v1 over
    # 10 passages while the client sends reader_v1 over 2; or passages=0 read as "not given" (10 passages).
    monkeypatch.setenv(defaults.OPENROUTER_KEY_VARIABLE, "test-key")
    rag, store, embedder, decider = _toy_rag()
    settings = GeneratorSettings(provider="openrouter", model="m", prompt_version="reader_v1", passages=2)
    with ChatClient(settings) as client:
        rag = SkinnyRAG(store, embedder, decider, generator=client)
        context = rag.build_context(QUESTION_ONE)
        closed_book = rag.build_context(QUESTION_ONE, passages=0)
    assert (context.prompt_version, len(context.hits)) == ("reader_v1", 2)
    assert context.messages[0][1].startswith("Passages:\n[1] ")
    assert closed_book.hits == ()
    assert closed_book.messages[0][1].startswith(f"Question: {QUESTION_ONE}")


@pytest.mark.parametrize(("min_score", "calls"), [(None, 1), (100.0, 0)])
def test_a_generator_of_your_own_sets_its_passages_prompt_and_min_score(min_score, calls):
    # Bug caught: the chain reading these options only from a ChatClient, so a custom generator always gets 10
    # passages and rag_v1, and its min_score never makes the chain abstain without a call.
    _rag, store, embedder, decider = _toy_rag()
    generator = FakeGenerator(text="Cats.")
    generator.passages = 2
    generator.prompt_version = "reader_v1"
    generator.min_score = min_score
    rag = SkinnyRAG(store, embedder, decider, generator=generator)
    answer = rag.answer(QUESTION_ONE)
    context = rag.build_context(QUESTION_ONE)

    assert len(generator.calls) == calls
    assert len(answer.hits) == 2
    assert answer.abstained is (calls == 0)
    assert (context.prompt_version, len(context.hits)) == ("reader_v1", 2)


def test_answer_trace_adds_the_generate_stage_timing():
    # Bug caught: the generate stage never timed, so trace runs report no generation cost.
    _rag, store, embedder, decider = _toy_rag()
    rag = SkinnyRAG(store, embedder, decider, generator=FakeGenerator())
    answer = rag.answer(QUESTION_ONE, trace=True)
    assert answer.timings is not None
    assert answer.timings.generate is not None
    assert answer.timings.generate >= 0.0
    assert answer.timings.total >= answer.timings.generate


def test_embed_ahead_fills_without_calling_the_decider():
    # Bug caught: embed_ahead calling the Decider (the phase split exists so it does not), or
    # miscounting the requery texts it was supposed to warm.
    rag, _store, _embedder, decider = _toy_rag()
    report = rag.embed_ahead([QUESTION_ONE, QUESTION_TWO])
    assert report.questions == 2
    assert report.texts == 8
    assert report.requests == 2
    assert report.cache_hits == 0
    assert decider.calls == []


def test_embed_ahead_refuses_an_embedder_without_a_cache():
    # Bug caught: an embed-ahead run that warms nothing, so the later cache-only run still misses.
    _rag, _store, embedder, decider = _toy_rag()
    embedder.has_cache = False
    rag = SkinnyRAG(_store, embedder, decider)
    with pytest.raises(ConfigurationError, match="cache"):
        rag.embed_ahead([QUESTION_ONE])


def test_init_refuses_mismatched_embedder_dimensions():
    # Bug caught: searching an index with vectors of another model's length.
    _rag, store, _embedder, decider = _toy_rag()
    other = FakeEmbedder(8)
    with pytest.raises(ValueError, match="dimension"):
        SkinnyRAG(store, other, decider)


def test_open_closes_its_clients_when_an_unexpected_error_stops_it(tmp_path, monkeypatch):
    # Bug caught: open() cleaning up only after the errors it expects, so an error from pymilvus
    # (here a RuntimeError) leaves the embedding and Decider clients open.
    closed: list[str] = []
    monkeypatch.setattr(EmbeddingClient, "close", lambda client: closed.append("embedder"))
    monkeypatch.setattr(DeciderClient, "close", lambda client: closed.append("decider"))
    monkeypatch.setattr(MilvusStore, "open", classmethod(_raise_runtime_error))
    with pytest.raises(RuntimeError, match="pymilvus"):
        SkinnyRAG.open(
            tmp_path / "index",
            embedder=EmbedderSettings(route=EmbeddingRoute.VLLM, base_url="http://127.0.0.1:1/v1"),
            decider="http://127.0.0.1:1",
        )
    assert sorted(closed) == ["decider", "embedder"]


def _raise_runtime_error(cls: type, index_dir: object) -> None:
    """Stand in for MilvusStore.open and fail the way an unexpected pymilvus error would."""
    raise RuntimeError("unexpected pymilvus failure")


def _open_settings(tmp_path, embedding_server, decider_server, dimension):
    """Embedder and Decider settings bound to the fake servers, with caches in tmp_path."""
    embedder = EmbedderSettings(
        route=EmbeddingRoute.NIM,
        base_url=embedding_server.base_url,
        dimension=dimension,
        api_key_variable="",
        cache=CacheSettings(tmp_path / "embeddings.sqlite3"),
    )
    decider = DeciderSettings(base_url=decider_server.base_url, cache=CacheSettings(tmp_path / "scores.sqlite3"))
    return embedder, decider


@pytest.mark.integration
def test_build_context_shows_exactly_what_answer_sends_and_min_score_equal_answers(tmp_path, monkeypatch):
    # Bug caught: --show-context showing other messages than the paid call, or a score equal to min_score treated
    # as below it (the threshold is "abstain when below").
    index_dir = tmp_path / "index"
    dimension = 8
    question = "Tell me about topic 2 cats"
    with (
        FakeEmbeddingServer(dimension=dimension) as embedding_server,
        FakeDeciderServer() as decider_server,
        FakeChatServer() as chat_server,
    ):
        write_six_passage_index(index_dir, embedding_server, dimension)
        embedder, decider = _open_settings(tmp_path, embedding_server, decider_server, dimension)
        with SkinnyRAG.open(index_dir, embedder=embedder, decider=decider) as rag:
            context = rag.build_context(question)
        top_score = max(hit.score for hit in context.hits if hit.scored_by == "decider")

        generator = GeneratorSettings(
            provider="openai_compatible", model="test-model", base_url=chat_server.base_url, min_score=top_score
        )
        with SkinnyRAG.open(index_dir, embedder=embedder, decider=decider, generator=generator) as rag:
            answer = rag.answer(question)

    sent = [(message["role"], message["content"]) for message in chat_server.requests[0]["messages"]]
    assert sent == list(context.messages)
    assert answer.top_score == top_score
    assert answer.abstained is False


@pytest.mark.integration
def test_open_with_a_generator_answers_from_a_fake_chat_server(tmp_path, monkeypatch):
    # Bug caught: open() dropping the generator settings, or the chain not wiring the chat client into answer().
    index_dir = tmp_path / "index"
    dimension = 8
    with (
        FakeEmbeddingServer(dimension=dimension) as embedding_server,
        FakeDeciderServer() as decider_server,
        FakeChatServer() as chat_server,
    ):
        write_six_passage_index(index_dir, embedding_server, dimension)
        embedder = EmbedderSettings(
            route=EmbeddingRoute.NIM,
            base_url=embedding_server.base_url,
            dimension=dimension,
            api_key_variable="",
            cache=CacheSettings(tmp_path / "embeddings.sqlite3"),
        )
        decider = DeciderSettings(base_url=decider_server.base_url, cache=CacheSettings(tmp_path / "scores.sqlite3"))
        generator = GeneratorSettings(provider="openai_compatible", model="test-model", base_url=chat_server.base_url)
        chat_server.served_model = "gpt-4o-mini-2024-07-18"
        chat_server.served_provider = "OpenAI"
        with SkinnyRAG.open(index_dir, embedder=embedder, decider=decider, generator=generator) as rag:
            answer = rag.answer("Tell me about topic 2 cats")
    assert answer.text == "The answer."
    assert answer.provider == "openai_compatible"
    assert answer.model == "test-model"
    assert answer.served_model == "gpt-4o-mini-2024-07-18"
    assert answer.served_provider == "OpenAI"
    assert len(chat_server.requests) == 1


@pytest.mark.integration
def test_open_end_to_end_with_fake_servers_and_a_real_index(tmp_path):
    # Bug caught: wiring mistakes in open() (wrong routes, unclosed parts, health gate) that
    # protocol fakes cannot see, and bulk/per-question divergence with real clients.
    index_dir = tmp_path / "index"
    dimension = 8
    with FakeEmbeddingServer(dimension=dimension) as embedding_server, FakeDeciderServer() as decider_server:
        write_six_passage_index(index_dir, embedding_server, dimension)
        embedder = EmbedderSettings(
            route=EmbeddingRoute.NIM,
            base_url=embedding_server.base_url,
            dimension=dimension,
            api_key_variable="",
            cache=CacheSettings(tmp_path / "embeddings.sqlite3"),
        )
        decider = DeciderSettings(base_url=decider_server.base_url, cache=CacheSettings(tmp_path / "scores.sqlite3"))
        with SkinnyRAG.open(index_dir, embedder=embedder, decider=decider) as rag:
            result = rag.search("Tell me about topic 2 cats", top_k=5)
            bulk = rag.search_many(["Tell me about topic 2 cats", "Tell me about topic 4 cats"], top_k=5)
        assert len(result.hits) == 5
        assert len(result.pool_ids) == 6
        assert [hit.passage.passage_id for hit in bulk[0].hits] == [hit.passage.passage_id for hit in result.hits]
        assert bulk[0].pool_ids == result.pool_ids


@pytest.mark.integration
def test_embed_ahead_warms_every_text_a_cache_only_search_needs(tmp_path):
    # Bug caught: embed_ahead building other requery texts (or other seeds) than search, so the
    # later cache-only run raises CacheMissError on the first question.
    index_dir = tmp_path / "index"
    dimension = 8
    questions = ["Tell me about topic 2 cats", "Tell me about topic 4 cats"]
    with FakeEmbeddingServer(dimension=dimension) as embedding_server, FakeDeciderServer() as decider_server:
        write_six_passage_index(index_dir, embedding_server, dimension)
        embedder = EmbedderSettings(
            route=EmbeddingRoute.NIM,
            base_url=embedding_server.base_url,
            dimension=dimension,
            api_key_variable="",
            cache=CacheSettings(tmp_path / "embeddings.sqlite3"),
        )
        decider = DeciderSettings(base_url=decider_server.base_url)
        with SkinnyRAG.open(index_dir, embedder=embedder, decider=decider) as rag:
            rag.embed_ahead(questions)

        # The expected rankings come from an embedder with no cache, so they write nothing to it.
        uncached = EmbedderSettings(
            route=EmbeddingRoute.NIM, base_url=embedding_server.base_url, dimension=dimension, api_key_variable=""
        )
        with SkinnyRAG.open(index_dir, embedder=uncached, decider=decider) as rag:
            expected = rag.search_many(questions, top_k=5)

        # Search with the embedding cache in read-only mode: a vector that embed_ahead missed would raise.
        cache_only = EmbedderSettings(
            route=EmbeddingRoute.NIM,
            base_url=embedding_server.base_url,
            dimension=dimension,
            api_key_variable="",
            cache=CacheSettings(tmp_path / "embeddings.sqlite3", mode="read_only"),
        )
        with SkinnyRAG.open(index_dir, embedder=cache_only, decider=decider) as rag:
            results = rag.search_many(questions, top_k=5)
    assert [result.pool_ids for result in results] == [result.pool_ids for result in expected]


@pytest.mark.integration
def test_close_does_not_close_parts_passed_to_init(tmp_path):
    # Bug caught: SkinnyRAG.close() closing caller-owned clients, breaking their next user.
    dimension = 8
    retry = RetryPolicy(max_attempts=1, base_delay_sec=0.0, max_delay_sec=0.0)
    with FakeEmbeddingServer(dimension=dimension) as embedding_server, FakeDeciderServer() as decider_server:
        passage = Passage(
            passage_id="p01", text="Passage about cats", source_id="doc.md", source_version="1", start=0, end=10
        )
        index_dir = tmp_path / "index"
        manifest = IndexManifest(
            format_version=1,
            embedding_model="test-model",
            embedding_route="nim",
            dimension=dimension,
            chunk_max_tokens=384,
            chunk_overlap_tokens=64,
            passage_count=1,
            skinnyrag_version="0.0.1",
        )
        with MilvusStore.create(index_dir, manifest) as store:
            store.add([passage], embedding_server.vector_for(passage.text).reshape(1, dimension))
            store.finish()
        embedding_http = JsonHttpClient(
            HttpSettings(base_url=embedding_server.base_url, route="embeddings/nim", timeout_sec=5.0, retry=retry),
            api_key=None,
        )
        decider_http = JsonHttpClient(
            HttpSettings(base_url=decider_server.base_url, route="decider", timeout_sec=5.0, retry=retry),
            api_key=None,
        )
        embedder_client = EmbeddingClient(
            EmbedderSettings(
                route=EmbeddingRoute.NIM,
                base_url=embedding_server.base_url,
                dimension=dimension,
                api_key_variable="",
            ),
            http=embedding_http,
        )
        decider_client = DeciderClient(DeciderSettings(base_url=decider_server.base_url), http=decider_http)
        with MilvusStore.open(index_dir) as store:
            rag = SkinnyRAG(store, embedder_client, decider_client)
            rag.close()

            # Every caller-owned part still works after the chain closed.
            assert store.passages(["p01"])[0].text == "Passage about cats"
            assert embedder_client.embed_queries(["a question"]).shape == (1, dimension)
            assert decider_client.score("tell me about cats", ["Passage about cats"]) == [2.0]
        embedder_client.close()
        decider_client.close()
        embedding_http.close()
        decider_http.close()
