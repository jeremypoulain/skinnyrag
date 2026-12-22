"""Search pipeline: impossible chain sizes are refused, and the hits agree with the ranked pool.

The pipeline stages are tested through the chain in tests/test_chain.py and by the check against the benchmark runs.
"""

import pytest

from skinnyrag.retrieval.pipeline import ChainSettings, _ranked_pool_ids
from skinnyrag.retrieval.rerank import rerank_head
from skinnyrag.types import Passage


@pytest.mark.parametrize(
    ("overrides", "pattern"),
    [
        ({"decider_inputs": 16}, "decider_inputs"),
        ({"decider_inputs": 51}, "decider_inputs"),
        ({"seed_count": 51}, "seed_count"),
        ({"pool_size": 0}, "pool_size"),
    ],
)
def test_chain_settings_refuse_impossible_sizes(overrides, pattern):
    # Bug caught: more Decider inputs than its 15-passage context, accepted until the server refuses.
    with pytest.raises(ValueError, match=pattern):
        ChainSettings(**overrides)


@pytest.mark.parametrize(
    ("scores", "top_k"),
    [
        ([1.0, 1.0, 1.0, 2.0], 5),
        ([3.0, 3.0], 4),
        ([0.5, -1.0, 0.5, 0.5], 2),
    ],
)
def test_hits_are_the_first_entries_of_the_ranked_pool(scores, top_k):
    # Bug caught: the hits and pool_ids ranked by two different tie-break rules, so a tie gives a top 5
    # that is not the start of the ranked pool written to the run file.
    pool_ids = ["d", "b", "a", "c", "e"]
    pool = [
        Passage(passage_id=passage_id, text=passage_id, source_id="toy.md", source_version="1", start=0, end=1)
        for passage_id in pool_ids
    ]
    similarities = {passage_id: 0.1 for passage_id in pool_ids}

    hits = rerank_head(pool, scores, similarities, top_k)

    assert [hit.passage.passage_id for hit in hits] == _ranked_pool_ids(pool_ids, scores)[:top_k]
