"""MDR requery: merge rules of the candidate pool.

These pure functions decide which passages reach the Decider, so they must match the benchmark runs exactly.
"""

from collections.abc import Sequence

__all__ = ["build_pool", "interleave", "requery_text"]


def interleave(ranked_lists: Sequence[Sequence[str]], limit: int | None = None) -> list[str]:
    """Merge ranked lists by round robin: rank 1 of each list in order, then rank 2, and so on.

    A passage already placed keeps its first place and is skipped later.

    :param ranked_lists: Passage identifiers, best first, one list per source.
    :param limit: Stop once the merged list has this many passages; ``None`` keeps all.
    :return: Merged identifiers, best first.
    :raises ValueError: ``limit`` is neither ``None`` nor at least 1.
    """
    if limit is not None and limit < 1:
        raise ValueError(f"limit must be at least 1 or None, got {limit}")

    # Round-robin by rank: rank 1 of every list in order, then rank 2, and so on.
    merged: list[str] = []
    seen: set[str] = set()
    max_length = max((len(ranked_list) for ranked_list in ranked_lists), default=0)
    for rank_index in range(max_length):
        for ranked_list in ranked_lists:
            if rank_index >= len(ranked_list):
                continue
            passage_id = ranked_list[rank_index]
            if passage_id in seen:
                continue
            seen.add(passage_id)
            merged.append(passage_id)
            if limit is not None and len(merged) >= limit:
                return merged
    return merged


def requery_text(question: str, seed_text: str) -> str:
    """Build the text embedded for one seed: the stripped question, a newline, the stripped seed text.

    :param question: Question text.
    :param seed_text: Text of one seed passage.
    :return: The question and the seed passage, joined by one newline.
    :raises ValueError: The seed text is empty after stripping (the requery text would be the question alone).
    """
    # An empty seed would embed the question alone, so it is refused as in the benchmark runs.
    if not seed_text.strip():
        raise ValueError(
            "seed passage text is empty: the requery text would be the question alone; "
            "give the seed passage a non-empty text"
        )
    return f"{question.strip()}\n{seed_text.strip()}"


def build_pool(dense_ids: Sequence[str], seed_lists: Sequence[Sequence[str]], pool_size: int) -> list[str]:
    """Build the candidate pool: ``interleave([dense_ids, interleave(seed_lists)], limit=pool_size)``.

    The dense list comes first, so the dense passages win ties of position.

    :param dense_ids: Dense search result, best first.
    :param seed_lists: One search result per seed, in seed order.
    :param pool_size: Passages kept.
    :return: Pool identifiers, in pool order.
    """
    # Refuse a pool size that could never hold a passage.
    if pool_size < 1:
        raise ValueError(f"pool_size must be at least 1, got {pool_size}")

    # Interleave the seed searches first, then interleave that union with the dense list first.
    requery_union = interleave(seed_lists)
    return interleave([dense_ids, requery_union], limit=pool_size)
