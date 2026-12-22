"""Paired comparison of two runs: the difference of R@k, EM or F1 on the same questions, with a bootstrap interval.

The bootstrap is ported from the script that computed the paired comparison (Panel A) of the benchmark runs
(maintainer decision, 2026-12-15). Every detail that moves the interval is kept: ``random.Random(seed).randrange``
for each draw, question ids sorted within a pair, pairs joined in the order given, and the interval read at
positions ``int(0.025 n)`` and ``int(0.975 n) - 1`` of the sorted means.
"""

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from skinnyrag import defaults
from skinnyrag.eval.metrics import QuestionScore

__all__ = [
    "Interval",
    "PairComparison",
    "RunComparison",
    "compare_answer_pairs",
    "compare_pairs",
    "paired_bootstrap",
]


@dataclass(frozen=True, slots=True)
class Interval:
    """A mean difference and its 95 % bootstrap interval, as fractions (0.0369 is +3.69 points).

    :param mean: Mean of the per-question differences.
    :param low: Lower end of the interval.
    :param high: Upper end of the interval.
    """

    mean: float
    low: float
    high: float

    def __post_init__(self) -> None:
        """Refuse non-finite bounds or a lower bound above the upper one."""
        if not all(math.isfinite(value) for value in (self.mean, self.low, self.high)):
            raise ValueError("interval mean and bounds must be finite numbers")
        if self.low > self.high:
            raise ValueError(f"interval low ({self.low}) must not exceed high ({self.high})")


@dataclass(frozen=True, slots=True)
class PairComparison:
    """One base run against one new run, on the same questions, for one metric (R@k, EM or F1).

    :param label: Name of the pair, for example the corpus name.
    :param questions: Questions compared.
    :param base_mean: Mean of the metric for the base run (0 to 1).
    :param new_mean: Mean of the metric for the new run (0 to 1).
    :param interval: Mean difference (new minus base) and its interval.
    :param better: Questions where the new run scores higher.
    :param worse: Questions where the new run scores lower.
    :param base_complete: Questions with a full score in the base run: every gold fact covered in the top k for
        R@k, a right answer for EM, an F1 of 1 for F1.
    :param new_complete: Same for the new run.
    :param gained: Questions complete in the new run only.
    :param lost: Questions complete in the base run only.
    :param differences: Per-question differences, in sorted ``query_id`` order (the bootstrap input).
    """

    label: str
    questions: int
    base_mean: float
    new_mean: float
    interval: Interval
    better: int
    worse: int
    base_complete: int
    new_complete: int
    gained: int
    lost: int
    differences: tuple[float, ...]

    def __post_init__(self) -> None:
        """Refuse a pair whose counts do not describe its differences."""
        if not self.label:
            raise ValueError("pair comparison label must be a non-empty string")
        if type(self.questions) is not int or self.questions < 1 or len(self.differences) != self.questions:
            raise ValueError("pair comparison needs one difference per compared question")
        counts = (self.better, self.worse, self.base_complete, self.new_complete, self.gained, self.lost)
        if any(type(count) is not int or count < 0 for count in counts):
            raise ValueError("pair comparison counts must be non-negative integers")


@dataclass(frozen=True, slots=True)
class RunComparison:
    """The comparison of every pair, and of all pairs joined into one bootstrap.

    :param metric: ``"recall"`` (R@k), ``"em"`` or ``"f1"``.
    :param cutoff: The k of R@k, or ``None`` for EM and F1.
    :param pairs: One comparison per pair, in the order given.
    :param pooled: The interval over the joined differences of every pair, or ``None`` for a single pair.
    """

    metric: str
    cutoff: int | None
    pairs: tuple[PairComparison, ...]
    pooled: Interval | None

    def __post_init__(self) -> None:
        """Refuse an unknown metric, a cutoff that does not match it, or an empty comparison."""
        if self.metric not in ("recall", "em", "f1"):
            raise ValueError(f"comparison metric must be 'recall', 'em' or 'f1', got {self.metric!r}")
        if self.metric == "recall" and (type(self.cutoff) is not int or self.cutoff < 1):
            raise ValueError(f"comparison cutoff must be at least 1, got {self.cutoff!r}")
        if self.metric != "recall" and self.cutoff is not None:
            raise ValueError(f"the {self.metric} comparison has no cutoff: give cutoff=None")
        if not self.pairs:
            raise ValueError("comparison needs at least one pair")


def paired_bootstrap(
    differences: Sequence[float],
    *,
    samples: int = defaults.BOOTSTRAP_SAMPLES,
    seed: int = defaults.BOOTSTRAP_SEED,
) -> Interval:
    """Return the mean of paired differences and its 95 % percentile bootstrap interval.

    :param differences: Per-question differences (new minus base), in a fixed order: the order changes the draws.
    :param samples: Number of resamples.
    :param seed: Seed of the random generator.
    :return: The mean and the interval.
    :raises ValueError: No difference, or fewer than 1 resample.
    """
    if not differences:
        raise ValueError("no paired difference to bootstrap: the runs share no scored question")
    if samples < 1:
        raise ValueError(f"samples must be 1 or more, got {samples}")

    # Draw each question index with randrange, as the Panel A script does, then read the two percentile
    # positions of that script (the upper one is int(0.975 n) - 1).
    values = list(differences)
    count = len(values)
    generator = random.Random(seed)
    means = sorted(sum(values[generator.randrange(count)] for _ in range(count)) / count for _ in range(samples))
    return Interval(
        mean=sum(values) / count,
        low=means[int(0.025 * samples)],
        high=means[max(int(0.975 * samples) - 1, 0)],
    )


def compare_pairs(
    pairs: Sequence[tuple[str, Sequence[QuestionScore], Sequence[QuestionScore]]],
    *,
    cutoff: int = defaults.COMPARE_CUTOFF,
    samples: int = defaults.BOOTSTRAP_SAMPLES,
    seed: int = defaults.BOOTSTRAP_SEED,
) -> RunComparison:
    """Compare each base run with its new run, then bootstrap every pair's differences joined together.

    :param pairs: ``(label, base scores, new scores)`` for each pair, for example one per corpus.
    :param cutoff: The k of R@k.
    :param samples: Number of resamples.
    :param seed: Seed of the random generator, the same for each pair and for the pooled interval.
    :return: The comparison of every pair and the pooled interval.
    :raises ValueError: No pair, a cutoff below 1, or the two runs of a pair scored different questions.
    """
    if not pairs:
        raise ValueError("no pair of runs to compare")
    if cutoff < 1:
        raise ValueError(f"the cutoff of R@k must be at least 1, got {cutoff}: give for example --cutoff 5")
    compared = tuple(
        _compare_pair(label, base, new, cutoff=cutoff, samples=samples, seed=seed) for label, base, new in pairs
    )
    return RunComparison(metric="recall", cutoff=cutoff, pairs=compared, pooled=_pooled(compared, samples, seed))


def compare_answer_pairs(
    pairs: Sequence[tuple[str, Mapping[str, float], Mapping[str, float]]],
    *,
    metric: str,
    samples: int = defaults.BOOTSTRAP_SAMPLES,
    seed: int = defaults.BOOTSTRAP_SEED,
) -> RunComparison:
    """Compare the EM or F1 of each base run with its new run, with the same bootstrap as :func:`compare_pairs`.

    :param pairs: ``(label, base scores, new scores)`` for each pair; each score maps a ``query_id`` to its EM
        (0 or 1) or its F1.
    :param metric: ``"em"`` or ``"f1"``.
    :param samples: Number of resamples.
    :param seed: Seed of the random generator.
    :return: The comparison of every pair and the pooled interval.
    :raises ValueError: No pair, an unknown metric, or the two runs of a pair scored different questions.
    """
    if not pairs:
        raise ValueError("no pair of runs to compare")
    if metric not in ("em", "f1"):
        raise ValueError(f"answer metric must be 'em' or 'f1', got {metric!r}")
    compared = tuple(
        _compare_values(label, dict(base), dict(new), samples=samples, seed=seed) for label, base, new in pairs
    )
    return RunComparison(metric=metric, cutoff=None, pairs=compared, pooled=_pooled(compared, samples, seed))


def _pooled(compared: Sequence[PairComparison], samples: int, seed: int) -> Interval | None:
    """Bootstrap the differences of every pair joined in the order given, as the benchmark pooled interval does."""
    if len(compared) < 2:
        return None
    joined = [difference for pair in compared for difference in pair.differences]
    return paired_bootstrap(joined, samples=samples, seed=seed)


def _compare_pair(
    label: str,
    base: Sequence[QuestionScore],
    new: Sequence[QuestionScore],
    *,
    cutoff: int,
    samples: int,
    seed: int,
) -> PairComparison:
    """Compare two scored runs on the same questions.

    :param label: Name of the pair.
    :param base: Scores of the base run.
    :param new: Scores of the new run.
    :param cutoff: The k of R@k.
    :param samples: Number of resamples.
    :param seed: Seed of the random generator.
    :return: The comparison of this pair.
    :raises ValueError: The two runs scored different questions.
    """
    # Index both runs by question; a question scored twice is a broken input.
    base_by_id = {score.query_id: score for score in base}
    new_by_id = {score.query_id: score for score in new}
    if len(base_by_id) != len(base) or len(new_by_id) != len(new):
        raise ValueError(f"{label}: a run scores the same query_id twice; read each question once")

    # R@k is the value compared; it is exactly 1.0 when every gold fact is in the top k.
    return _compare_values(
        label,
        {query_id: score.recall_at(cutoff) for query_id, score in base_by_id.items()},
        {query_id: score.recall_at(cutoff) for query_id, score in new_by_id.items()},
        samples=samples,
        seed=seed,
    )


def _compare_values(
    label: str,
    base_values: dict[str, float],
    new_values: dict[str, float],
    *,
    samples: int,
    seed: int,
) -> PairComparison:
    """Compare two runs from one value per question, then count the questions with a full score of 1.

    :param label: Name of the pair.
    :param base_values: Value of each question in the base run, from 0 to 1.
    :param new_values: Value of each question in the new run, from 0 to 1.
    :param samples: Number of resamples.
    :param seed: Seed of the random generator.
    :return: The comparison of this pair.
    :raises ValueError: The two runs scored different questions.
    """
    # Pair the questions by id, sorted, so the draws do not depend on the order of the run files.
    if base_values.keys() != new_values.keys():
        raise ValueError(f"{label}: the two runs scored different questions; compare runs of the same questions")
    query_ids = sorted(base_values)
    differences = tuple(new_values[query_id] - base_values[query_id] for query_id in query_ids)

    # A full score is exactly 1: every fact covered (R@k), a right answer (EM), every token right (F1).
    base_complete = {query_id for query_id in query_ids if base_values[query_id] == 1.0}
    new_complete = {query_id for query_id in query_ids if new_values[query_id] == 1.0}
    count = len(query_ids)
    return PairComparison(
        label=label,
        questions=count,
        base_mean=sum(base_values[query_id] for query_id in query_ids) / count if count else 0.0,
        new_mean=sum(new_values[query_id] for query_id in query_ids) / count if count else 0.0,
        interval=paired_bootstrap(differences, samples=samples, seed=seed),
        better=sum(difference > 0 for difference in differences),
        worse=sum(difference < 0 for difference in differences),
        base_complete=len(base_complete),
        new_complete=len(new_complete),
        gained=len(new_complete - base_complete),
        lost=len(base_complete - new_complete),
        differences=differences,
    )
