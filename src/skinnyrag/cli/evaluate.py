"""The ``eval`` and ``compare`` commands: recall and answer metrics of a run file, and the paired comparison of runs."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from skinnyrag import defaults
from skinnyrag.cli._help import add_command
from skinnyrag.eval.answer_scores import (
    AnswerSummary,
    read_answers,
    read_gold_answers,
    score_answers,
    summarize_answers,
)
from skinnyrag.eval.bootstrap import Interval, RunComparison, compare_answer_pairs, compare_pairs
from skinnyrag.eval.metrics import QuestionScore, RetrievalSummary, score_run, summarize
from skinnyrag.eval.runs import EvalQuestion, RankedSpan, read_questions, read_run, select_rankings

__all__ = ["add_parsers", "run_compare", "run_eval"]


def add_parsers(subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Declare the ``eval`` and ``compare`` commands.

    :param subparsers: The subcommand group of the main parser.
    """
    # eval: recall metrics of one run file.
    eval_parser = add_command(
        subparsers,
        "eval",
        summary="score one run file: recall, and EM and F1 when it holds answers",
        usage="RUN --questions FILE [--json] [options]",
        details="""\
Score a run file written by skinnyrag run: R@k, All@k, nDCG@10 and MRR@10, and EM and F1 when the run was made
with --generate. Calls no model.

Prints a table in points (0 to 100). With --json, prints one JSON object with fractions (0 to 1).""",
        examples="""\
  skinnyrag eval run.jsonl --questions data/musique/questions.jsonl --json""",
    )
    eval_parser.add_argument("run", metavar="RUN", help="run file written by skinnyrag run")
    eval_parser.add_argument(
        "--questions",
        metavar="FILE",
        required=True,
        help="required: the questions file of the run, with its gold facts",
    )
    eval_parser.add_argument(
        "--gold-answers",
        metavar="FILE",
        default=None,
        help="gold answers JSONL (default: gold_answers.jsonl next to the questions file, when it exists)",
    )
    eval_parser.add_argument(
        "--corpus",
        metavar="DIR",
        default=None,
        help="corpus folder, for answer-in-context (default: corpus/ next to the questions file, when it exists)",
    )
    eval_parser.add_argument(
        "--split", choices=["test", "dev", "select"], default=None, help="score only this split (default: all)"
    )
    eval_parser.add_argument("--json", action="store_true", help="print the metrics as one JSON object")
    eval_parser.set_defaults(handler=run_eval)

    # compare: paired difference of two runs, or of several pairs joined into one bootstrap.
    compare_parser = add_command(
        subparsers,
        "compare",
        summary="compare two run files on the same questions, with a confidence interval",
        usage="BASE NEW --questions FILE [--pair BASE NEW FILE]... [--json] [options]",
        details="""\
Compare two run files question by question: the mean difference NEW minus BASE, with a bootstrap interval. An
interval that doesn't contain 0 means a clear difference. Calls no model.

Add --pair for each other corpus, to get one result over all of them.""",
        examples="""\
  skinnyrag compare base.jsonl new.jsonl --questions data/musique/questions.jsonl --json
  skinnyrag compare base.jsonl new.jsonl --questions data/musique/questions.jsonl \\
    --pair base-2wiki.jsonl new-2wiki.jsonl data/2wiki/questions.jsonl""",
    )
    compare_parser.add_argument("base", metavar="BASE", nargs="?", default=None, help="run file to compare with")
    compare_parser.add_argument("new", metavar="NEW", nargs="?", default=None, help="run file to judge")
    compare_parser.add_argument(
        "--questions", metavar="FILE", default=None, help="questions file of BASE and NEW; required with them"
    )
    compare_parser.add_argument(
        "--pair",
        nargs=3,
        action="append",
        default=[],
        metavar=("BASE", "NEW", "QUESTIONS"),
        help="one more pair of runs with its questions file, for example another corpus; repeat it",
    )
    compare_parser.add_argument(
        "--metric",
        choices=["recall", "em", "f1"],
        default="recall",
        help="metric compared: recall (R@k, the default), or em or f1 for runs made with run --generate",
    )
    compare_parser.add_argument(
        "--cutoff", metavar="K", type=int, default=defaults.COMPARE_CUTOFF, help="the k of R@k (default: %(default)s)"
    )
    compare_parser.add_argument(
        "--split", choices=["test", "dev", "select"], default=None, help="compare only this split (default: all)"
    )
    compare_parser.add_argument("--json", action="store_true", help="print the comparison as one JSON object")
    compare_parser.set_defaults(handler=run_compare)


def _scored_run(run_path: str, questions_path: str, split: str | None) -> tuple[list[QuestionScore], int]:
    """Read a run and its question file, then score every question of the split.

    :param run_path: Run JSONL written by ``skinnyrag run``.
    :param questions_path: Questions JSONL with the gold facts.
    :param split: Split to keep, or ``None`` for every question.
    :return: The question scores and the number of questions left out for having no gold fact.
    :raises ValueError: The files do not match, or one of them is not valid.
    """
    kept, rankings = _kept_rankings(run_path, questions_path, split)
    return score_run(kept, rankings)


def _kept_rankings(
    run_path: str, questions_path: str, split: str | None
) -> tuple[list[EvalQuestion], dict[str, tuple[RankedSpan, ...]]]:
    """Read a run and its question file, and pair each question of the split with its ranked pool."""
    questions = read_questions(Path(questions_path))
    return select_rankings(questions, read_run(Path(run_path)), split=split, run_name=run_path)


def run_eval(arguments: argparse.Namespace) -> int:
    """Score one run file and print its metrics, as a table or as JSON.

    :param arguments: Parsed ``eval`` arguments.
    :return: The exit code, 0 on success.
    """
    # Score the retrieval, then average each metric over the questions.
    kept, rankings = _kept_rankings(arguments.run, arguments.questions, arguments.split)
    scores, skipped = score_run(kept, rankings)
    summary = summarize(scores, skipped=skipped)

    # Score the answers too when the run was made with --generate.
    answer_summary = _answer_summary(arguments, kept, rankings)

    # Print JSON for scripts, or a short table in points for people.
    if arguments.json:
        payload = _summary_as_dict(summary, arguments.split)
        if answer_summary is not None:
            payload["answers"] = _answer_summary_as_dict(answer_summary)
        print(json.dumps(payload))
        return 0
    for line in _summary_lines(summary, arguments.split):
        print(line)
    if answer_summary is not None:
        for line in _answer_summary_lines(answer_summary):
            print(line)
    return 0


def _answer_summary(
    arguments: argparse.Namespace, kept: list[EvalQuestion], rankings: dict[str, tuple[RankedSpan, ...]]
) -> AnswerSummary | None:
    """Score the answers of the run, or return ``None`` when the run holds no answer.

    :param arguments: Parsed ``eval`` arguments.
    :param kept: Questions of the split, in file order.
    :param rankings: Ranked pool of each kept question.
    :return: The answer summary, or ``None``.
    :raises ValueError: A file given with ``--gold-answers`` or ``--corpus`` does not exist.
    """
    answers = read_answers(Path(arguments.run))
    if not answers:
        return None

    # Gold answers and corpus default to the files skinnyrag prepare writes next to the questions file.
    questions_dir = Path(arguments.questions).parent
    gold_path = _given_or_default(arguments.gold_answers, questions_dir / "gold_answers.jsonl", "--gold-answers")
    corpus_dir = _given_or_default(arguments.corpus, questions_dir / "corpus", "--corpus")
    gold = read_gold_answers(gold_path) if gold_path is not None else None
    return summarize_answers(score_answers(kept, rankings, answers, gold, corpus_dir))


def _given_or_default(value: str | None, default: Path, option: str) -> Path | None:
    """Return the path given on the command line, else the default path when it exists, else ``None``."""
    if value is not None:
        path = Path(value)
        if not path.exists():
            raise ValueError(f"{option} {value} does not exist: give an existing path")
        return path
    return default if default.exists() else None


def _interval_as_dict(interval: Interval | None) -> dict[str, float] | None:
    """Render a mean and its interval as a dictionary, or ``None``."""
    return asdict(interval) if interval is not None else None


def _answer_summary_as_dict(summary: AnswerSummary) -> dict[str, object]:
    """Render the answer metrics as a JSON-ready dictionary, values as fractions from 0 to 1."""
    return {
        "questions": summary.questions,
        "with_gold_answers": summary.with_gold,
        "exact_match": _interval_as_dict(summary.exact_match),
        "f1": _interval_as_dict(summary.f1),
        "answered_exact_match": summary.answered_exact_match,
        "answered_f1": summary.answered_f1,
        "abstentions": summary.abstentions,
        "false_abstentions": summary.false_abstentions,
        "unsupported_answers": summary.unsupported_answers,
        "citation_errors": summary.citation_errors,
        "truncated": summary.truncated,
        "parse_failures": summary.parse_failures,
        "generation_failures": summary.generation_failures,
        "answer_in_context": summary.answer_in_context,
    }


def _answer_summary_lines(summary: AnswerSummary) -> list[str]:
    """Render the answer metrics as text in points (0 to 100)."""
    lines = [f"answers: {summary.questions}, {summary.with_gold} with gold answers"]
    if summary.exact_match is not None and summary.f1 is not None:
        lines.append(f"EM {_points(summary.exact_match)}   F1 {_points(summary.f1)}")
    else:
        lines.append("EM and F1 left out: no gold_answers.jsonl next to the questions file (give --gold-answers)")
    if summary.answered_exact_match is not None and summary.answered_f1 is not None:
        lines.append(
            f"without abstentions: EM {100 * summary.answered_exact_match:.2f}   F1 {100 * summary.answered_f1:.2f}"
        )
    lines.append(
        f"abstentions {summary.abstentions} (with all evidence shown: {summary.false_abstentions})   "
        f"answers without all evidence shown {summary.unsupported_answers}"
    )
    lines.append(
        f"citation errors {summary.citation_errors}   cut by the token budget {summary.truncated}   "
        f"no 'Answer:' marker {summary.parse_failures}"
    )
    if summary.generation_failures:
        lines.append(f"no answer from the provider {summary.generation_failures} (scored as wrong)")
    if summary.answer_in_context is not None:
        lines.append(f"gold answer in the passages shown {100 * summary.answer_in_context:.2f}")
    return lines


def _points(interval: Interval) -> str:
    """Render a mean and its 95 % interval in points, for example ``60.00 [57.10; 62.90]``."""
    return f"{100 * interval.mean:.2f} [{100 * interval.low:.2f}; {100 * interval.high:.2f}]"


def _summary_as_dict(summary: RetrievalSummary, split: str | None) -> dict[str, object]:
    """Render a run summary as a JSON-ready dictionary, values as fractions from 0 to 1."""
    return {
        "split": split,
        "questions": summary.questions,
        "skipped_without_facts": summary.skipped,
        "recall": {f"R@{cutoff}": value for cutoff, value in summary.recall.items()},
        "all_covered": {f"All@{cutoff}": value for cutoff, value in summary.all_covered.items()},
        f"nDCG@{summary.rank_cutoff}": summary.ndcg,
        f"MRR@{summary.rank_cutoff}": summary.mrr,
    }


def _summary_lines(summary: RetrievalSummary, split: str | None) -> list[str]:
    """Render a run summary as a table in points (0 to 100)."""
    header = f"questions: {summary.questions} ({split or 'all splits'})"
    if summary.skipped:
        header += f", {summary.skipped} left out (no gold fact)"
    lines = [header]
    lines.extend(
        f"R@{cutoff:<3} {100 * summary.recall[cutoff]:6.2f}   All@{cutoff:<3} {100 * summary.all_covered[cutoff]:5.1f}"
        for cutoff in summary.recall
    )
    lines.append(
        f"nDCG@{summary.rank_cutoff} {100 * summary.ndcg:6.2f}   MRR@{summary.rank_cutoff} {100 * summary.mrr:6.2f}"
    )
    return lines


def run_compare(arguments: argparse.Namespace) -> int:
    """Compare runs pair by pair, then all pairs joined, and print the result.

    :param arguments: Parsed ``compare`` arguments.
    :return: The exit code, 0 on success.
    :raises ValueError: No pair is given, or a positional pair has no question file.
    """
    if arguments.questions is not None and (arguments.base is None or arguments.new is None):
        raise ValueError(
            "--questions applies to the positional BASE NEW pair: give BASE NEW, or pass each questions file "
            "to its --pair"
        )

    # Collect the pairs: the positional BASE NEW with --questions first, then each --pair in order.
    triples: list[tuple[str, str, str]] = []
    if arguments.base is not None or arguments.new is not None:
        if arguments.base is None or arguments.new is None or arguments.questions is None:
            raise ValueError("compare BASE NEW needs both run files and --questions <questions.jsonl>")
        triples.append((arguments.base, arguments.new, arguments.questions))
    triples.extend((base, new, questions) for base, new, questions in arguments.pair)
    if not triples:
        raise ValueError("give the runs to compare: compare BASE NEW --questions Q, or --pair BASE NEW Q")

    # Label each pair by its questions folder, and tell apart two pairs from one folder.
    labels: list[str] = []
    used_labels: dict[str, int] = {}
    for _base, _new, questions in triples:
        label_path = Path(questions)
        label = label_path.parent.name or label_path.name
        used_labels[label] = used_labels.get(label, 0) + 1
        labels.append(label if used_labels[label] == 1 else f"{label} ({label_path.name})")

    # Score both runs of each pair on the same split, then compare them.
    if arguments.metric == "recall":
        scored = []
        for label, (base, new, questions) in zip(labels, triples, strict=True):
            base_scores, _skipped = _scored_run(base, questions, arguments.split)
            new_scores, _skipped = _scored_run(new, questions, arguments.split)
            scored.append((label, base_scores, new_scores))
        comparison = compare_pairs(scored, cutoff=arguments.cutoff)
    else:
        answer_pairs = [
            (
                label,
                _answer_values(base, questions, arguments.split, arguments.metric),
                _answer_values(new, questions, arguments.split, arguments.metric),
            )
            for label, (base, new, questions) in zip(labels, triples, strict=True)
        ]
        comparison = compare_answer_pairs(answer_pairs, metric=arguments.metric)

    # Print JSON for scripts, or a short report in points for people.
    if arguments.json:
        print(json.dumps(_comparison_as_dict(comparison)))
        return 0
    for line in _comparison_lines(comparison):
        print(line)
    return 0


def _answer_values(run_path: str, questions_path: str, split: str | None, metric: str) -> dict[str, float]:
    """Return the EM or F1 of each question of the split that has gold answers.

    :param run_path: Run JSONL written by ``skinnyrag run --generate``.
    :param questions_path: Questions JSONL; ``gold_answers.jsonl`` must sit next to it.
    :param split: Split to keep, or ``None`` for every question.
    :param metric: ``"em"`` or ``"f1"``.
    :return: The value of each question, by ``query_id``.
    :raises ValueError: The run holds no answer, or there is no gold answer file.
    """
    # The answers and the gold answers must both be there: a missing file is an error, never a score of zero.
    kept, rankings = _kept_rankings(run_path, questions_path, split)
    answers = read_answers(Path(run_path))
    if not answers:
        raise ValueError(f"{run_path} holds no answer: compare --metric {metric} needs runs made with run --generate")
    gold_path = Path(questions_path).parent / "gold_answers.jsonl"
    if not gold_path.is_file():
        raise ValueError(f"no {gold_path}: run skinnyrag prepare again to write the gold answers")

    # Keep the questions with gold answers; the others have no EM or F1.
    scores = score_answers(kept, rankings, answers, read_gold_answers(gold_path), corpus_dir=None)
    values = {score.query_id: score.exact_match if metric == "em" else score.f1 for score in scores}
    return {query_id: float(value) for query_id, value in values.items() if value is not None}


def _comparison_as_dict(comparison: RunComparison) -> dict[str, object]:
    """Render a comparison as a JSON-ready dictionary, values as fractions from 0 to 1."""
    pairs = [
        {
            "label": pair.label,
            "questions": pair.questions,
            "base_mean": pair.base_mean,
            "new_mean": pair.new_mean,
            "difference": asdict(pair.interval),
            "better": pair.better,
            "worse": pair.worse,
            "base_complete": pair.base_complete,
            "new_complete": pair.new_complete,
            "gained": pair.gained,
            "lost": pair.lost,
        }
        for pair in comparison.pairs
    ]
    pooled = asdict(comparison.pooled) if comparison.pooled is not None else None
    return {"metric": comparison.metric, "cutoff": comparison.cutoff, "pairs": pairs, "pooled": pooled}


def _comparison_lines(comparison: RunComparison) -> list[str]:
    """Render a comparison as text in points: one block per pair, then the pooled interval."""
    # Name the metric and its full-score count: All@k for R@k, right answers for EM, F1 of 1 for F1.
    names = {
        "recall": (f"R@{comparison.cutoff}", f"All@{comparison.cutoff}"),
        "em": ("EM", "right"),
        "f1": ("F1", "F1=1"),
    }
    metric_name, complete_name = names[comparison.metric]
    lines: list[str] = []
    for pair in comparison.pairs:
        interval = pair.interval
        lines.extend(
            [
                f"{pair.label}: {pair.questions} questions",
                f"  {metric_name} base {100 * pair.base_mean:.2f}  new {100 * pair.new_mean:.2f}",
                f"  paired {100 * interval.mean:+.2f} [{100 * interval.low:+.2f}; {100 * interval.high:+.2f}]"
                f"  better {pair.better} worse {pair.worse}",
                f"  {complete_name} base {pair.base_complete} new {pair.new_complete}"
                f"  gained {pair.gained} lost {pair.lost}",
            ]
        )
    if comparison.pooled is not None:
        pooled = comparison.pooled
        total = sum(pair.questions for pair in comparison.pairs)
        lines.append(
            f"pooled: {total} questions, paired {100 * pooled.mean:+.2f} "
            f"[{100 * pooled.low:+.2f}; {100 * pooled.high:+.2f}]"
        )
    return lines
