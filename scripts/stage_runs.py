r"""Run the chain with one stage left out, for the rows of "What each stage adds" in docs/benchmarks.md.

The script runs ``skinnyrag run`` unchanged, except for one stage of the pipeline, replaced for this process only:

- ``pool-order``: no Decider call. The first 15 passages of the pool get the scores 15, 14, ..., 1 by position,
  so the final ranking is the pool order: the "+ requery, pool order" row. Leave out ``--decider``: the script
  gives ``skinnyrag run`` a local URL that is never contacted, so no Decider server and no API key are needed.
  Don't pass a hosted route such as ``--decider openrouter``: ``skinnyrag run`` would ask for its key.
  In this run file, the ``score`` of the ``hits`` is the position, not a Decider score; ``skinnyrag eval`` reads
  only ``ranked``.
- ``no-requery``: the requery finds nothing, so the pool is the dense top 50 and the Decider scores the dense top 15:
  the "+ decision model, no requery" row.

Both modes also write the dense search alone ("Dense search alone" row) next to the run file, as
``<out>.dense.jsonl``. The full chain is a plain ``skinnyrag run``. Score every file with ``skinnyrag eval``.

    python scripts/stage_runs.py pool-order -- run indexes/musique --questions data/musique/questions.jsonl \
        --out runs/musique-pool.jsonl --embedder http://127.0.0.1:8001/v1
    python scripts/stage_runs.py no-requery -- run indexes/musique --questions data/musique/questions.jsonl \
        --out runs/musique-norequery.jsonl --embedder http://127.0.0.1:8001/v1 --decider http://127.0.0.1:8300/v1

The script replaces private methods of ``RetrievalPipeline``, so it follows the package version it ships with.
"""

import argparse
from pathlib import Path

from skinnyrag.cli import main as skinnyrag_main
from skinnyrag.retrieval.pipeline import CandidatePool, RequerySeeds, RetrievalPipeline, StageClock
from skinnyrag.retrieval.store import MilvusStore
from skinnyrag.run_file import _ranked_entry, read_question_rows, write_run_file
from skinnyrag.types import SearchHit

MODES = ("pool-order", "no-requery")
UNUSED_DECIDER_URL = "http://127.0.0.1:9"
"""The Decider URL of a pool-order run when none is given. No request is sent to it (port 9 is the discard port)."""
DENSE_IDS_BY_QUESTION: dict[str, list[str]] = {}
"""The dense passage ids of each question, recorded during the run."""
_LIBRARY_DENSE_SEARCH = RetrievalPipeline._dense_search


def recording_dense_search(
    pipeline: RetrievalPipeline, question_list: list[str], clock: StageClock | None
) -> list[list[SearchHit]]:
    """Run the library dense search and record the passage ids of each question.

    :param pipeline: The pipeline of the chain.
    :param question_list: Questions of this chunk.
    :param clock: Stage clock when tracing one question, or ``None``.
    :return: The dense hit lists, unchanged.
    """
    dense_hits = _LIBRARY_DENSE_SEARCH(pipeline, question_list, clock)
    for question, hits in zip(question_list, dense_hits, strict=True):
        DENSE_IDS_BY_QUESTION[question] = [hit.passage_id for hit in hits]
    return dense_hits


def pool_order_scores(
    pipeline: RetrievalPipeline,
    question_list: list[str],
    pools: list[CandidatePool],
    decider_parallel_requests: int,
    clock: StageClock | None,
) -> list[list[float]]:
    """Return the scores 15, 14, ..., 1 by pool position, so the ranking keeps the pool order. No Decider call.

    :param pipeline: The pipeline of the chain; gives the number of Decider inputs.
    :param question_list: Questions of this chunk (unused).
    :param pools: One pool per question.
    :param decider_parallel_requests: Decider calls in flight at once (unused).
    :param clock: Stage clock (unused).
    :return: One score list per question, one score per Decider input.
    """
    inputs = pipeline._settings.decider_inputs
    return [[float(inputs - position) for position in range(len(pool.first_passages[:inputs]))] for pool in pools]


def empty_requery(
    pipeline: RetrievalPipeline, seeds: RequerySeeds, clock: StageClock | None
) -> list[list[list[SearchHit]]]:
    """Return an empty hit list for every seed, so the pool is the dense list. No requery text is embedded.

    :param pipeline: The pipeline of the chain (unused).
    :param seeds: The seeds of the chunk.
    :param clock: Stage clock (unused).
    :return: Per question, one empty hit list per seed.
    """
    return [[[] for _text in texts] for texts in seeds.requery_texts]


def with_unused_decider(skinnyrag_arguments: list[str]) -> list[str]:
    """Add ``--decider`` with an unused local URL when the run arguments give none.

    :param skinnyrag_arguments: The ``skinnyrag run`` arguments, starting with ``run``.
    :return: The same arguments, with ``--decider UNUSED_DECIDER_URL`` at the end if no ``--decider`` was given.
    """
    if any(argument == "--decider" or argument.startswith("--decider=") for argument in skinnyrag_arguments):
        return skinnyrag_arguments
    return [*skinnyrag_arguments, "--decider", UNUSED_DECIDER_URL]


def write_dense_run(skinnyrag_arguments: list[str]) -> Path:
    """Write the recorded dense lists as a run file next to ``--out``, in the order of the questions file.

    :param skinnyrag_arguments: The ``skinnyrag run`` arguments, starting with ``run``.
    :return: Path of the dense run file.
    """
    # Read the index, questions and output paths from the run arguments.
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("command")
    parser.add_argument("index_dir", type=Path)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default=None)
    paths, _other = parser.parse_known_args(skinnyrag_arguments)
    rows = read_question_rows(paths.questions, paths.split)

    # Read the spans of every dense passage in one query, then write one record per question.
    with MilvusStore.open(paths.index_dir) as store:
        all_ids = list(dict.fromkeys(pid for _qid, question in rows for pid in DENSE_IDS_BY_QUESTION[question]))
        passages = {passage.passage_id: passage for passage in store.passages(all_ids)}
    records = [
        {
            "query_id": query_id,
            "question": question,
            "ranked": [
                _ranked_entry(rank, passages[passage_id])
                for rank, passage_id in enumerate(DENSE_IDS_BY_QUESTION[question], 1)
            ],
        }
        for query_id, question in rows
    ]
    dense_path: Path = paths.out.with_suffix(".dense.jsonl")
    write_run_file(dense_path, records)
    return dense_path


def main() -> None:
    """Replace the stage of the chosen mode, run ``skinnyrag run``, then write the dense run file."""
    # Read the mode, and refuse any command other than run.
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("mode", choices=MODES, help="the stage to leave out")
    parser.add_argument("skinnyrag_arguments", nargs=argparse.REMAINDER, help="-- then the skinnyrag run arguments")
    arguments = parser.parse_args()
    skinnyrag_arguments = [argument for argument in arguments.skinnyrag_arguments if argument != "--"]
    if not skinnyrag_arguments or skinnyrag_arguments[0] != "run":
        parser.error("give the skinnyrag run arguments after --, for example: -- run INDEX --questions ... --out ...")

    # Replace the stages of this mode for this process only, then run the library CLI.
    RetrievalPipeline._dense_search = recording_dense_search  # type: ignore[method-assign,assignment]
    if arguments.mode == "pool-order":
        RetrievalPipeline._score_candidates = pool_order_scores  # type: ignore[method-assign,assignment]
        skinnyrag_arguments = with_unused_decider(skinnyrag_arguments)
    else:
        RetrievalPipeline._requery = empty_requery  # type: ignore[method-assign,assignment]
    skinnyrag_main(skinnyrag_arguments)

    # Write the dense search alone next to the run file.
    dense_path = write_dense_run(skinnyrag_arguments)
    print(f"{arguments.mode} run written; dense search alone in {dense_path}")


if __name__ == "__main__":
    main()
