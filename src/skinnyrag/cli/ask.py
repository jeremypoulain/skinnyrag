"""The ``ask`` command: one question, a generated answer from the ranked passages, with its sources.

By default the answer is printed as text, followed by the passages it cites. ``--json`` prints the whole answer as
one JSON line. ``--show-context`` prints what the model would receive and makes no call to a chat provider, so it
needs no ``--provider``, ``--model`` or generation key.
"""

import argparse
import json
from dataclasses import asdict

from skinnyrag import defaults
from skinnyrag.answers import AnswerContext, ContextBlock, assemble_context
from skinnyrag.cli._help import add_command
from skinnyrag.cli._options import add_endpoint_arguments, add_generation_arguments, generator_settings, open_rag
from skinnyrag.types import Answer, Hit

__all__ = ["add_parser", "run_ask"]


def add_parser(subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Declare the ``ask`` command.

    :param subparsers: The subcommand group of the main parser.
    """
    # ask: one question, a generated answer and its sources.
    ask_parser = add_command(
        subparsers,
        "ask",
        summary="answer one question with a chat model, from the passages found",
        usage="INDEX_DIR QUESTION --embedder URL_OR_ROUTE --decider URL_OR_ROUTE --provider NAME "
        "--model NAME [options]",
        details="""\
Search one question, then ask a chat model to answer it from the passages, with citations. The chat call is paid
on most providers. To get the passages only, use skinnyrag search.

Prints the answer, then the passages it cites. With --json, prints one JSON object instead: answer, abstained,
citations, usage with cost_usd, and more. When the passages don't hold the answer, the answer is
"Insufficient evidence." and abstained is true.""",
        examples="""\
  skinnyrag ask my_index "Who directed the sequel?" --embedder openrouter --decider openrouter \\
    --provider openrouter --model openai/gpt-4o-mini --json
  skinnyrag ask my_index "Who directed the sequel?" --embedder openrouter --decider openrouter --show-context""",
    )
    ask_parser.add_argument("index_dir", metavar="INDEX_DIR", help="index directory built by skinnyrag index")
    ask_parser.add_argument("question", metavar="QUESTION", help="the question, in quotes")
    add_generation_arguments(ask_parser, "--provider and --model are required, except with --show-context.")
    ask_parser.add_argument(
        "--min-score",
        metavar="SCORE",
        type=float,
        default=None,
        help="abstain without a call when the best Decider score of the passages is below this value",
    )
    ask_parser.add_argument(
        "--show-context",
        action="store_true",
        help="print what the chat model would receive and stop: no chat call, so no --provider, --model or chat key",
    )
    ask_parser.add_argument("--json", action="store_true", help="print the result as one JSON object")
    ask_parser.add_argument("--trace", action="store_true", help="also print the stage timings, as a last JSON line")
    add_endpoint_arguments(ask_parser)
    ask_parser.set_defaults(handler=run_ask)


def _shown_blocks(answer: Answer) -> dict[str, ContextBlock]:
    """Return the block the model saw for each shown passage id, rebuilt from the hits in rank order."""
    blocks = assemble_context([hit.passage for hit in answer.hits])
    return {answer.hits[block.passage_index].passage.passage_id: block for block in blocks}


def _source_line(block: ContextBlock, hit: Hit) -> str:
    """Render one cited passage as ``[n] source:start-end  extract``, with the spans and text the model saw."""
    spans = ", ".join(f"{start}-{end}" for start, end in block.spans)
    # Show the first 160 characters of the passage, on one line.
    extract = " ".join(block.text.split())[:160]
    return f"[{block.number}] {hit.passage.source_id}:{spans}  {extract}"


def _answer_as_dict(answer: Answer) -> dict[str, object]:
    """Render one answer as a JSON-ready dictionary.

    :param answer: Answer to render.
    :return: Dictionary with the text, abstention and citations, provider, model, finish reason and usage.
    """
    blocks = _shown_blocks(answer)
    return {
        "answer": answer.text,
        "abstained": answer.abstained,
        "citation_error": answer.citation_error,
        "top_score": answer.top_score,
        "citations": [
            {
                "number": blocks[hit.passage.passage_id].number if hit.passage.passage_id in blocks else None,
                "rank": hit.rank,
                "passage_id": hit.passage.passage_id,
                "source_id": hit.passage.source_id,
                "start": hit.passage.start,
                "end": hit.passage.end,
            }
            for hit in answer.citations
        ],
        "provider": answer.provider,
        "model": answer.model,
        "served_model": answer.served_model,
        "served_provider": answer.served_provider,
        "finish_reason": answer.finish_reason,
        "truncated": answer.truncated,
        "usage": {
            "input_tokens": answer.usage.input_tokens,
            "output_tokens": answer.usage.output_tokens,
            "reasoning_tokens": answer.usage.reasoning_tokens,
            "cost_usd": answer.usage.cost_usd,
        },
    }


def _context_as_dict(context: AnswerContext) -> dict[str, object]:
    """Render what the model would receive as a JSON-ready dictionary."""
    return {
        "question": context.question,
        "prompt_version": context.prompt_version,
        "estimated_tokens": context.estimated_tokens,
        "blocks": [
            {
                "number": block.number,
                "rank": context.hits[block.passage_index].rank,
                "passage_id": context.hits[block.passage_index].passage.passage_id,
                "source_id": context.hits[block.passage_index].passage.source_id,
                "spans": [list(span) for span in block.spans],
                "text": block.text,
            }
            for block in context.blocks
        ],
        "messages": [{"role": role, "content": content} for role, content in context.messages],
    }


def _print_context(context: AnswerContext, as_json: bool) -> None:
    """Print the messages the model would receive, then the source of each numbered passage."""
    if as_json:
        print(json.dumps(_context_as_dict(context), ensure_ascii=False))
        return
    for role, content in context.messages:
        print(f"--- {role} ---")
        print(content)
    if not context.messages:
        print(f"No passage to show: {defaults.ABSTENTION_TEXT!r} would be returned without a call.")
    for block in context.blocks:
        hit = context.hits[block.passage_index]
        spans = ", ".join(f"{start}-{end}" for start, end in block.spans)
        print(f"[{block.number}] {hit.passage.source_id}:{spans}")
    print(f"Estimated size: {context.estimated_tokens} tokens (characters / 4, not a tokenizer count).")


def _print_answer(answer: Answer) -> None:
    """Print the answer text, then each cited passage with its source span and the start of its text."""
    print(answer.text)
    if not answer.citations:
        return
    blocks = _shown_blocks(answer)
    print()
    print("Sources:")
    for hit in answer.citations:
        if hit.passage.passage_id in blocks:
            print(_source_line(blocks[hit.passage.passage_id], hit))


def run_ask(arguments: argparse.Namespace) -> int:
    """Run one question and print its answer, or only the context with ``--show-context``.

    :param arguments: Parsed ``ask`` arguments.
    :return: The exit code, 0 on success.
    :raises ValueError: ``--provider`` or ``--model`` is missing without ``--show-context``.
    """
    # Show the context only: no generator, so no provider, model or key is needed.
    if arguments.show_context:
        with open_rag(arguments) as rag:
            _print_context(
                rag.build_context(arguments.question, prompt_version=arguments.prompt_version), arguments.json
            )
        return 0

    # Answer: open the chain with the generation provider, then print the answer and its sources.
    if arguments.provider is None or arguments.model is None:
        raise ValueError("ask needs --provider and --model to answer: give both, or use --show-context")
    generator = generator_settings(arguments)
    with open_rag(arguments, generator=generator) as rag:
        answer = rag.answer(arguments.question, trace=arguments.trace)
    if arguments.json:
        print(json.dumps(_answer_as_dict(answer), ensure_ascii=False))
    else:
        _print_answer(answer)
    if arguments.trace and answer.timings is not None:
        print(json.dumps({"timings": asdict(answer.timings)}))
    return 0
