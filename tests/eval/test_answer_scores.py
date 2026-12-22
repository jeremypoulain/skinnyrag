"""Answer scoring: the text scored per prompt, the passages shown rebuilt from the pool, and the run summary."""

import hashlib
import json

import pytest

from skinnyrag.eval.answer_scores import (
    RunAnswer,
    extract_answer,
    read_answers,
    score_answers,
    summarize_answers,
)
from skinnyrag.eval.runs import EvalQuestion, GoldFact, GoldSpan, RankedSpan

DOCUMENT_BYTES = b"# Gold\r\n\r\nThe capital is Paris.\r\n"
DOCUMENT_VERSION = hashlib.sha256(DOCUMENT_BYTES).hexdigest()[:16]


def _answer(query_id: str, text: str, *, passages: int = 2, abstained: bool = False, **fields) -> RunAnswer:
    """One answer of a rag_v1 run, with no citation error and a normal stop unless overridden."""
    values = {"prompt_version": "rag_v1", "citation_error": False, "finish_reason": "stop", "failed": False, **fields}
    return RunAnswer(query_id=query_id, text=text, passages=passages, abstained=abstained, **values)


def _span(source_id: str, start: int = 0, end: int = 10) -> RankedSpan:
    """One ranked passage of the gold document version."""
    return RankedSpan(f"p-{source_id}-{start}", source_id, DOCUMENT_VERSION, start, end)


@pytest.mark.parametrize(
    ("prompt_version", "text", "abstained", "expected"),
    [
        ("rag_v1", "Paris [1][2].", False, "Paris."),
        ("rag_v1", "Insufficient evidence.", True, ""),
        ("reader_v1", "  Paris [1]\n", False, "Paris [1]"),
        ("hipporag_qa_v1", "Paris is the capital. \nAnswer: Paris.", False, "Paris."),
        ("hipporag_qa_v1", "Answer: Paris. Answer: Lyon.", False, "Paris."),
        ("hipporag_qa_v1", " No marker here.", False, " No marker here."),
        ("hyperaddress_qa_v1", " Paris\nBecause the passage says so.", False, "Paris"),
    ],
)
def test_extract_answer_strips_citations_of_cited_prompts_and_scores_an_abstention_as_empty(
    prompt_version, text, abstained, expected
):
    # Bug caught: "[1]" left in a cited answer (EM 0 on a right answer), the abstention sentence scored as an
    # answer, brackets removed from a short-answer reply where they are part of the answer, or a HippoRAG reply
    # parsed unlike HippoRAG 2 (the text after the first "Answer:" only; the whole reply when there is none), or a
    # HyperAddress reply scored beyond its first line.
    answer = _answer("q", text, abstained=abstained, prompt_version=prompt_version)
    assert extract_answer(answer) == expected


def test_extract_answer_refuses_an_unknown_prompt_version():
    # Bug caught: a new prompt scored on its raw reply, "Thought: ... Answer: X", with no error.
    with pytest.raises(ValueError, match="cannot score answers of prompt version 'other_v1'"):
        extract_answer(_answer("q", "x", prompt_version="other_v1"))


def test_read_answers_is_empty_for_a_retrieval_run_and_refuses_a_partly_generated_run(tmp_path):
    # Bug caught: a run cut halfway through generation averaged over the questions it reached.
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps({"query_id": "q1", "ranked": []}) + "\n", encoding="utf-8")
    assert read_answers(path) == {}

    answered = {"query_id": "q2", "ranked": [], "answer": "x", "prompt_version": "rag_v1", "passages": 5}
    path.write_text(json.dumps({"query_id": "q1", "ranked": []}) + "\n" + json.dumps(answered) + "\n")
    with pytest.raises(ValueError, match="1 lines hold an answer and 1 do not"):
        read_answers(path)


def test_score_answers_reads_evidence_only_in_the_passages_shown_and_splits_abstentions(tmp_path):
    # Bug caught: evidence looked up in the whole pool instead of the first `passages` entries, an abstention
    # scored as an answer in the "without abstentions" means, or the two suspicious counts swapped.
    gold_span = GoldSpan("gold.md", DOCUMENT_VERSION, 0, 10)
    facts = (GoldFact("f1", ((gold_span,),)),)
    questions = [EvalQuestion(query_id, "dev", facts) for query_id in ("shown", "late", "abstain")]
    rankings = {
        "shown": (_span("gold.md"), _span("other.md")),
        "late": (_span("other.md"), _span("other.md", 20, 30), _span("gold.md")),  # gold at rank 3 of 2 shown
        "abstain": (_span("gold.md"),),
    }
    answers = {
        "shown": _answer("shown", "Paris [1]."),
        "late": _answer("late", "London [1]."),
        "abstain": _answer("abstain", "Insufficient evidence.", abstained=True),
    }
    gold = {"shown": ("Paris",), "late": ("Paris",), "abstain": ("Paris",)}

    scores = score_answers(questions, rankings, answers, gold, corpus_dir=None)
    assert [score.evidence_shown for score in scores] == [True, False, True]
    assert [score.exact_match for score in scores] == [1, 0, 0]

    summary = summarize_answers(scores)
    assert summary.exact_match is not None
    assert summary.exact_match.mean == pytest.approx(1 / 3)
    assert summary.answered_exact_match == pytest.approx(1 / 2)
    assert (summary.abstentions, summary.false_abstentions, summary.unsupported_answers) == (1, 1, 1)
    assert summary.answer_in_context is None
    assert summary.parse_failures == 0

    # A HippoRAG reply with no "Answer:" marker is still scored, on its whole text, and counted.
    answers["shown"] = _answer("shown", "Paris", prompt_version="hipporag_qa_v1")
    summary = summarize_answers(score_answers(questions, rankings, answers, gold, corpus_dir=None))
    assert (summary.parse_failures, summary.exact_match.mean if summary.exact_match else None) == (1, 1 / 3)


def test_a_failed_generation_scores_zero_and_is_counted_only_as_a_failure(tmp_path):
    # Bug caught: the generation_error line not read as a failure, a failed answer counted as a missing
    # "Answer:" marker or as an answer without evidence, or kept in the "without abstentions" means.
    path = tmp_path / "run.jsonl"
    common = {"ranked": [], "prompt_version": "hipporag_qa_v1", "passages": 1}
    rows = [
        {"query_id": "ok", "answer": "Answer: Paris", **common},
        {"query_id": "failed", "answer": "", "generation_error": "openrouter returned HTTP 403", **common},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    answers = read_answers(path)
    assert (answers["ok"].failed, answers["failed"].failed) == (False, True)

    gold_span = GoldSpan("gold.md", DOCUMENT_VERSION, 0, 10)
    facts = (GoldFact("f1", ((gold_span,),)),)
    questions = [EvalQuestion(query_id, "dev", facts) for query_id in ("ok", "failed")]
    rankings = {"ok": (_span("gold.md"),), "failed": (_span("other.md"),)}
    gold = {"ok": ("Paris",), "failed": ("Paris",)}
    summary = summarize_answers(score_answers(questions, rankings, answers, gold, corpus_dir=None))

    assert summary.exact_match is not None
    assert summary.exact_match.mean == pytest.approx(1 / 2)
    assert summary.answered_exact_match == pytest.approx(1.0)
    assert (summary.generation_failures, summary.parse_failures, summary.unsupported_answers) == (1, 0, 0)


def test_answer_in_context_cuts_the_corpus_file_as_the_indexer_and_refuses_another_version(tmp_path):
    # Bug caught: offsets applied to the file with its CRLF line endings (a shifted cut that misses the
    # answer), or a corpus prepared again after the run scored without a word.
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "gold.md").write_bytes(DOCUMENT_BYTES)
    text = DOCUMENT_BYTES.decode().replace("\r\n", "\n")
    start = text.index("Paris")
    question = EvalQuestion("q", "dev", ())
    rankings = {"q": (_span("gold.md", start, start + 5),)}
    answers = {"q": _answer("q", "Lyon [1].")}

    scores = score_answers([question], rankings, answers, {"q": ("Paris",)}, corpus_dir)
    assert scores[0].answer_in_context is True
    assert summarize_answers(scores).answer_in_context == 1.0

    (corpus_dir / "gold.md").write_bytes(DOCUMENT_BYTES + b"edited\n")
    with pytest.raises(ValueError, match="not the version the run was made from"):
        score_answers([question], rankings, answers, {"q": ("Paris",)}, corpus_dir)


@pytest.mark.parametrize(("prompt_version", "shown"), [("hipporag_qa_v1", True), ("rag_v1", False)])
def test_evidence_of_a_whole_document_prompt_is_read_in_the_whole_document(prompt_version, shown):
    # Bug caught: a hipporag_qa_v1 answer judged on the chunk span while the model read the whole document, so a
    # gold fact in the same document but outside the chunk counts as "not shown".
    gold_span = GoldSpan("gold.md", DOCUMENT_VERSION, 20, 30)
    question = EvalQuestion("q", "dev", (GoldFact("f1", ((gold_span,),)),))
    rankings = {"q": (_span("gold.md", 0, 10),)}
    answers = {"q": _answer("q", "Answer: Paris", prompt_version=prompt_version)}
    scores = score_answers([question], rankings, answers, {"q": ("Paris",)}, corpus_dir=None)
    assert scores[0].evidence_shown is shown


@pytest.mark.parametrize(("prompt_version", "shown"), [("hipporag_qa_v1", True), ("rag_v1", False)])
def test_a_whole_document_prompt_shows_the_next_document_when_two_chunks_share_one(prompt_version, shown):
    # Bug caught: two chunks of one document taking two of the --passages places, so the reader saw one document
    # fewer than HippoRAG 2 and HyperAddress show, and the gold document just below was judged "not shown".
    gold_span = GoldSpan("gold.md", DOCUMENT_VERSION, 0, 5)
    question = EvalQuestion("q", "dev", (GoldFact("f1", ((gold_span,),)),))
    rankings = {"q": (_span("other.md", 0, 10), _span("other.md", 10, 20), _span("gold.md", 0, 10))}
    answers = {"q": _answer("q", "Answer: Paris", passages=2, prompt_version=prompt_version)}
    scores = score_answers([question], rankings, answers, {"q": ("Paris",)}, corpus_dir=None)
    assert scores[0].evidence_shown is shown
