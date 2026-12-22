"""The draw of the dev and select questions: no leak into the test set, no overlap, the test type mix."""

import json
from collections import Counter

import pytest

from skinnyrag.eval import prepare as prepare_module
from skinnyrag.eval.prepare import prepare_benchmark
from skinnyrag.eval.question_sets import QuestionSet, _type_quotas, corpus_entries, draw_question_sets
from skinnyrag.eval.sources import Benchmark


def _hotpot(
    question_id: str,
    gold: list[str],
    distractors: list[str] = (),
    sentences: dict[str, list[str]] | None = None,
    **fields: object,
) -> dict[str, object]:
    """One hard HotpotQA bridge question: gold titles with one supporting sentence each, then distractors.

    ``fields`` replace top-level fields, such as ``type``, ``level`` or ``question``.
    """
    sentences = sentences or {}
    context = [[title, sentences.get(title, [f"{title} one.", f" {title} two."])] for title in [*gold, *distractors]]
    question = {
        "_id": question_id,
        "question": f"Question {question_id}?",
        "answer": "A",
        "type": "bridge",
        "level": "hard",
        "supporting_facts": [[title, 0] for title in gold],
        "context": context,
    }
    return {**question, **fields}


def _musique(question_id: str, gold: list[tuple[str, str]], distractors: list[tuple[str, str]] = ()) -> dict:
    """One MuSiQue-shaped question; passages are ``(title, text)`` pairs."""
    paragraphs = [{"title": t, "paragraph_text": x, "is_supporting": True} for t, x in gold]
    paragraphs += [{"title": t, "paragraph_text": x, "is_supporting": False} for t, x in distractors]
    return {
        "id": question_id,
        "question": f"Question {question_id}?",
        "answer": "A",
        "answer_aliases": [],
        "answerable": True,
        "question_decomposition": [],
        "paragraphs": paragraphs,
    }


def _ids(questions: list[dict[str, object]]) -> list[str]:
    """Source ids of questions, in the given order."""
    return [str(question.get("_id", question.get("id"))) for question in questions]


def _test_set() -> list[dict[str, object]]:
    """A one-question HotpotQA test set: gold Paris and Seine, distractor Lyon."""
    return [_hotpot("t1", ["Paris", "Seine"], ["Lyon"], question="Question t1?")]


@pytest.mark.parametrize(
    "candidate",
    [
        _hotpot("x", ["Paris"]),  # its gold passage is a test gold passage
        _hotpot("x", ["Lyon"]),  # its gold passage is a test distractor
        _hotpot("x", ["Rhone"], ["Seine"]),  # a test gold passage is among its distractors
        _hotpot("x", ["Rhone"], question="question T1"),  # the same question text as a test question
        _hotpot("t1", ["Rhone"]),  # the id of a test question
        _hotpot("x", ["Rhone"], level="medium"),  # not hard, unlike the HippoRAG 2 test set
        {**_hotpot("x", ["Rhone"]), "supporting_facts": [["Rhone", 5]]},  # a supporting sentence that is missing
    ],
)
def test_a_candidate_that_leaks_into_the_test_set_or_breaks_its_rules_is_never_drawn(candidate):
    # Bug caught: a dev or select question that shares a gold passage or its text with a test question.
    safe = [_hotpot(f"s{index}", [f"Safe{index}"]) for index in range(2)]
    drawn = draw_question_sets(Benchmark.HOTPOTQA, _test_set(), [candidate, *safe], size=1, seed=0)

    assert sorted(_ids(drawn.dev) + _ids(drawn.select)) == ["s0", "s1"]


def test_musique_passages_are_compared_by_title_and_text_not_title_alone():
    # Bug caught: comparing MuSiQue passages by title, which removes almost every 4-hop question, or by text
    # alone, which lets the same paragraph through under the test set.
    test = [_musique("2hop__1_2", [("US", "The US is large."), ("Ohio", "Ohio is a state.")])]
    same_title_other_text = _musique("2hop__3_4", [("US", "The US has 50 states."), ("Erie", "Erie is a lake.")])
    same_paragraph = _musique("2hop__5_6", [("Ohio", "Ohio is a state."), ("Iowa", "Iowa is a state.")])
    other = _musique("2hop__7_8", [("Maine", "Maine is cold."), ("Utah", "Utah is dry.")])

    drawn = draw_question_sets(Benchmark.MUSIQUE, test, [same_title_other_text, same_paragraph, other], size=1, seed=0)

    assert sorted(_ids(drawn.dev) + _ids(drawn.select)) == ["2hop__3_4", "2hop__7_8"]


def test_dev_and_select_share_no_gold_passage_in_either_direction():
    # Bug caught: a select question whose gold passage was tuned on in dev, which makes the selection biased.
    candidates = [
        _hotpot("a", ["A1", "A2"]),
        _hotpot("b", ["B1"], ["A1"]),  # a gold passage of "a" is among its distractors
        _hotpot("c", ["C1"]),
        _hotpot("d", ["D1"]),
    ]

    for seed in range(20):
        drawn = draw_question_sets(Benchmark.HOTPOTQA, _test_set(), candidates, size=1, seed=seed)
        dev_ids, select_ids = set(_ids(drawn.dev)), set(_ids(drawn.select))
        assert not dev_ids & select_ids
        assert not ({"a"} <= dev_ids and {"b"} <= select_ids)
        assert not ({"b"} <= dev_ids and {"a"} <= select_ids)


def test_a_question_never_appears_in_both_sets_under_another_id_or_twice_under_one_id():
    # Bug caught: the same question drawn into dev and select, written once with "?" and once without, or
    # under one id repeated in the source file.
    candidates = [
        _hotpot("a", ["A"], question="Same question?"),
        _hotpot("b", ["B"], question="same question"),
        _hotpot("c", ["C"]),
        _hotpot("c", ["D"]),
        _hotpot("e", ["E"]),
        _hotpot("f", ["F"]),
    ]

    for seed in range(20):
        drawn = draw_question_sets(Benchmark.HOTPOTQA, _test_set(), candidates, size=2, seed=seed)
        drawn_ids = _ids(drawn.dev) + _ids(drawn.select)
        assert len(drawn_ids) == len(set(drawn_ids))
        assert not {"a", "b"} <= set(drawn_ids)


def test_a_title_keeps_one_text_within_a_set():
    # Bug caught: two questions with different sentences for one 2Wiki title in one set, so the corpus build
    # refuses the set or keeps the wrong text for one of them.
    candidates = [
        _hotpot(f"q{index}", [f"Gold {index}"], ["Shared"], sentences={"Shared": [f"Text {index % 2}."]})
        for index in range(16)
    ]

    for seed in range(20):
        drawn = draw_question_sets(Benchmark.TWOWIKI, _test_set(), candidates, size=3, seed=seed)
        for drawn_set in (drawn.dev, drawn.select):
            contexts = [pair for question in drawn_set for pair in question["context"]]
            texts = {tuple(sentences) for title, sentences in contexts if title == "Shared"}
            assert len(texts) == 1


def test_each_set_copies_the_type_mix_of_the_test_set():
    # Bug caught: a dev set filled with the most common type, so its scores do not predict the test scores.
    test = [_hotpot("t1", ["T1"]), _hotpot("t2", ["T2"]), _hotpot("t3", ["T3"], type="comparison")]
    candidates = [_hotpot(f"b{index}", [f"B{index}"]) for index in range(10)]
    candidates += [_hotpot(f"c{index}", [f"C{index}"], type="comparison") for index in range(10)]

    drawn = draw_question_sets(Benchmark.HOTPOTQA, test, candidates, size=3, seed=0)

    for drawn_set in (drawn.dev, drawn.select):
        assert sorted(question["type"] for question in drawn_set) == ["bridge", "bridge", "comparison"]


@pytest.mark.parametrize(
    ("type_counts", "size", "expected"),
    [
        ({"a": 518, "b": 316, "c": 166}, 1000, {"a": 518, "b": 316, "c": 166}),
        ({"a": 1, "b": 1, "c": 1}, 2, {"a": 1, "b": 1, "c": 0}),  # equal remainders go by name
        ({"a": 2, "b": 1}, 1, {"a": 1, "b": 0}),  # equal remainders go to the larger type first
    ],
)
def test_type_quotas_add_up_to_the_size_and_break_ties_by_a_fixed_rule(type_counts, size, expected):
    # Bug caught: quotas that lose a question to rounding, or a tie broken by dict order.
    quotas = _type_quotas(Counter(type_counts), size)

    assert dict(quotas) == expected
    assert sum(quotas.values()) == size


def test_the_draw_depends_on_the_seed_only_not_on_the_file_order():
    # Bug caught: a draw that changes when the source file is reordered, so two machines get different sets.
    candidates = [_hotpot(f"q{index:02d}", [f"G{index}"]) for index in range(30)]

    first = draw_question_sets(Benchmark.HOTPOTQA, _test_set(), candidates, size=5, seed=3)
    reordered = draw_question_sets(Benchmark.HOTPOTQA, _test_set(), candidates[::-1], size=5, seed=3)
    other_seed = draw_question_sets(Benchmark.HOTPOTQA, _test_set(), candidates, size=5, seed=4)

    assert sorted(_ids(first.dev)) == sorted(_ids(reordered.dev))
    assert sorted(_ids(first.select)) == sorted(_ids(reordered.select))
    assert _ids(first.dev) != _ids(other_seed.dev)
    assert _ids(first.dev) == sorted(_ids(first.dev))  # returned in source order


def test_too_few_candidates_is_an_error_naming_the_set_and_the_type():
    # Bug caught: a short select set written silently, with a type mix unlike the test set.
    candidates = [_hotpot("a", ["A"]), _hotpot("b", ["B"]), _hotpot("c", ["C"])]

    with pytest.raises(ValueError, match=r"select set: missing \{'bridge': 1\}"):
        draw_question_sets(Benchmark.HOTPOTQA, _test_set(), candidates, size=2, seed=0)


@pytest.mark.parametrize("benchmark", [Benchmark.NQ, Benchmark.POPQA])
def test_single_hop_benchmarks_are_refused(benchmark):
    # Bug caught: a dev set drawn for NQ or PopQA, which the protocol keeps as never-tuned test benchmarks.
    with pytest.raises(ValueError, match="only test questions"):
        draw_question_sets(benchmark, [], [], size=1, seed=0)


@pytest.mark.parametrize(
    ("benchmark", "expected_text"),
    [(Benchmark.HOTPOTQA, "A one. A two."), (Benchmark.TWOWIKI, "A one.  A two.")],
)
def test_corpus_entries_are_the_union_of_passages_joined_like_hipporag2(benchmark, expected_text):
    # Bug caught: a corpus with duplicated passages, or sentences joined so the text differs from HippoRAG 2.
    questions = [_hotpot("a", ["A"], ["B"]), _hotpot("b", ["C"], ["A"])]

    entries = corpus_entries(benchmark, questions)

    assert [entry["title"] for entry in entries] == ["A", "B", "C"]
    assert entries[0]["text"] == expected_text


def test_prepare_writes_the_select_set_with_its_own_corpus(tmp_path, monkeypatch):
    # Bug caught: --set select writing the dev questions, the wrong split name, or the test corpus.
    test = [_hotpot("t1", ["T1"], ["T2"])]
    test_corpus = [{"title": "T1", "text": "T1 one. T1 two."}, {"title": "T2", "text": "T2 one. T2 two."}]
    source = [_hotpot(f"q{index}", [f"G{index}"], [f"D{index}"]) for index in range(4)]
    (tmp_path / "hotpotqa.json").write_text(json.dumps(test), encoding="utf-8")
    (tmp_path / "hotpotqa_corpus.json").write_text(json.dumps(test_corpus), encoding="utf-8")
    (tmp_path / "hotpot_dev_distractor_v1.json").write_text(json.dumps(source), encoding="utf-8")
    monkeypatch.setattr(prepare_module, "verify_sources", lambda *args, **kwargs: None)
    drawn = draw_question_sets(Benchmark.HOTPOTQA, test, source, size=2, seed=0)

    report = prepare_benchmark(
        Benchmark.HOTPOTQA, tmp_path, tmp_path / "out", question_set=QuestionSet.SELECT, size=2, seed=0
    )

    records = [json.loads(line) for line in (tmp_path / "out" / "questions.jsonl").read_text().splitlines()]
    assert [record["query_id"] for record in records] == [f"hotpotqa-{qid}" for qid in _ids(drawn.select)]
    assert {record["split"] for record in records} == {"select"}
    assert (report.question_set, report.questions, report.documents) == ("select", 2, 4)
