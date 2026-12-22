"""Benchmark preparation rules, frozen against the benchmark rules on small hand-built inputs."""

import pytest

from skinnyrag.eval import _hotpotqa, _musique, _singlehop, _twowiki, prepare


@pytest.mark.parametrize(
    "prepare_facts",
    [
        lambda tmp_path: _musique.prepare(
            [
                [
                    {
                        "id": "2hop__1",
                        "question": "Q?",
                        "answer": ["A"],
                        "question_decomposition": [],
                        "paragraphs": [{"is_supporting": True, "title": "T", "paragraph_text": ""}],
                    }
                ],
                [{"title": "T", "text": ""}],
            ],
            tmp_path / "musique-corpus",
            split="test",
        ),
        lambda tmp_path: _singlehop.prepare(
            "popqa",
            [
                [
                    {
                        "id": 7,
                        "question": "Q?",
                        "obj": "Obj",
                        "subj": "Subj",
                        "prop": "prop",
                        "paragraphs": [{"is_supporting": True, "title": "T", "text": ""}],
                    }
                ],
                [{"title": "T", "text": ""}],
            ],
            tmp_path / "singlehop-corpus",
            split="test",
        ),
    ],
)
def test_empty_passage_support_drops_the_question_instead_of_writing_an_invalid_fact(tmp_path, prepare_facts):
    # Bug caught: questions.jsonl written with an empty support list, which read_questions refuses.
    assert prepare_facts(tmp_path) == []


def test_twowiki_keeps_a_gold_passage_whose_sentence_index_does_not_exist(tmp_path):
    # Bug caught: the passage dropped from the gold facts, so a search that misses it still scores 1.
    context = [["A", ["One.", "Two."]], ["B", ["Three."]]]
    question = {
        "_id": "q",
        "question": "Q?",
        "answer": "Yes",
        "type": "comparison",
        "evidences": [],
        "supporting_facts": [["A", 5], ["B", 0]],
        "context": context,
    }
    corpus = [{"title": title, "text": " ".join(sentences)} for title, sentences in context]

    record = _twowiki.prepare([[question], corpus], tmp_path / "corpus", split="test")[0]

    # Any sentence of A credits A; B keeps its annotated sentence.
    spans = [[(span["start"], span["end"]) for span in alternative] for alternative in record["facts"][0]["support"]]
    assert spans == [[(5, 9)], [(10, 14)]]
    assert len(record["facts"]) == 2
    assert len(record["facts"][1]["support"]) == 1


def test_hotpotqa_query_ids_stay_unique_when_a_suffix_matches_another_raw_id():
    # Bug caught: duplicate raw ids q and q-2 colliding after the duplicate suffix is added.
    questions = [
        {
            "_id": "q",
            "question": "Q1?",
            "answer": "A1",
            "type": "bridge",
            "level": "easy",
            "supporting_facts": [["T", 0]],
            "context": [["T", ["S one."]]],
        },
        {
            "_id": "q-2",
            "question": "Q2?",
            "answer": "A2",
            "type": "bridge",
            "level": "easy",
            "supporting_facts": [["T", 0]],
            "context": [["T", ["S one."]]],
        },
    ]
    questions.append(dict(questions[0]))
    corpus = {"T": ["S one."]}
    paragraphs = _hotpotqa._build_corpus(corpus)

    records = _hotpotqa._build_records(questions, corpus, paragraphs, split="test")

    assert [record["query_id"] for record in records] == ["hotpotqa-q", "hotpotqa-q-2", "hotpotqa-q-3"]


def _hotpotqa_raw(corpus: object) -> list[object]:
    """One HotpotQA question whose second sentence starts with its own space, as in the release."""
    questions = [
        {
            "_id": "q1",
            "question": "Who?",
            "answer": "A",
            "type": "bridge",
            "level": "easy",
            "supporting_facts": [["T", 1]],
            "context": [["T", ["First one.", " Second one."]]],
        }
    ]
    return [questions, corpus]


def test_hotpotqa_keeps_the_release_passage_text_and_points_spans_at_each_sentence(tmp_path):
    # Bug caught: sentences joined with a space (a double space after each one, so the passage differs from the
    # HippoRAG 2 text the reader sees), or sentence offsets that drift by one character per sentence.
    corpus_dir = tmp_path / "corpus"
    raw_files = _hotpotqa_raw([{"idx": 0, "title": "T", "text": "First one. Second one."}])

    records = _hotpotqa.prepare(raw_files, corpus_dir, split="test")

    (path,) = corpus_dir.glob("*.md")
    text = path.read_text(encoding="utf-8")
    assert text == "# T\n\nFirst one. Second one.\n"
    spans = [alternative[0] for alternative in records[0]["facts"][0]["support"]]
    assert [text[span["start"] : span["end"]] for span in spans] == ["First one.", "Second one."]


@pytest.mark.parametrize(
    ("corpus", "message"),
    [
        ({"T": ["First one.", " Second one."]}, "older copy"),
        ([{"idx": 0, "title": "T", "text": "First one.  Second one."}], "does not match its context"),
        ([{"idx": 0, "title": "U", "text": "First one. Second one."}], "does not match its context"),
        (
            [
                {"idx": 0, "title": "T", "text": "First one. Second one."},
                {"idx": 1, "title": "T", "text": "First one. Second one."},
            ],
            "duplicate corpus title",
        ),
    ],
)
def test_hotpotqa_refuses_a_corpus_that_is_not_the_hipporag2_release(tmp_path, corpus, message):
    # Bug caught: the old Zilliz copy, or a passage that differs from its question contexts, prepared silently.
    with pytest.raises(ValueError, match=message):
        _hotpotqa.prepare(_hotpotqa_raw(corpus), tmp_path / "corpus", split="test")


def _musique_gold(tmp_path) -> list[str]:
    """MuSiQue: answer plus answer_aliases, with a duplicate answer dropped."""
    question = {
        "id": "1hop1",
        "question": "Who?",
        "answer": "Answer",
        "answer_aliases": ["Alias", "Answer"],
        "question_decomposition": [],
    }
    return _musique._question_record(question, 0, "dev", [])["meta"]["gold_answers"]


def _twowiki_gold(tmp_path) -> list[str]:
    """2Wiki: the single answer."""
    questions = [
        {
            "_id": "q1",
            "question": "Who?",
            "answer": "Answer",
            "type": "bridge",
            "evidences": [],
            "context": [["T", ["Some text."]]],
            "supporting_facts": [["T", 0]],
        }
    ]
    corpus = [{"title": "T", "text": "Some text."}]
    records = _twowiki.prepare([questions, corpus], tmp_path / "2wiki-corpus", split="test")
    return records[0]["meta"]["gold_answers"]


def _hotpotqa_gold(tmp_path) -> list[str]:
    """HotpotQA: the single answer."""
    questions = [
        {
            "_id": "q1",
            "question": "Who?",
            "answer": "Answer",
            "type": "bridge",
            "level": "easy",
            "supporting_facts": [["T", 0]],
            "context": [["T", ["Some text."]]],
        }
    ]
    corpus = {"T": ["Some text."]}
    paragraphs = _hotpotqa._build_corpus(corpus)
    records = _hotpotqa._build_records(questions, corpus, paragraphs, split="test")
    return records[0]["meta"]["gold_answers"]


def _nq_gold(tmp_path) -> list[str]:
    """NQ: the whole reference list, in its order."""
    question = {"question": "Who?", "reference": ["Answer one", "Answer two"]}
    return _singlehop._meta("nq", question, 0, 1, "nq-0000")["gold_answers"]


def _popqa_gold(tmp_path) -> list[str]:
    """PopQA: obj plus the wiki title plus parsed possible_answers, with duplicates and an empty o_aliases."""
    question = {
        "id": 7,
        "question": "Who?",
        "obj": "United States",
        "subj": "Barack Obama",
        "prop": "P19",
        "o_wiki_title": "United States",
        "possible_answers": '["politician", "United States"]',
        "o_aliases": "",
    }
    return _singlehop._meta("popqa", question, 0, 1, "popqa-7")["gold_answers"]


@pytest.mark.parametrize(
    ("build_gold_answers", "expected"),
    [
        (_musique_gold, ["Answer", "Alias"]),
        (_twowiki_gold, ["Answer"]),
        (_hotpotqa_gold, ["Answer"]),
        (_nq_gold, ["Answer one", "Answer two"]),
        (_popqa_gold, ["United States", "politician"]),
    ],
)
def test_gold_answers_match_the_hipporag2_rule(tmp_path, build_gold_answers, expected):
    # Bug caught: a benchmark keeping the wrong answer set (missing aliases, or a single answer where the release
    # has a list), so EM/F1 would be compared against the wrong gold.
    assert build_gold_answers(tmp_path) == expected


@pytest.mark.parametrize(
    "possible_answers",
    ['["politician",', '{"answer": "politician"}', "[1, 2]"],
)
def test_popqa_malformed_possible_answers_is_an_error_naming_the_question_id(possible_answers):
    # Bug caught: a malformed JSON list silently dropped, or an error that does not say which question is broken.
    question = {
        "id": 7,
        "question": "Who?",
        "obj": "United States",
        "subj": "Barack Obama",
        "prop": "P19",
        "possible_answers": possible_answers,
    }
    with pytest.raises(ValueError, match="popqa-7"):
        _singlehop._meta("popqa", question, 0, 1, "popqa-7")


def test_gold_answers_move_to_their_own_records_and_leave_the_questions_unchanged():
    # Bug caught: gold_answers left inside questions.jsonl, which breaks its frozen bytes, or lists written
    # out of order or under the wrong query id.
    records: list[dict[str, object]] = [
        {"query_id": "q1", "meta": {"answer": "A", "gold_answers": ["A", "Alias"]}},
        {"query_id": "q2", "meta": {"answer": "B", "gold_answers": ["B"]}},
    ]

    gold_records = prepare._take_gold_answers(records)

    assert gold_records == [
        {"query_id": "q1", "gold_answers": ["A", "Alias"]},
        {"query_id": "q2", "gold_answers": ["B"]},
    ]
    assert records == [{"query_id": "q1", "meta": {"answer": "A"}}, {"query_id": "q2", "meta": {"answer": "B"}}]


def test_a_question_without_gold_answers_is_an_error_naming_it():
    # Bug caught: a builder that forgets the list, silently writing a question with no accepted answer.
    with pytest.raises(ValueError, match="'q1'"):
        prepare._take_gold_answers([{"query_id": "q1", "meta": {"answer": "A"}}])
