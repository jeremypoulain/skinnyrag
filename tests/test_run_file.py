"""The run workflow: reading question files and showing whole documents."""

import hashlib
import json

import pytest

from fakes import FakeGenerator
from skinnyrag import defaults
from skinnyrag.clients.generation import GeneratorSettings
from skinnyrag.eval.corpus_files import CorpusFiles
from skinnyrag.run_file import (
    AnswerOptions,
    RunRecords,
    _whole_documents,
    _without_credentials,
    add_answers,
    read_question_rows,
)
from skinnyrag.types import Passage


def test_read_question_rows_keep_a_falsy_id_number_lines_from_1_and_refuse_a_repeated_id(tmp_path):
    # Bug caught: query_id 0 replaced by the fallback, a fallback that counts lines from 0 while errors count
    # from 1, or a repeated query_id that is paid for in the run and only refused later by `skinnyrag eval`.
    path = tmp_path / "questions.jsonl"
    path.write_text(
        json.dumps({"query_id": 0, "question": "first?"}) + "\n" + json.dumps({"question": "second?"}) + "\n"
    )
    assert read_question_rows(path, None) == [("0", "first?"), ("question-2", "second?")]

    path.write_text("".join(json.dumps({"id": "q1", "question": text}) + "\n" for text in ("a?", "b?")))
    with pytest.raises(ValueError, match="line 2 repeats query_id 'q1' of line 1"):
        read_question_rows(path, None)


def test_read_question_rows_refuses_an_empty_id_and_names_json_errors_by_line(tmp_path):
    # Bug caught: an empty query_id written to the run file and refused only by eval, or a JSON error that
    # does not say which line of which file is broken.
    path = tmp_path / "questions.jsonl"
    path.write_text(json.dumps({"query_id": "", "question": "q?"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1 has an empty query_id"):
        read_question_rows(path, None)

    path.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1 is not valid JSON"):
        read_question_rows(path, None)


def test_read_question_rows_refuses_an_unknown_split_even_without_a_split_filter(tmp_path):
    # Bug caught: a paid run over a question file with an unknown split, that `skinnyrag eval` then refuses.
    path = tmp_path / "questions.jsonl"
    path.write_text(json.dumps({"query_id": "q1", "question": "q?", "split": "train"}) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="split 'train'"):
        read_question_rows(path, None)


def test_whole_documents_show_each_source_document_once_in_rank_order(tmp_path):
    # Bug caught: a document split into two chunks shown twice or as its first chunk only (HippoRAG 2 shows the
    # whole paragraph), documents reordered, or a corpus file of another version used without an error.
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    texts = {"a.md": "# A\n\nFirst part. Second part.\n", "b.md": "# B\n\nOther.\n"}
    for name, text in texts.items():
        (corpus_dir / name).write_text(text, encoding="utf-8")
    versions = {name: hashlib.sha256(text.encode()).hexdigest()[:16] for name, text in texts.items()}
    chunks = [
        Passage("a-2", "Second part.\n", "a.md", versions["a.md"], 18, 31),
        Passage("b-1", "# B\n\nOther.\n", "b.md", versions["b.md"], 0, 13),
        Passage("a-1", "# A\n\nFirst part. ", "a.md", versions["a.md"], 0, 18),
    ]

    documents = _whole_documents(chunks, CorpusFiles(corpus_dir))
    assert [(document.passage_id, document.text) for document in documents] == [
        ("a-2", texts["a.md"]),
        ("b-1", texts["b.md"]),
    ]

    stale = [Passage("a-1", "x", "a.md", "0000000000000000", 0, 1)]
    with pytest.raises(ValueError, match="not the version the run was made from"):
        _whole_documents(stale, CorpusFiles(corpus_dir))


def test_add_answers_uses_a_generator_of_your_own_and_records_its_prompt():
    # Bug caught: add_answers opening a ChatClient for any generator, or the run file naming the default prompt
    # instead of the one the custom generator wrote its messages with.
    generator = FakeGenerator(text="Cats [1].", cited_passages=(0,))
    generator.prompt_version = "reader_v1"
    pool = [Passage(f"p{index}", f"text {index}", "doc.md", "1", index, index + 1) for index in range(3)]
    run = RunRecords(records=[{"query_id": "q1"}], pools=[pool])

    add_answers(AnswerOptions(generator=generator, passages=2), [("q1", "Which cat?")], run)

    assert [passage.passage_id for passage in generator.calls[0][1]] == ["p0", "p1"]
    record = run.records[0]
    assert (record["answer"], record["prompt_version"], record["passages"]) == ("Cats [1].", "reader_v1", 2)
    assert record["cited_passage_ids"] == ["p0"]
    assert record["endpoint"] is None


@pytest.mark.parametrize("make_generator", ["settings", "object"])
def test_answer_options_refuse_a_min_score_a_run_file_would_ignore(make_generator):
    # Bug caught: a run file answering every question while the user believes min_score made the weak ones
    # abstain, so the scores of the run are not what they configured.
    if make_generator == "settings":
        generator = GeneratorSettings(provider="openrouter", model="m", min_score=0.5)
    else:
        generator = FakeGenerator()
        generator.min_score = 0.5
    with pytest.raises(ValueError, match="min_score"):
        AnswerOptions(generator=generator, passages=2)


@pytest.mark.parametrize(
    ("url", "recorded"),
    [
        ("https://user:secret@api.example.com/v1?api_key=secret#part", "https://api.example.com/v1"),
        ("http://127.0.0.1:30000/v1", "http://127.0.0.1:30000/v1"),
        ("http://[::1]:8000/v1", "http://[::1]:8000/v1"),
    ],
)
def test_the_recorded_endpoint_drops_credentials_and_keeps_host_port_and_path(url, recorded):
    # Bug caught: a key in the URL (user:password or ?api_key=) written to a run file that people share, or two
    # servers on one host told apart only by the port recorded as the same endpoint.
    assert _without_credentials(url) == recorded


def test_the_endpoint_comes_from_the_settings_or_from_a_generator_of_your_own():
    # Bug caught: a named provider recorded with no URL, or a custom generator's endpoint ignored or not checked.
    settings = GeneratorSettings(provider="openai_compatible", model="m", base_url="http://127.0.0.1:30000/v1")
    named = GeneratorSettings(provider="opencode_go", model="m")
    generator = FakeGenerator()
    generator.endpoint = "https://user:secret@my.example/v1"

    assert AnswerOptions(generator=settings, passages=2).endpoint == "http://127.0.0.1:30000/v1"
    assert AnswerOptions(generator=named, passages=2).endpoint == defaults.OPENCODE_GO_BASE_URL
    assert AnswerOptions(generator=generator, passages=2).endpoint == "https://my.example/v1"
    generator.endpoint = ""
    with pytest.raises(ValueError, match="endpoint"):
        AnswerOptions(generator=generator, passages=2)
