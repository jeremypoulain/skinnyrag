"""Prompt files: a wrong path or a renamed placeholder breaks generation silently."""

import hashlib
import json

import pytest

from skinnyrag.prompts import (
    hipporag_document,
    load_prompt,
    render_hipporag_messages,
    render_hyperaddress_messages,
    render_rag_messages,
    render_reader_message,
)


def test_reader_prompt_loads_from_the_package_file():
    # Bug caught: reading a missing file, or a file whose placeholders no longer match the renderer.
    template = load_prompt("reader_v1")
    assert "{passages}" in template
    assert "{question}" in template


def test_render_reader_message_numbers_passages_and_fills_the_template():
    # Bug caught: passages numbered from 0, joined without blank lines, a trailing newline added, or the
    # "Passages:" block kept for a closed-book (empty) context.
    # Both expected strings were computed with the reference reader check (run_reader.build_user_message).
    assert render_reader_message("reader_v1", "Who wrote it?", ["First passage.", " Second passage. "]) == (
        "Passages:\n[1] First passage.\n\n[2] Second passage.\n\n"
        "Question: Who wrote it?\n\n"
        "Answer with a short answer (a few words), no explanation."
    )
    assert render_reader_message("reader_v1", "Who wrote it?", []) == (
        "Question: Who wrote it?\n\nAnswer with a short answer (a few words), no explanation."
    )


@pytest.mark.parametrize("bad_version", ["reader_v99", "", "../reader_v1", "prompts/reader_v1"])
def test_unknown_or_escaping_prompt_version_is_refused(bad_version: str):
    # Bug caught: returning an empty prompt for a typo in the version name, or a version with a
    # path separator reading a file outside prompts/.
    with pytest.raises(ValueError, match="unknown prompt version"):
        load_prompt(bad_version)


def test_rag_messages_split_the_file_and_wrap_numbered_passages():
    # Bug caught: the "=====" line leaking into a message, passages sent without delimiters or numbers (so [n]
    # cannot be cited), or a placeholder inside a passage or the question rewritten by the second replacement.
    system_message, user_message = render_rag_messages(
        "rag_v1", "Who? {passages}", [(1, "Text with {question}."), (2, "Second.")]
    )

    assert "=====" not in system_message
    assert "=====" not in user_message
    assert "Insufficient evidence." in system_message
    assert user_message == (
        '<passages>\n<passage number="1">\nText with {question}.\n</passage>\n'
        '<passage number="2">\nSecond.\n</passage>\n</passages>\n\nQuestion: Who? {passages}'
    )


def test_hipporag_messages_are_byte_identical_to_hipporag_2():
    # Bug caught: any byte of HippoRAG 2's QA prompt changed (its "$$94" rendered as "$94" by string.Template,
    # the trailing "Thought: " space, the blank line after each document), or a placeholder inside a document or
    # the question filled again. The hash was computed with HippoRAG 2's own template and prompt_user loop
    # (rag_qa_musique.py and HippoRAG.qa at commit d5c8329) on these inputs.
    documents = ["Title A\nText A says $5 {question}.", "Title B\nText B."]
    messages = render_hipporag_messages("hipporag_qa_v1", "Who wrote {passages}?", documents)
    assert [message["role"] for message in messages] == ["system", "user", "assistant", "user"]
    assert messages[3]["content"].endswith("Question: Who wrote {passages}?\nThought: ")
    digest = hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()
    assert digest == "062ff8b8f92a1d08c2bb3cc6e67e5fe0b7270262c17847a1bf44b7e176305064"


def test_reader_message_keeps_a_placeholder_written_inside_a_passage():
    # Bug caught: "{question}" inside a passage replaced by the question, which the benchmark reader check
    # (it joins the parts with no template) never does, so the message and its cache key would differ.
    message = render_reader_message("reader_v1", "Who?", ["Docs: use {question} in templates."])
    assert message.startswith("Passages:\n[1] Docs: use {question} in templates.\n\nQuestion: Who?")


def test_hyperaddress_messages_are_byte_identical_to_hyperaddress():
    # Bug caught: any byte of HyperAddress's QA prompt changed (the system sentence, the blank line between
    # documents, "Answer:" with no trailing space), or a placeholder inside a document or the question filled
    # again. The hash was computed with HyperAddress's own messages() (HyperAddress-dev analysis/answer.py at
    # commit 92912c9) on these inputs.
    documents = ["Title A\nText A says $5 {question}.", "Title B\nText B."]
    messages = render_hyperaddress_messages("hyperaddress_qa_v1", "Who wrote {passages}?", documents)
    assert messages[1]["content"].endswith("\n\nQuestion: Who wrote {passages}?\nAnswer:")
    digest = hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()
    assert digest == "f337a6494efacc01d557f763988e5a6c7d575615ee51aa4e2e97dcfc6c198575"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("# Southampton\n\nThe University was founded in 1862.\n", "Southampton\nThe University was founded in 1862."),
        ("# Title\n\nFirst part.\n\nSecond part.", "Title\nFirst part.\n\nSecond part."),
        ("  a later chunk, with no heading\n", "a later chunk, with no heading"),
        ("# Two\nline heading\n\nbody", "# Two\nline heading\n\nbody"),
    ],
)
def test_hipporag_document_writes_the_title_a_newline_then_the_text(text, expected):
    # Bug caught: the "# " heading or the blank line kept (HippoRAG writes "title\ntext"), the final newline of
    # the corpus file kept, or blank lines inside the body removed.
    assert hipporag_document(text) == expected
