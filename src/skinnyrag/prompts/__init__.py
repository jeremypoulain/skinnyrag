"""Every prompt of SkinnyRAG, read from versioned text files in ``skinnyrag/prompts/``.

A prompt file is never edited once released: a change creates a new version (``reader_v2.txt``), so past
runs stay reproducible. Templates use ``{passages}`` and ``{question}`` placeholders, filled in one pass, so
braces in passages or questions are never interpreted.

This module also says what each prompt version needs (numbered blocks and citations, whole documents, or a short
answer) and builds the chat messages of one question with :func:`build_messages`. The chat client only sends them.
"""

import re
from collections.abc import Sequence
from functools import cache
from pathlib import Path

from skinnyrag import defaults
from skinnyrag.answers import ContextBlock, assemble_context
from skinnyrag.types import Passage

__all__ = [
    "CITED_PROMPT_VERSIONS",
    "SHORT_ANSWER_PROMPT_VERSIONS",
    "WHOLE_DOCUMENT_PROMPT_VERSIONS",
    "build_messages",
    "hipporag_document",
    "load_prompt",
    "render_hipporag_messages",
    "render_hyperaddress_messages",
    "render_rag_messages",
    "render_reader_message",
]

SHORT_ANSWER_PROMPT_VERSIONS = frozenset({defaults.READER_PROMPT_VERSION})
"""Prompt versions whose whole reply is the short answer."""

CITED_PROMPT_VERSIONS = frozenset({defaults.RAG_PROMPT_VERSION})
"""Prompt versions that number the passages, cite them as [n] and may abstain; the others are short-answer prompts."""

WHOLE_DOCUMENT_PROMPT_VERSIONS = frozenset({defaults.HIPPORAG_PROMPT_VERSION, defaults.HYPERADDRESS_PROMPT_VERSION})
"""Prompt versions that show whole documents (HippoRAG 2 paragraphs), as the systems they copy do: ``run --generate``
gives them the whole source document of each passage shown, once, instead of the chunk."""

_PART_SEPARATOR = "\n=====\n"
"""Line that splits a chat prompt file into its messages: system, then user template (``rag_v1``); system, example
question, example answer, then user template (``hipporag_qa_v1``)."""

_PLACEHOLDER_RE = re.compile(r"\{(passages|question)\}")
"""The two placeholders of a cited-answer user template."""


@cache
def load_prompt(version: str) -> str:
    """Read one prompt template, for example ``"reader_v1"``, from the package.

    :param version: Prompt version name, such as ``"reader_v1"``. It is a file name, never a path.
    :return: The prompt template text.
    :raises ValueError: No prompt file has this version name.
    """
    # A version name is one file name in the prompts directory, never a path.
    if not version or Path(version).name != version or version in {".", ".."}:
        raise ValueError(f"unknown prompt version {version!r}: give a version name such as 'reader_v1'")

    # Build the prompt path inside the package, and refuse a version with no file.
    prompt_path = Path(__file__).parent / f"{version}.txt"
    if not prompt_path.is_file():
        raise ValueError(f"unknown prompt version {version!r}: no file prompts/{version}.txt in the package")
    return prompt_path.read_text(encoding="utf-8")


def render_reader_message(version: str, question: str, passages: Sequence[str]) -> str:
    """Build the reader prompt exactly as the benchmark reader check does.

    Passages are stripped and numbered ``[1]``, ``[2]`` … in the order given, joined by a blank line, and
    prefixed with the line ``Passages:``. With no passages (closed book) that block is left out entirely. The
    question and the instruction follow, joined by blank lines, with no trailing newline.

    :param version: Prompt version, normally ``defaults.READER_PROMPT_VERSION``.
    :param question: Question text, as given.
    :param passages: Passage texts in rank order.
    :return: The filled prompt, ready to send as the user message.
    """
    # The template file ends with a newline; the reference reader check joins without one, so drop only it.
    template = load_prompt(version).removesuffix("\n")
    numbered = "\n\n".join(f"[{index}] {passage.strip()}" for index, passage in enumerate(passages, 1))

    # Closed book: leave out the "Passages:" block entirely, exactly as the reference does.
    if not passages:
        template = template.replace("Passages:\n{passages}\n\n", "")

    # One pass over the template, so a passage that holds "{question}" stays as written, as in the reference,
    # which joins the parts with no template.
    values = {"passages": numbered, "question": question}
    return _PLACEHOLDER_RE.sub(lambda match: values[match.group(1)], template)


def render_rag_messages(version: str, question: str, numbered_texts: Sequence[tuple[int, str]]) -> tuple[str, str]:
    """Build the system and user messages of a cited-answer prompt such as ``rag_v1``.

    The prompt file holds the system message, a ``=====`` line, then the user template. Each passage is put
    inside ``<passage number="n">`` and ``</passage>`` lines, so the model can tell passage text from the
    instructions, and cite it as ``[n]``.

    :param version: Prompt version, normally ``defaults.RAG_PROMPT_VERSION``.
    :param question: Question text, as given.
    :param numbered_texts: ``(number, text)`` pairs in the order shown; the number is the one the model cites.
    :return: The system message and the user message.
    :raises ValueError: The prompt file has no ``=====`` line between its two parts.
    """
    # Split the file into the system message and the user template.
    system_message, separator, user_template = load_prompt(version).partition(_PART_SEPARATOR)
    if not separator:
        raise ValueError(f"prompt {version!r} has no '=====' line between its system and user parts")

    # Wrap each passage in numbered delimiters, then fill the user template.
    blocks = "\n".join(f'<passage number="{number}">\n{text}\n</passage>' for number, text in numbered_texts)
    # One pass over the template, so a passage or a question that contains a placeholder is never rewritten.
    values = {"passages": blocks, "question": question}
    user_message = _PLACEHOLDER_RE.sub(lambda match: values[match.group(1)], user_template.removesuffix("\n"))
    return system_message, user_message


def render_hipporag_messages(version: str, question: str, documents: Sequence[str]) -> list[dict[str, str]]:
    """Build the four chat messages of HippoRAG 2's QA prompt (``hipporag_qa_v1``), exactly as HippoRAG 2 does.

    The prompt file holds four parts split by ``=====`` lines: the system message, the example question with its
    passages, the example answer, then the user template. Each document is written as
    ``Wikipedia Title: `` with the title, a newline and the text, then a blank line. The question and ``Thought: ``
    come last.

    :param version: Prompt version, normally ``hipporag_qa_v1``.
    :param question: Question text, as given.
    :param documents: Documents in rank order, each as ``title``, a newline, then the text.
    :return: The system, example user, example assistant and user messages.
    :raises ValueError: The prompt file does not have four parts.
    """
    # Split the file into its four messages; only the last one has placeholders.
    parts = load_prompt(version).removesuffix("\n").split(_PART_SEPARATOR)
    if len(parts) != 4:
        raise ValueError(f"prompt {version!r} must have 4 parts split by '=====' lines, found {len(parts)}")
    system_message, example_question, example_answer, user_template = parts

    # One pass over the template, so a document or a question that contains a placeholder is never rewritten.
    values = {"passages": "".join(f"Wikipedia Title: {document}\n\n" for document in documents), "question": question}
    user_message = _PLACEHOLDER_RE.sub(lambda match: values[match.group(1)], user_template)
    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": example_question},
        {"role": "assistant", "content": example_answer},
        {"role": "user", "content": user_message},
    ]


def render_hyperaddress_messages(version: str, question: str, documents: Sequence[str]) -> list[dict[str, str]]:
    """Build the two chat messages of HyperAddress's QA prompt (``hyperaddress_qa_v1``), exactly as it does.

    The prompt file holds the system message, a ``=====`` line, then the user template. Each document is written
    as ``Wikipedia Title: `` with the title, a newline and the text; documents are joined by a blank line. The
    question and ``Answer:`` come last.

    :param version: Prompt version, normally ``hyperaddress_qa_v1``.
    :param question: Question text, as given.
    :param documents: Documents in rank order, each as the title, a newline, then the text.
    :return: The system and user messages.
    :raises ValueError: The prompt file has no ``=====`` line between its two parts.
    """
    # Split the file into the system message and the user template.
    system_message, separator, user_template = load_prompt(version).removesuffix("\n").partition(_PART_SEPARATOR)
    if not separator:
        raise ValueError(f"prompt {version!r} has no '=====' line between its system and user parts")

    # One pass over the template, so a document or a question that contains a placeholder is never rewritten.
    values = {"passages": "\n\n".join(f"Wikipedia Title: {document}" for document in documents), "question": question}
    user_message = _PLACEHOLDER_RE.sub(lambda match: values[match.group(1)], user_template)
    return [{"role": "system", "content": system_message}, {"role": "user", "content": user_message}]


def build_messages(
    prompt_version: str, question: str, passages: Sequence[Passage]
) -> tuple[list[dict[str, str]], tuple[ContextBlock, ...]]:
    """Build the chat messages of one question, exactly as :class:`ChatClient` sends them.

    A cited-answer prompt (``rag_v1``) shows each part of a source once, as numbered blocks, in a system and a
    user message. A short-answer prompt (``reader_v1``) shows the passage texts as given, in one user message.
    HippoRAG 2's prompt (``hipporag_qa_v1``) shows each passage as a titled document after a worked example;
    HyperAddress's prompt (``hyperaddress_qa_v1``) shows titled documents and asks for the answer only.

    :param prompt_version: Prompt file name.
    :param question: Question text.
    :param passages: Passages in rank order.
    :return: The messages and the numbered blocks. For a cited-answer prompt with no block left, both are empty:
        there is nothing to send, and the client abstains without a call.
    """
    if prompt_version in WHOLE_DOCUMENT_PROMPT_VERSIONS:
        documents = [hipporag_document(passage.text) for passage in passages]
        if prompt_version == defaults.HYPERADDRESS_PROMPT_VERSION:
            return render_hyperaddress_messages(prompt_version, question, documents), ()
        return render_hipporag_messages(prompt_version, question, documents), ()
    if prompt_version in CITED_PROMPT_VERSIONS:
        blocks = assemble_context(passages)
        if not blocks:
            return [], ()
        system_message, user_message = render_rag_messages(
            prompt_version, question, [(block.number, block.text) for block in blocks]
        )
        return [{"role": "system", "content": system_message}, {"role": "user", "content": user_message}], blocks
    user_message = render_reader_message(prompt_version, question, [passage.text for passage in passages])
    return [{"role": "user", "content": user_message}], ()


def hipporag_document(text: str) -> str:
    """Write a passage as HippoRAG 2 writes a document: the title, a newline, then the text.

    A corpus file of ``skinnyrag prepare`` starts with a ``# {title}`` line and a blank line, and ends with one
    newline. A passage that starts the file has that heading; another passage is returned without surrounding
    whitespace.

    :param text: Passage or document text.
    :return: The title, a newline and the text for a text with a heading, else the stripped text.
    """
    heading, separator, body = text.partition("\n\n")
    if not separator or not heading.startswith("# ") or "\n" in heading:
        return text.strip()
    return heading.removeprefix("# ") + "\n" + body.removesuffix("\n")
