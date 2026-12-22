"""Document loading: folder order and hashes, JSONL titles, and the refused inputs."""

import json

import pytest

from fakes import sha256_hex
from skinnyrag.indexing.documents import load_documents


def test_folder_reads_md_and_txt_in_source_id_order_with_raw_hashes(tmp_path):
    # Bug caught: files read in filesystem order, or hashes taken after line-ending conversion,
    # which would move every passage offset and snapshot id of the corpus.
    (tmp_path / "b.md").write_bytes(b"# Bee\n\ntext b\n")
    (tmp_path / "a.txt").write_bytes(b"line one\r\nline two\r\n")
    (tmp_path / "ignored.json").write_text("not a document")
    nested = tmp_path / "sub"
    nested.mkdir()
    (nested / "c.md").write_bytes(b"# Cee\n\ntext c\n")

    documents = list(load_documents(tmp_path))

    assert [document.source_id for document in documents] == ["a.txt", "b.md", "sub/c.md"]
    crlf_document = documents[0]
    assert crlf_document.text == "line one\nline two\n"
    assert crlf_document.sha256 == sha256_hex(b"line one\r\nline two\r\n")
    assert crlf_document.source_version == sha256_hex(b"line one\r\nline two\r\n")[:16]
    assert documents[1].markdown is None


def test_folder_refuses_a_symbolic_link(tmp_path):
    # Bug caught: following a link out of the corpus, which load_documents refuses.
    (tmp_path / "real.md").write_text("# Real\n\ntext\n")
    (tmp_path / "link.md").symlink_to(tmp_path / "real.md")

    with pytest.raises(ValueError, match="symbolic link"):
        list(load_documents(tmp_path))


def test_folder_refuses_a_file_that_is_not_utf8(tmp_path):
    # Bug caught: silently replacing bad bytes, which would shift every offset after them.
    (tmp_path / "bad.md").write_bytes(b"# Bad\n\n\xff\xfe\n")

    with pytest.raises(ValueError, match="UTF-8"):
        list(load_documents(tmp_path))


def test_missing_path_and_plain_file_are_refused(tmp_path):
    # Bug caught: a typo in the corpus path silently indexing nothing, or a .txt file read as JSONL.
    with pytest.raises(ValueError, match="does not exist"):
        list(load_documents(tmp_path / "missing"))
    plain = tmp_path / "notes.txt"
    plain.write_text("hello\n")
    with pytest.raises(ValueError, match=r"not a \.jsonl file"):
        list(load_documents(plain))


def test_jsonl_titled_row_becomes_markdown_and_untitled_row_stays_plain(tmp_path):
    # Bug caught: a titled row chunked as plain text (heading lost), or hashed before the title is added.
    path = tmp_path / "docs.jsonl"
    rows = [
        {"id": "one", "text": "Body text.", "title": "My Title"},
        {"id": "two", "text": "Plain body."},
        {"id": "three", "text": "Versioned body.", "version": "v2"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    documents = list(load_documents(path))

    titled, plain, versioned = documents
    assert titled.text == "# My Title\n\nBody text.\n"
    assert titled.title == "My Title"
    assert titled.markdown is True
    assert titled.sha256 == sha256_hex(b"# My Title\n\nBody text.\n")
    assert titled.source_version == titled.sha256[:16]
    assert plain.text == "Plain body."
    assert plain.markdown is False
    assert plain.title is None
    assert versioned.source_version == "v2"


def _jsonl_symlink(tmp_path):
    """A link named .jsonl that points to a valid JSONL file."""
    target = tmp_path / "real.jsonl"
    target.write_text('{"id": "a", "text": "body"}\n', encoding="utf-8")
    link = tmp_path / "link.jsonl"
    link.symlink_to(target)
    return link


def _jsonl_with_bad_bytes(tmp_path):
    """A .jsonl file whose bytes are not UTF-8."""
    bad = tmp_path / "bad.jsonl"
    bad.write_bytes(b"\xff\xfe\n")
    return bad


def _folder_named_jsonl(tmp_path):
    """A folder whose name ends in .jsonl."""
    folder = tmp_path / "folder.jsonl"
    folder.mkdir()
    return folder


@pytest.mark.parametrize(
    ("make_path", "message"),
    [
        (_jsonl_symlink, "symbolic link"),
        (_jsonl_with_bad_bytes, "not valid UTF-8"),
        (_folder_named_jsonl, r"is not a \.jsonl file"),
    ],
)
def test_jsonl_refuses_a_path_that_is_not_a_regular_utf8_file(tmp_path, make_path, message):
    # Bug caught: a linked JSONL file or bad bytes read without the file name, or a folder taken for a file.
    with pytest.raises(ValueError, match=message):
        list(load_documents(make_path(tmp_path)))


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([{"text": "no id"}], "no string id"),
        ([{"id": 7, "text": "numeric id"}], "no string id"),
        ([{"id": "x"}], "no string text"),
        ([{"id": "x", "text": "one"}, {"id": "x", "text": "two"}], "repeats id"),
        ([{"id": "x", "text": "one", "title": 3}], "title that is not a string"),
        ([{"id": "x", "text": "one", "version": ""}], "invalid version"),
    ],
)
def test_jsonl_refuses_bad_rows(tmp_path, rows, message):
    # Bug caught: two documents sharing one id (chunk offsets would collide), or a row half-loaded.
    path = tmp_path / "docs.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    with pytest.raises(ValueError, match=message.replace(" ", r"\s")):
        list(load_documents(path))
