"""Context assembly and citation checks of cited answers: overlap merge, numbering, [n] parsing, abstention."""

from types import SimpleNamespace

import pytest

from skinnyrag import defaults
from skinnyrag.answers import ReaderOptions, assemble_context, check_citations, is_abstention, read_citations
from skinnyrag.types import GeneratedText, Passage, TokenUsage

SOURCE_TEXT = "Alpha beta gamma. Delta epsilon zeta. Eta theta iota. Kappa lambda mu."


def _passage(passage_id: str, start: int, end: int, *, source_id: str = "doc.md", version: str = "1") -> Passage:
    """Build a passage whose text is exactly ``SOURCE_TEXT[start:end]``, as the index guarantees."""
    return Passage(passage_id, SOURCE_TEXT[start:end], source_id, version, start, end)


def _summary(passages: list[Passage]) -> list[tuple[int, int, tuple[tuple[int, int], ...], str]]:
    """Return (number, passage index, spans, text) for each block, to compare in one assertion."""
    return [(block.number, block.passage_index, block.spans, block.text) for block in assemble_context(passages)]


@pytest.mark.parametrize(
    ("passages", "expected"),
    [
        # Two sources, no overlap: both shown whole, numbered in rank order.
        (
            [_passage("a", 0, 17), _passage("b", 0, 17, source_id="other.md")],
            [(1, 0, ((0, 17),), "Alpha beta gamma."), (2, 1, ((0, 17),), "Alpha beta gamma.")],
        ),
        # Same source, overlapping: the second shows only the part the first did not.
        (
            [_passage("a", 0, 37), _passage("b", 18, 53)],
            [(1, 0, ((0, 37),), "Alpha beta gamma. Delta epsilon zeta."), (2, 1, ((37, 53),), "Eta theta iota.")],
        ),
        # A passage inside an earlier one gets no block, and the next passage takes number 2.
        (
            [_passage("a", 0, 53), _passage("b", 18, 37), _passage("c", 54, 70)],
            [
                (1, 0, ((0, 53),), "Alpha beta gamma. Delta epsilon zeta. Eta theta iota."),
                (2, 2, ((54, 70),), "Kappa lambda mu."),
            ],
        ),
        # Middle shown first: the wider passage shows its two sides, joined by an ellipsis.
        (
            [_passage("mid", 18, 37), _passage("wide", 0, 53)],
            [
                (1, 0, ((18, 37),), "Delta epsilon zeta."),
                (2, 1, ((0, 18), (37, 53)), "Alpha beta gamma. … Eta theta iota."),
            ],
        ),
        # Same source id but another version is another document: no merge.
        (
            [_passage("a", 0, 17), _passage("b", 0, 17, version="2")],
            [(1, 0, ((0, 17),), "Alpha beta gamma."), (2, 1, ((0, 17),), "Alpha beta gamma.")],
        ),
        # A leftover made only of a space is not a block.
        ([_passage("a", 0, 17), _passage("b", 0, 18)], [(1, 0, ((0, 17),), "Alpha beta gamma.")]),
        ([], []),
    ],
)
def test_assemble_context_shows_each_part_of_a_source_once(passages, expected):
    # Bug caught: repeated text sent to the model, a contained passage keeping a number (so [n] names the wrong
    # passage), versions merged as one document, or ranges cut at the wrong offsets.
    assert _summary(passages) == expected


@pytest.mark.parametrize(
    ("text", "cited", "error"),
    [
        ("Cats [1] and dogs [3].", (0, 2), False),
        ("Both [2][1].", (1, 0), False),
        ("Repeated [2], again [2] and [1].", (1, 0), False),
        ("No citation at all.", (), True),
        ("A list [1, 2].", (), True),
        ("A range [1-3].", (), True),
        ("Spaced [ 1 ].", (), True),
        ("Valid [1] and malformed [2, 3].", (0,), True),
        ("Zero [0].", (), True),
        ("Not shown [4] beside [1].", (0,), True),
        ("  Insufficient evidence.  \n", (), False),
        ("Insufficient evidence. Maybe cats.", (), True),
        ("The 2019 season [1] ended.", (0,), False),
    ],
)
def test_check_citations_reads_markers_back_to_the_passages(text, cited, error):
    # Bug caught: citations reported out of order or twice, a number that was not shown accepted, [1, 2] taken
    # as valid, or the exact abstention flagged as a citation error.
    blocks = assemble_context(
        [_passage("a", 0, 17), _passage("b", 0, 17, source_id="x.md"), _passage("c", 0, 17, source_id="y.md")]
    )
    check = check_citations(text, blocks)
    assert check.passage_indexes == cited
    assert check.error is error


def test_citation_numbers_follow_the_blocks_not_the_passage_list():
    # Bug caught: [n] mapped to the n-th passage given, while a passage hidden by the merge shifted the numbers.
    blocks = assemble_context([_passage("a", 0, 53), _passage("b", 18, 37), _passage("c", 54, 70)])
    assert check_citations("Kappa [2].", blocks).passage_indexes == (2,)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Insufficient evidence.", True),
        ("\nInsufficient evidence.\n", True),
        ("insufficient evidence.", False),
        ("Preuves insuffisantes.", False),
        ("Insufficient evidence", False),
    ],
)
def test_only_the_exact_sentence_is_an_abstention(text, expected):
    # Bug caught: a translated or reworded refusal counted as the abstention, which the prompt forbids so the
    # library can detect it.
    assert is_abstention(text) is expected


def _generated(text: str) -> GeneratedText:
    """Build a raw answer, as a generator returns it before the citation check."""
    return GeneratedText(text=text, provider="custom", model="m", usage=TokenUsage(1, 1), finish_reason="stop")


def test_read_citations_reads_markers_and_abstention_and_leaves_a_prompt_without_blocks_alone():
    # Bug caught: a custom generator's answer without numbered blocks flagged as a citation error, or the
    # cited positions and the abstention flag not copied into the answer.
    blocks = assemble_context([_passage("a", 0, 17), _passage("b", 18, 37)])
    cited = read_citations(_generated("Delta [2] and alpha [1]."), blocks)
    abstained = read_citations(_generated(defaults.ABSTENTION_TEXT), blocks)
    without_blocks = _generated("Free text [7].")

    assert (cited.cited_passages, cited.citation_error, cited.abstained) == ((1, 0), False, False)
    assert abstained.abstained is True
    assert read_citations(without_blocks, ()) is without_blocks


def test_reader_options_take_what_the_generator_sets_and_the_default_for_the_rest():
    # Bug caught: a custom generator's passages or prompt ignored, or a missing attribute raising
    # AttributeError instead of falling back to the benchmark default.
    options = ReaderOptions.of(SimpleNamespace(passages=3, min_score=0.5))

    assert options == ReaderOptions(prompt_version=defaults.RAG_PROMPT_VERSION, passages=3, min_score=0.5)
    assert ReaderOptions.of(None) == ReaderOptions()


@pytest.mark.parametrize(
    ("attributes", "field"),
    [
        ({"prompt_version": " "}, "prompt_version"),
        ({"passages": 0}, "passages"),
        ({"passages": True}, "passages"),
        ({"min_score": float("nan")}, "min_score"),
        ({"min_score": True}, "min_score"),
    ],
)
def test_reader_options_refuse_a_wrong_value_from_the_generator(attributes, field):
    # Bug caught: passages=True read as 1, or a NaN min_score that makes every comparison false, so the chain
    # never abstains and nobody notices.
    with pytest.raises(ValueError, match=field):
        ReaderOptions.of(SimpleNamespace(**attributes))
