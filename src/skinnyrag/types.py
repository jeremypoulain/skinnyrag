"""Value objects and interfaces shared by every SkinnyRAG module.

The chain depends only on the four protocols below (:class:`Embedder`, :class:`VectorStore`,
:class:`Decider`, :class:`Generator`). The HTTP clients and the Milvus store implement them, and tests
pass fakes through the same protocols. Value objects are frozen and checked when they are built.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, TypeAlias

import numpy as np
import numpy.typing as npt

__all__ = [
    "Answer",
    "Decider",
    "Document",
    "Embedder",
    "FloatMatrix",
    "GeneratedText",
    "Generator",
    "Hit",
    "InputRole",
    "Passage",
    "SearchHit",
    "SearchResult",
    "StageTimings",
    "TokenUsage",
    "VectorStore",
]

FloatMatrix: TypeAlias = npt.NDArray[np.float32]
"""A batch of vectors: one C-contiguous float32 array of shape ``(n, dimension)``, never a list of lists."""

InputRole: TypeAlias = Literal["query", "passage"]
"""Embedding role: questions and requery texts use ``"query"``, indexed passages use ``"passage"``."""


@dataclass(frozen=True, slots=True)
class Document:
    """One source document, before chunking.

    :param source_id: Stable identifier of the document in its corpus.
    :param text: Full text. Passage offsets point into this string.
    :param source_version: Version of the text, so that offsets stay valid when a document changes.
    :param title: Optional title, kept for display only.
    :param markdown: Whether the chunker reads Markdown headings and code fences. ``None`` follows the
        benchmark rule: Markdown when ``source_id`` ends with ``.md`` (any case).
    :param sha256: SHA-256 (hex) of the source bytes as read, before line endings are changed. It enters the
        snapshot id of the corpus. ``None`` means the SHA-256 of ``text`` encoded as UTF-8.
    """

    source_id: str
    text: str
    source_version: str = "1"
    title: str | None = None
    markdown: bool | None = None
    sha256: str | None = None

    def __post_init__(self) -> None:
        """Refuse an empty identifier or version."""
        if not self.source_id:
            raise ValueError("Document.source_id is empty: give every document a stable identifier")
        if not self.source_version:
            raise ValueError(f"Document {self.source_id!r} has an empty source_version")


@dataclass(frozen=True, slots=True)
class Passage:
    """One indexed chunk, with the exact span it covers in its source document.

    :param passage_id: Identifier of the passage in the index.
    :param text: Passage text, equal to ``document.text[start:end]``.
    :param source_id: Identifier of the source document.
    :param source_version: Version of the source document.
    :param start: Offset of the first character in the source text.
    :param end: Offset after the last character (``end`` is excluded).
    """

    passage_id: str
    text: str
    source_id: str
    source_version: str
    start: int
    end: int

    def __post_init__(self) -> None:
        """Refuse an empty identifier and an impossible span."""
        if not self.passage_id:
            raise ValueError("Passage.passage_id is empty")
        if self.start < 0 or self.end < self.start:
            raise ValueError(
                f"passage {self.passage_id!r} has span [{self.start}, {self.end}): "
                "start must be >= 0 and end must be >= start"
            )


@dataclass(frozen=True, slots=True)
class SearchHit:
    """One result of a vector search, before the passage text is read.

    :param passage_id: Identifier of the passage found.
    :param similarity: Score of the index metric. With a cosine index, the cosine similarity. With an
        inner-product index (new indexes store unit passage vectors), the inner product, which equals the
        cosine when the query vector also has length 1. Pool passages after the 15 the Decider reads keep it as score.
    """

    passage_id: str
    similarity: float

    def __post_init__(self) -> None:
        """Refuse an empty identifier or a non-finite similarity."""
        if not self.passage_id:
            raise ValueError("search hit passage_id must be a non-empty string")
        if not math.isfinite(self.similarity):
            raise ValueError(f"passage {self.passage_id!r} has a non-finite similarity: {self.similarity}")


@dataclass(frozen=True, slots=True)
class Hit:
    """One ranked passage returned to the user.

    :param passage: The passage, with its text and source span.
    :param score: Decider score for the passages the Decider scored, cosine similarity for the others.
    :param rank: Position in the final ranking, starting at 1.
    :param scored_by: ``"decider"`` for the first passages (at most 15), ``"dense"`` for the rest of the pool.
    """

    passage: Passage
    score: float
    rank: int
    scored_by: Literal["decider", "dense"]

    def __post_init__(self) -> None:
        """Refuse a rank below 1 and a score that is not a finite number."""
        if self.rank < 1:
            raise ValueError(f"rank must start at 1, got {self.rank}")
        if not math.isfinite(self.score):
            raise ValueError(f"passage {self.passage.passage_id!r} has a score that is not finite: {self.score}")


@dataclass(frozen=True, slots=True)
class StageTimings:
    """Time spent in each stage of one question, in milliseconds.

    :param embed_query: Question embedding (zero on a cache hit).
    :param dense_search: First vector search.
    :param mdr_embed: Embedding of the 3 requery texts, in one request.
    :param mdr_search: Vector search for the 3 requery vectors, in one call.
    :param decider: Decider call on the first passages of the pool.
    :param generate: Answer generation, or ``None`` when no answer was asked.
    :param total: Wall-clock time of the whole question, passage reads included.
    """

    embed_query: float
    dense_search: float
    mdr_embed: float
    mdr_search: float
    decider: float
    generate: float | None
    total: float

    def __post_init__(self) -> None:
        """Refuse negative or non-finite stage times."""
        values = (self.embed_query, self.dense_search, self.mdr_embed, self.mdr_search, self.decider, self.total)
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise ValueError("stage timings must be finite and non-negative milliseconds")
        if self.generate is not None and (not math.isfinite(self.generate) or self.generate < 0.0):
            raise ValueError("generate timing must be None or a finite non-negative number of milliseconds")


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Result of :meth:`SkinnyRAG.search` for one question.

    :param question: The question as given.
    :param hits: The ``top_k`` best passages, best first.
    :param pool_ids: Identifiers of the whole ranked pool (50 passages), used by ``skinnyrag run``.
    :param timings: Stage timings when ``trace=True``, otherwise ``None``.
    """

    question: str
    hits: tuple[Hit, ...]
    pool_ids: tuple[str, ...]
    timings: StageTimings | None

    def __post_init__(self) -> None:
        """Refuse an empty question."""
        if not self.question:
            raise ValueError("search result question must be a non-empty string")


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Token counts and cost reported by a chat provider; ``None`` when the provider does not report them.

    :param input_tokens: Prompt tokens sent to the model.
    :param output_tokens: Answer tokens the model wrote.
    :param reasoning_tokens: Thinking tokens the model wrote, reported apart by reasoning models.
    :param cost_usd: Cost of the call in US dollars, when the provider reports it (OpenRouter does).
    """

    input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None = None
    cost_usd: float | None = None

    def __post_init__(self) -> None:
        """Refuse negative or non-integer token counts and a non-finite cost."""
        for count in (self.input_tokens, self.output_tokens, self.reasoning_tokens):
            if count is not None and (type(count) is not int or count < 0):
                raise ValueError(f"token counts must be non-negative integers or None, got {count!r}")
        cost = self.cost_usd
        if cost is not None and (type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0):
            raise ValueError(f"cost_usd must be a non-negative finite number or None, got {cost!r}")


@dataclass(frozen=True, slots=True)
class GeneratedText:
    """Raw output of a :class:`Generator`, before the chain adds the passages and timings.

    :param text: Answer text written by the model.
    :param provider: Chat provider name, for example ``"openrouter"``.
    :param model: Model name requested from the provider.
    :param usage: Token counts and cost.
    :param finish_reason: Provider finish reason; ``"length"`` means the answer was cut by ``max_tokens``.
    :param served_model: Model the provider actually served, when it reports one.
    :param served_provider: Upstream provider the provider routed the call to, when it reports one.
    :param abstained: ``True`` when the answer is exactly the abstention sentence (cited-answer prompts only).
    :param cited_passages: Positions, in the passage list given to the generator, of the passages the answer
        cites, in first-cited order (cited-answer prompts only).
    :param citation_error: ``True`` when the answer cites nothing, a passage that was not shown, or has a
        malformed marker (cited-answer prompts only).
    """

    text: str
    provider: str
    model: str
    usage: TokenUsage
    finish_reason: str
    served_model: str | None = None
    served_provider: str | None = None
    abstained: bool = False
    cited_passages: tuple[int, ...] = ()
    citation_error: bool = False

    def __post_init__(self) -> None:
        """Refuse an empty provider, model or finish reason."""
        if not self.provider or not self.model or not self.finish_reason:
            raise ValueError("generated text needs non-empty provider, model and finish_reason strings")


@dataclass(frozen=True, slots=True)
class Answer:
    """Result of :meth:`SkinnyRAG.answer`: a generated answer and the passages it was written from.

    :param text: Answer text.
    :param hits: Passages given to the model, in rank order.
    :param provider: Chat provider name, for example ``"openrouter"``.
    :param model: Model name requested from the provider.
    :param usage: Token counts and cost.
    :param finish_reason: Provider finish reason.
    :param truncated: ``True`` when the answer was cut by ``max_tokens``.
    :param timings: Stage timings when ``trace=True``, otherwise ``None``.
    :param served_model: Model the provider actually served, when it reports one.
    :param served_provider: Upstream provider the provider routed the call to, when it reports one.
    :param abstained: ``True`` when the model, or the chain before any call, replied with the abstention
        sentence (``rag_v1``).
    :param citations: The hits the answer cites with ``[n]``, in first-cited order (``rag_v1``).
    :param citation_error: ``True`` when an answer that is not the abstention cites nothing, cites a passage
        that was not shown, or has a malformed marker (``rag_v1``). The text is still returned.
    :param top_score: Highest Decider score among the passages given to the model, or ``None`` when the Decider
        scored none of them. Compare it with ``GeneratorSettings.min_score``.
    """

    text: str
    hits: tuple[Hit, ...]
    provider: str
    model: str
    usage: TokenUsage
    finish_reason: str
    truncated: bool
    timings: StageTimings | None
    served_model: str | None = None
    served_provider: str | None = None
    abstained: bool = False
    citations: tuple[Hit, ...] = ()
    citation_error: bool = False
    top_score: float | None = None

    def __post_init__(self) -> None:
        """Refuse an empty provider or model name."""
        if not self.provider or not self.model:
            raise ValueError("answer needs non-empty provider and model strings")


class Embedder(Protocol):
    """Turns texts into vectors. Every call sends whole batches, never one text at a time."""

    @property
    def dimension(self) -> int:
        """Length of each vector."""
        ...

    def embed_queries(self, texts: Sequence[str]) -> FloatMatrix:
        """Embed texts in the query role (questions and requery texts), one row per text, in input order."""
        ...

    def embed_passages(self, texts: Sequence[str]) -> FloatMatrix:
        """Embed texts in the passage role (indexing), one row per text, in input order."""
        ...


class VectorStore(Protocol):
    """Vector index plus the passage texts it points to."""

    def search(self, vectors: FloatMatrix, limit: int) -> list[list[SearchHit]]:
        """Search all rows in one call; each list is sorted by ``(-similarity, passage_id)``."""
        ...

    def passages(self, passage_ids: Sequence[str]) -> list[Passage]:
        """Read passages in one query, returned in the order of ``passage_ids``."""
        ...


class Decider(Protocol):
    """Scores the first passages of the pool for one question, in one call."""

    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        """Return one score per passage, in input order. Higher means more relevant."""
        ...


class Generator(Protocol):
    """Writes an answer from ranked passages, in one chat call.

    ``ChatClient`` is the built-in generator. A generator of your own may also define ``prompt_version``,
    ``passages`` and ``min_score`` (see ``skinnyrag.answers.ReaderOptions``); the chain uses the defaults of
    the benchmark chain for the ones it doesn't define. An optional ``endpoint`` (a URL) is recorded in run
    files. ``skinnyrag.prompts.build_messages`` writes the chat messages of a prompt, and
    ``skinnyrag.answers.read_citations`` reads the citations of the answer.
    """

    @property
    def provider(self) -> str:
        """Chat provider name, for example ``"openrouter"``; used when the chain abstains without a call."""
        ...

    @property
    def model(self) -> str:
        """Model name requested from the provider; used when the chain abstains without a call."""
        ...

    def generate(self, question: str, passages: Sequence[Passage]) -> GeneratedText:
        """Answer the question from the passages, given in rank order."""
        ...
