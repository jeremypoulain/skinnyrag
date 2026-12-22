"""SkinnyRAG: graph-free multi-hop retrieval with one non-generative decision call."""

from skinnyrag.answers import AnswerContext
from skinnyrag.chain import ChainSettings, EmbedAheadReport, SkinnyRAG
from skinnyrag.clients.decider import DeciderRoute, DeciderSettings
from skinnyrag.clients.embedding_routes import EmbeddingRoute
from skinnyrag.clients.embeddings import EmbedderSettings
from skinnyrag.clients.generation import GeneratorSettings
from skinnyrag.indexing.chunking import ChunkingSettings
from skinnyrag.indexing.documents import load_documents
from skinnyrag.types import Answer, Document, Hit, Passage, SearchResult, StageTimings

__all__ = [
    "Answer",
    "AnswerContext",
    "ChainSettings",
    "ChunkingSettings",
    "DeciderRoute",
    "DeciderSettings",
    "Document",
    "EmbedAheadReport",
    "EmbedderSettings",
    "EmbeddingRoute",
    "GeneratorSettings",
    "Hit",
    "Passage",
    "SearchResult",
    "SkinnyRAG",
    "StageTimings",
    "__version__",
    "load_documents",
]

__version__ = "0.1.0.dev0"
