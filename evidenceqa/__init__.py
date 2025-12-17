"""Evidence Pack Q&A Assistant.

A CLI tool for indexing documents, retrieving relevant passages via BM25,
and answering questions with citations using Nemotron 3 Nano via vLLM.
"""

__version__ = "0.1.0"
__author__ = "Evidence Pack Team"

__all__ = [
    "__version__",
    "__author__",
]


def __getattr__(name: str):
    """Lazy import for optional components."""
    if name == "Chunker":
        from evidenceqa.chunking import Chunker
        return Chunker
    elif name == "Passage":
        from evidenceqa.chunking import Passage
        return Passage
    elif name == "IndexStore":
        from evidenceqa.index_store import IndexStore
        return IndexStore
    elif name == "BM25Retriever":
        from evidenceqa.retrieve import BM25Retriever
        return BM25Retriever
    elif name == "ScoredPassage":
        from evidenceqa.retrieve import ScoredPassage
        return ScoredPassage
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
