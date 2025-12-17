"""BM25 retrieval for Evidence Pack Q&A Assistant."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rank_bm25 import BM25Okapi

from evidenceqa.chunking import Passage
from evidenceqa.utils import TokenCounter

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass
class ScoredPassage:
    """A passage with retrieval score.

    Attributes:
        passage: The passage object.
        score: BM25 relevance score.
    """

    passage: Passage
    score: float

    @property
    def id(self) -> str:
        """Get passage ID."""
        return self.passage.id

    @property
    def source(self) -> str:
        """Get passage source."""
        return self.passage.source

    @property
    def title(self) -> str | None:
        """Get passage title."""
        return self.passage.title

    @property
    def text(self) -> str:
        """Get passage text."""
        return self.passage.text

    @property
    def token_count(self) -> int:
        """Get passage token count."""
        return self.passage.token_count

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "id": self.passage.id,
            "source": self.passage.source,
            "title": self.passage.title,
            "text": self.passage.text,
            "token_count": self.passage.token_count,
            "score": self.score,
        }


def tokenize(text: str) -> list[str]:
    """Tokenize text for BM25.

    Simple tokenization: lowercase, split on non-alphanumeric.

    Args:
        text: Text to tokenize.

    Returns:
        List of tokens.
    """
    # Lowercase
    text = text.lower()
    # Split on non-alphanumeric (keeping numbers)
    tokens = re.findall(r"\b\w+\b", text)
    # Filter very short tokens
    return [t for t in tokens if len(t) > 1]


class BM25Retriever:
    """BM25-based passage retriever.

    Provides deterministic, reproducible retrieval using BM25Okapi.
    """

    def __init__(self) -> None:
        """Initialize retriever."""
        self._bm25: BM25Okapi | None = None
        self._passages: list[Passage] = []
        self._corpus: list[list[str]] = []

    @property
    def is_indexed(self) -> bool:
        """Check if passages have been indexed."""
        return self._bm25 is not None

    @property
    def passage_count(self) -> int:
        """Get number of indexed passages."""
        return len(self._passages)

    def build_index(self, passages: Sequence[Passage]) -> None:
        """Build BM25 index from passages.

        Args:
            passages: Sequence of passages to index.
        """
        self._passages = list(passages)

        # Tokenize all passages
        self._corpus = [tokenize(p.text) for p in self._passages]

        # Build BM25 index
        if self._corpus:
            self._bm25 = BM25Okapi(self._corpus)
        else:
            self._bm25 = None

    def search(
        self,
        query: str,
        top_k: int = 30,
        min_score: float = 0.0,
    ) -> list[ScoredPassage]:
        """Search for relevant passages.

        Args:
            query: Search query.
            top_k: Maximum number of results.
            min_score: Minimum score threshold.

        Returns:
            List of ScoredPassage objects, sorted by score descending.
        """
        if not self._bm25 or not self._passages:
            return []

        if not query or not query.strip():
            return []

        # Tokenize query
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        # Get scores for all documents
        scores = self._bm25.get_scores(query_tokens)

        # Pair passages with scores
        scored = []
        for i, score in enumerate(scores):
            if score >= min_score:
                scored.append((i, score))

        # Sort by score descending, then by index for determinism
        scored.sort(key=lambda x: (-x[1], x[0]))

        # Take top-k
        results = []
        for i, score in scored[:top_k]:
            results.append(
                ScoredPassage(
                    passage=self._passages[i],
                    score=float(score),
                )
            )

        return results

    def get_passage_ids(self) -> set[str]:
        """Get set of all indexed passage IDs.

        Returns:
            Set of passage IDs.
        """
        return {p.id for p in self._passages}


def build_evidence_pack(
    scored_passages: list[ScoredPassage],
    max_tokens: int | None = None,
    token_counter: TokenCounter | None = None,
) -> list[ScoredPassage]:
    """Build an evidence pack from scored passages.

    Filters passages to fit within token budget.

    Args:
        scored_passages: Passages sorted by score.
        max_tokens: Maximum total tokens (None for no limit).
        token_counter: Token counter instance.

    Returns:
        Filtered list of passages within token budget.
    """
    if max_tokens is None:
        return scored_passages

    if token_counter is None:
        token_counter = TokenCounter()

    evidence = []
    total_tokens = 0

    for sp in scored_passages:
        # Use pre-computed token count if available
        passage_tokens = sp.token_count or token_counter.count(sp.text)

        if total_tokens + passage_tokens <= max_tokens:
            evidence.append(sp)
            total_tokens += passage_tokens
        else:
            # Stop when we can't fit more
            break

    return evidence


def filter_by_ids(
    scored_passages: list[ScoredPassage],
    passage_ids: set[str],
) -> list[ScoredPassage]:
    """Filter passages to only include specific IDs.

    Args:
        scored_passages: List of scored passages.
        passage_ids: Set of passage IDs to include.

    Returns:
        Filtered list maintaining score order.
    """
    return [sp for sp in scored_passages if sp.id in passage_ids]


def merge_passages(
    primary: list[ScoredPassage],
    additional: list[ScoredPassage],
    max_total: int | None = None,
) -> list[ScoredPassage]:
    """Merge two lists of passages, removing duplicates.

    Primary passages come first, then additional ones not in primary.

    Args:
        primary: Primary passages (come first).
        additional: Additional passages to merge.
        max_total: Maximum total passages.

    Returns:
        Merged list.
    """
    seen_ids = {sp.id for sp in primary}
    merged = list(primary)

    for sp in additional:
        if sp.id not in seen_ids:
            merged.append(sp)
            seen_ids.add(sp.id)

    if max_total is not None:
        merged = merged[:max_total]

    return merged
