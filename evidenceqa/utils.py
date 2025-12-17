"""Utility functions for Evidence Pack Q&A Assistant."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

# Try to import tiktoken, fall back to heuristic if not available
_tiktoken_encoder = None
_tiktoken_available = False

try:
    import tiktoken

    _tiktoken_encoder = tiktoken.get_encoding("cl100k_base")
    _tiktoken_available = True
except ImportError:
    pass


class TokenCounter:
    """Count tokens in text using tiktoken or word-count heuristic.

    Primary method uses tiktoken with cl100k_base encoding.
    Falls back to word count × 1.3 heuristic if tiktoken unavailable.
    """

    def __init__(self, use_tiktoken: bool = True) -> None:
        """Initialize token counter.

        Args:
            use_tiktoken: Whether to use tiktoken (if available).
        """
        self._use_tiktoken = use_tiktoken and _tiktoken_available

    @property
    def using_tiktoken(self) -> bool:
        """Return True if using tiktoken for counting."""
        return self._use_tiktoken

    def count(self, text: str) -> int:
        """Count tokens in text.

        Args:
            text: The text to count tokens in.

        Returns:
            Number of tokens.
        """
        if not text:
            return 0

        if self._use_tiktoken and _tiktoken_encoder is not None:
            return len(_tiktoken_encoder.encode(text))

        # Fallback: word count × 1.3 (empirical approximation)
        words = len(text.split())
        return int(words * 1.3)

    def count_many(self, texts: Sequence[str]) -> list[int]:
        """Count tokens in multiple texts.

        Args:
            texts: Sequence of texts to count.

        Returns:
            List of token counts.
        """
        return [self.count(text) for text in texts]

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """Truncate text to fit within max_tokens.

        Args:
            text: The text to truncate.
            max_tokens: Maximum number of tokens.

        Returns:
            Truncated text.
        """
        if not text or max_tokens <= 0:
            return ""

        if self._use_tiktoken and _tiktoken_encoder is not None:
            tokens = _tiktoken_encoder.encode(text)
            if len(tokens) <= max_tokens:
                return text
            truncated_tokens = tokens[:max_tokens]
            return _tiktoken_encoder.decode(truncated_tokens)

        # Fallback: approximate by words
        words = text.split()
        max_words = int(max_tokens / 1.3)
        if len(words) <= max_words:
            return text
        return " ".join(words[:max_words])


def generate_passage_id(index: int) -> str:
    """Generate a stable passage ID from index.

    Args:
        index: Zero-based passage index.

    Returns:
        Passage ID in format C000000.
    """
    return f"C{index:06d}"


def parse_passage_id(passage_id: str) -> int | None:
    """Parse a passage ID back to index.

    Args:
        passage_id: Passage ID like C000123.

    Returns:
        Index number, or None if invalid format.
    """
    match = re.match(r"^C(\d{6})$", passage_id)
    if match:
        return int(match.group(1))
    return None


def normalize_whitespace(text: str) -> str:
    """Normalize whitespace in text.

    Collapses multiple spaces/tabs to single space,
    normalizes line endings, removes leading/trailing whitespace.

    Args:
        text: Input text.

    Returns:
        Normalized text.
    """
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse multiple spaces/tabs (but not newlines) to single space
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ newlines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences.

    Simple sentence splitter using common punctuation.

    Args:
        text: Text to split.

    Returns:
        List of sentences.
    """
    # Split on sentence-ending punctuation followed by space or end
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def sanitize_filename(name: str) -> str:
    """Sanitize a string for use as a filename.

    Args:
        name: String to sanitize.

    Returns:
        Sanitized filename.
    """
    # Remove or replace problematic characters
    sanitized = re.sub(r'[<>:"/\\|?*]', "_", name)
    # Collapse multiple underscores
    sanitized = re.sub(r"_+", "_", sanitized)
    # Remove leading/trailing underscores and spaces
    return sanitized.strip("_ ")
