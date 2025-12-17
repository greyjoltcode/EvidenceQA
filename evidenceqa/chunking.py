"""Deterministic text chunking for Evidence Pack Q&A Assistant."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from evidenceqa.utils import TokenCounter, generate_passage_id, normalize_whitespace

if TYPE_CHECKING:
    from pathlib import Path


@dataclass
class Passage:
    """A passage of text from a document.

    Attributes:
        id: Stable passage ID (e.g., C000001).
        source: Source file path.
        title: Optional section title/heading.
        text: The passage text content.
        token_count: Number of tokens in the passage.
    """

    id: str
    source: str
    title: str | None
    text: str
    token_count: int

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "id": self.id,
            "source": self.source,
            "title": self.title,
            "text": self.text,
            "token_count": self.token_count,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Passage:
        """Create from dictionary."""
        return cls(
            id=data["id"],
            source=data["source"],
            title=data.get("title"),
            text=data["text"],
            token_count=data.get("token_count", 0),
        )


@dataclass
class Section:
    """A section of a document with heading and content."""

    heading: str | None
    level: int  # 0 = no heading, 1-6 for h1-h6
    content: str
    subsections: list[Section] = field(default_factory=list)


class Chunker:
    """Deterministic text chunker.

    Splits documents into passages using consistent, reproducible rules.
    """

    def __init__(
        self,
        max_chunk_tokens: int = 512,
        min_chunk_tokens: int = 50,
        token_counter: TokenCounter | None = None,
    ) -> None:
        """Initialize chunker.

        Args:
            max_chunk_tokens: Maximum tokens per chunk.
            min_chunk_tokens: Minimum tokens per chunk (smaller chunks merged).
            token_counter: Optional token counter instance.
        """
        self.max_chunk_tokens = max_chunk_tokens
        self.min_chunk_tokens = min_chunk_tokens
        self.token_counter = token_counter or TokenCounter()

    def chunk(
        self,
        text: str,
        source: str | Path,
        file_type: str = "text",
        start_index: int = 0,
    ) -> list[Passage]:
        """Chunk text into passages.

        Args:
            text: Text content to chunk.
            source: Source file path or identifier.
            file_type: Type of file ('markdown', 'text', 'pdf').
            start_index: Starting index for passage IDs.

        Returns:
            List of Passage objects with sequential IDs.
        """
        source_str = str(source)

        # Normalize whitespace
        text = normalize_whitespace(text)

        if not text:
            return []

        # Choose chunking strategy based on file type
        if file_type == "markdown":
            raw_chunks = self._chunk_markdown(text)
        elif file_type == "pdf":
            raw_chunks = self._chunk_pdf(text)
        else:
            raw_chunks = self._chunk_text(text)

        # Convert to passages with IDs
        passages = []
        for i, (title, chunk_text) in enumerate(raw_chunks):
            if not chunk_text.strip():
                continue

            token_count = self.token_counter.count(chunk_text)
            passage = Passage(
                id=generate_passage_id(start_index + i),
                source=source_str,
                title=title,
                text=chunk_text,
                token_count=token_count,
            )
            passages.append(passage)

        return passages

    def _chunk_markdown(self, text: str) -> list[tuple[str | None, str]]:
        """Chunk markdown text by headings and paragraphs.

        Strategy:
        1. Split by headings (# ## ### etc.)
        2. Within each section, split by paragraph boundaries
        3. Merge small paragraphs, split large ones

        Args:
            text: Markdown text.

        Returns:
            List of (title, text) tuples.
        """
        # Parse into sections by headings
        sections = self._parse_markdown_sections(text)

        # Flatten sections into chunks
        chunks = []
        for section in sections:
            section_chunks = self._flatten_section(section)
            chunks.extend(section_chunks)

        # Merge/split to respect token limits
        return self._balance_chunks(chunks)

    def _parse_markdown_sections(self, text: str) -> list[Section]:
        """Parse markdown into hierarchical sections.

        Args:
            text: Markdown text.

        Returns:
            List of top-level Section objects.
        """
        # Regex for markdown headings
        heading_pattern = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

        sections = []
        current_pos = 0
        last_heading = None
        last_level = 0
        last_start = 0

        for match in heading_pattern.finditer(text):
            # Get content before this heading
            content_before = text[last_start:match.start()].strip()

            if current_pos == 0 and content_before:
                # Content before first heading
                sections.append(Section(heading=None, level=0, content=content_before))

            elif last_heading is not None:
                # Content of previous section
                sections.append(Section(heading=last_heading, level=last_level, content=content_before))

            # Update for current heading
            last_heading = match.group(2).strip()
            last_level = len(match.group(1))
            last_start = match.end()
            current_pos = match.end()

        # Handle remaining content after last heading
        remaining = text[last_start:].strip()
        if last_heading is not None:
            sections.append(Section(heading=last_heading, level=last_level, content=remaining))
        elif remaining and not sections:
            sections.append(Section(heading=None, level=0, content=remaining))

        return sections

    def _flatten_section(self, section: Section) -> list[tuple[str | None, str]]:
        """Flatten a section into (title, text) chunks.

        Args:
            section: Section to flatten.

        Returns:
            List of (title, text) tuples.
        """
        chunks = []
        title = section.heading

        if section.content:
            # Split content by paragraphs (double newlines)
            paragraphs = re.split(r"\n\n+", section.content)
            for para in paragraphs:
                para = para.strip()
                if para:
                    chunks.append((title, para))

        return chunks

    def _chunk_text(self, text: str) -> list[tuple[str | None, str]]:
        """Chunk plain text by blank lines.

        Args:
            text: Plain text.

        Returns:
            List of (None, text) tuples.
        """
        paragraphs = re.split(r"\n\n+", text)
        chunks = [(None, p.strip()) for p in paragraphs if p.strip()]
        return self._balance_chunks(chunks)

    def _chunk_pdf(self, text: str) -> list[tuple[str | None, str]]:
        """Chunk PDF text (already extracted).

        PDF text has pages joined by double newlines.
        Split by blank lines within pages.

        Args:
            text: Extracted PDF text.

        Returns:
            List of (None, text) tuples.
        """
        # Same as plain text - paragraphs separated by blank lines
        return self._chunk_text(text)

    def _balance_chunks(
        self,
        chunks: list[tuple[str | None, str]],
    ) -> list[tuple[str | None, str]]:
        """Balance chunks to respect token limits.

        Merges small chunks and splits large ones.

        Args:
            chunks: List of (title, text) tuples.

        Returns:
            Balanced list of chunks.
        """
        if not chunks:
            return []

        balanced = []
        current_title = None
        current_text = ""
        current_tokens = 0

        for title, text in chunks:
            text_tokens = self.token_counter.count(text)

            # If this chunk alone exceeds max, split it
            if text_tokens > self.max_chunk_tokens:
                # First, flush current buffer
                if current_text:
                    balanced.append((current_title, current_text.strip()))
                    current_text = ""
                    current_tokens = 0

                # Split large chunk by sentences
                split_chunks = self._split_large_chunk(title, text)
                balanced.extend(split_chunks)
                current_title = title
                continue

            # Check if adding to current would exceed max
            potential_tokens = current_tokens + text_tokens
            if potential_tokens > self.max_chunk_tokens and current_text:
                # Flush current
                balanced.append((current_title, current_text.strip()))
                current_text = text
                current_tokens = text_tokens
                current_title = title
            else:
                # Merge with current
                if current_text:
                    current_text += "\n\n" + text
                else:
                    current_text = text
                    current_title = title
                current_tokens = self.token_counter.count(current_text)

        # Flush remaining
        if current_text:
            balanced.append((current_title, current_text.strip()))

        return balanced

    def _split_large_chunk(
        self,
        title: str | None,
        text: str,
    ) -> list[tuple[str | None, str]]:
        """Split a large chunk into smaller pieces.

        Splits by sentences, trying to keep related content together.

        Args:
            title: Section title.
            text: Text to split.

        Returns:
            List of (title, text) tuples.
        """
        # Split by sentences
        sentences = re.split(r"(?<=[.!?])\s+", text)

        chunks = []
        current = ""
        current_tokens = 0

        for sentence in sentences:
            sentence_tokens = self.token_counter.count(sentence)

            # If single sentence exceeds max, add it as-is
            if sentence_tokens > self.max_chunk_tokens:
                if current:
                    chunks.append((title, current.strip()))
                    current = ""
                    current_tokens = 0
                # Truncate very long sentence
                truncated = self.token_counter.truncate_to_tokens(
                    sentence, self.max_chunk_tokens
                )
                chunks.append((title, truncated))
                continue

            potential = current_tokens + sentence_tokens + 1  # +1 for space
            if potential > self.max_chunk_tokens and current:
                chunks.append((title, current.strip()))
                current = sentence
                current_tokens = sentence_tokens
            else:
                if current:
                    current += " " + sentence
                else:
                    current = sentence
                current_tokens = self.token_counter.count(current)

        if current:
            chunks.append((title, current.strip()))

        return chunks


def chunk_documents(
    documents: list[tuple[str | Path, str, str]],
    max_chunk_tokens: int = 512,
    min_chunk_tokens: int = 50,
) -> list[Passage]:
    """Chunk multiple documents into passages.

    Args:
        documents: List of (source, content, file_type) tuples.
        max_chunk_tokens: Maximum tokens per chunk.
        min_chunk_tokens: Minimum tokens per chunk.

    Returns:
        List of all passages with sequential IDs.
    """
    chunker = Chunker(
        max_chunk_tokens=max_chunk_tokens,
        min_chunk_tokens=min_chunk_tokens,
    )

    all_passages = []
    current_index = 0

    for source, content, file_type in documents:
        passages = chunker.chunk(
            text=content,
            source=source,
            file_type=file_type,
            start_index=current_index,
        )
        all_passages.extend(passages)
        current_index += len(passages)

    return all_passages
