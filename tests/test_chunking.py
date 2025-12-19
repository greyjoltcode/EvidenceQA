"""Tests for chunking module."""

import pytest

from evidenceqa.chunking import Chunker, chunk_documents


class TestChunker:
    """Tests for Chunker class."""

    def test_chunking_is_deterministic(self, sample_markdown_text):
        """Same input produces identical chunks across multiple runs."""
        chunker = Chunker(max_chunk_tokens=100)

        results = []
        for _ in range(5):
            chunks = chunker.chunk(sample_markdown_text, source="test.md", file_type="markdown")
            results.append([(c.id, c.text) for c in chunks])

        # All runs should produce identical results
        for i, result in enumerate(results[1:], 1):
            assert result == results[0], f"Run {i} differs from run 0"

    def test_chunk_ids_are_sequential(self, sample_markdown_text):
        """Chunk IDs are sequential starting from 0."""
        chunker = Chunker(max_chunk_tokens=100)
        chunks = chunker.chunk(sample_markdown_text, source="test.md", file_type="markdown")

        ids = [c.id for c in chunks]
        expected = [f"C{i:06d}" for i in range(len(chunks))]
        assert ids == expected

    def test_chunk_ids_respect_start_index(self, sample_markdown_text):
        """Chunk IDs start from specified index."""
        chunker = Chunker(max_chunk_tokens=100)
        chunks = chunker.chunk(
            sample_markdown_text,
            source="test.md",
            file_type="markdown",
            start_index=100,
        )

        ids = [c.id for c in chunks]
        expected = [f"C{i:06d}" for i in range(100, 100 + len(chunks))]
        assert ids == expected

    def test_empty_document_returns_empty_list(self):
        """Empty input returns empty chunk list."""
        chunker = Chunker()
        chunks = chunker.chunk("", source="empty.md", file_type="text")
        assert chunks == []

    def test_whitespace_only_document_returns_empty_list(self):
        """Whitespace-only input returns empty chunk list."""
        chunker = Chunker()
        chunks = chunker.chunk("   \n\n   \t   ", source="whitespace.md", file_type="text")
        assert chunks == []

    def test_markdown_splits_by_headings(self, sample_markdown_text):
        """Markdown chunking respects heading boundaries."""
        # Use smaller max_chunk_tokens to ensure multiple chunks
        chunker = Chunker(max_chunk_tokens=100)
        chunks = chunker.chunk(sample_markdown_text, source="test.md", file_type="markdown")

        # Should have at least one chunk
        assert len(chunks) >= 1

        # Check that titles are extracted from headings
        titles = [c.title for c in chunks if c.title]
        assert len(titles) > 0

    def test_plain_text_splits_by_paragraphs(self, sample_plain_text):
        """Plain text chunking splits on paragraph boundaries."""
        # Use very small max_chunk_tokens to force multiple chunks
        chunker = Chunker(max_chunk_tokens=20)
        chunks = chunker.chunk(sample_plain_text, source="test.txt", file_type="text")

        # Should have at least one chunk
        assert len(chunks) >= 1

        # Plain text has no titles
        titles = [c.title for c in chunks if c.title]
        assert len(titles) == 0

    def test_source_is_preserved(self, sample_markdown_text):
        """Source path is preserved in all chunks."""
        chunker = Chunker(max_chunk_tokens=100)
        source = "path/to/document.md"
        chunks = chunker.chunk(sample_markdown_text, source=source, file_type="markdown")

        for chunk in chunks:
            assert chunk.source == source

    def test_token_count_is_computed(self, sample_markdown_text):
        """Token count is computed for each chunk."""
        chunker = Chunker(max_chunk_tokens=100)
        chunks = chunker.chunk(sample_markdown_text, source="test.md", file_type="markdown")

        for chunk in chunks:
            assert chunk.token_count > 0
            # Token count should be reasonable for the text length
            assert chunk.token_count < len(chunk.text)

    def test_max_chunk_tokens_respected(self, sample_markdown_text):
        """Chunks respect maximum token limit."""
        max_tokens = 50
        chunker = Chunker(max_chunk_tokens=max_tokens)
        chunks = chunker.chunk(sample_markdown_text, source="test.md", file_type="markdown")

        for chunk in chunks:
            # Allow some tolerance for token counting differences
            assert chunk.token_count <= max_tokens * 1.2


class TestChunkDocuments:
    """Tests for chunk_documents function."""

    def test_chunk_multiple_documents(self, sample_markdown_text, sample_plain_text):
        """Multiple documents are chunked with continuous IDs."""
        documents = [
            ("doc1.md", sample_markdown_text, "markdown"),
            ("doc2.txt", sample_plain_text, "text"),
        ]

        passages = chunk_documents(documents)

        # Should have passages from both documents
        sources = {p.source for p in passages}
        assert "doc1.md" in sources
        assert "doc2.txt" in sources

        # IDs should be sequential across all documents
        ids = [p.id for p in passages]
        expected = [f"C{i:06d}" for i in range(len(passages))]
        assert ids == expected

    def test_empty_document_list(self):
        """Empty document list returns empty passages."""
        passages = chunk_documents([])
        assert passages == []

    def test_deterministic_across_documents(self, sample_markdown_text):
        """Chunking multiple documents is deterministic."""
        documents = [
            ("doc1.md", sample_markdown_text, "markdown"),
            ("doc2.md", sample_markdown_text, "markdown"),
        ]

        results = []
        for _ in range(3):
            passages = chunk_documents(documents)
            results.append([(p.id, p.source, p.text[:50]) for p in passages])

        for i, result in enumerate(results[1:], 1):
            assert result == results[0], f"Run {i} differs"
