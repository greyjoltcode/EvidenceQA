"""Tests for prompt module."""

import pytest

from evidenceqa.chunking import Passage
from evidenceqa.prompt import PromptBuilder, build_answer_prompt, format_evidence_pack
from evidenceqa.retrieve import ScoredPassage


class TestPromptBuilder:
    """Tests for PromptBuilder class."""

    @pytest.fixture
    def builder(self):
        """Create builder instance."""
        return PromptBuilder()

    @pytest.fixture
    def sample_passages(self):
        """Sample passages for testing."""
        return [
            Passage(
                id="C000001",
                source="doc1.md",
                title="Section 1",
                text="First passage text content.",
                token_count=6,
            ),
            Passage(
                id="C000002",
                source="doc2.md",
                title=None,
                text="Second passage without title.",
                token_count=5,
            ),
        ]

    def test_format_evidence_pack_includes_ids(self, builder, sample_passages):
        """Evidence pack includes passage IDs."""
        formatted = builder.format_evidence_pack(sample_passages)

        assert "C000001" in formatted
        assert "C000002" in formatted

    def test_format_evidence_pack_includes_sources(self, builder, sample_passages):
        """Evidence pack includes source files."""
        formatted = builder.format_evidence_pack(sample_passages)

        assert "doc1.md" in formatted
        assert "doc2.md" in formatted

    def test_format_evidence_pack_includes_text(self, builder, sample_passages):
        """Evidence pack includes passage text."""
        formatted = builder.format_evidence_pack(sample_passages)

        assert "First passage text content" in formatted
        assert "Second passage without title" in formatted

    def test_format_evidence_pack_includes_titles(self, builder, sample_passages):
        """Evidence pack includes titles when present."""
        formatted = builder.format_evidence_pack(sample_passages)

        assert "Section 1" in formatted

    def test_format_evidence_pack_with_scored_passages(self, builder, sample_passages):
        """Evidence pack works with ScoredPassage objects."""
        scored = [ScoredPassage(passage=p, score=0.5) for p in sample_passages]
        formatted = builder.format_evidence_pack(scored)

        assert "C000001" in formatted
        assert "C000002" in formatted

    def test_build_answer_prompt_includes_question(self, builder, sample_passages):
        """Answer prompt includes the question."""
        question = "What are the trial results?"
        system, user = builder.build_answer_prompt(question, sample_passages)

        assert question in user

    def test_build_answer_prompt_includes_evidence(self, builder, sample_passages):
        """Answer prompt includes evidence pack."""
        question = "Test question"
        system, user = builder.build_answer_prompt(question, sample_passages)

        assert "C000001" in user
        assert "First passage text content" in user

    def test_build_answer_prompt_system_has_rules(self, builder, sample_passages):
        """System prompt contains citation rules."""
        question = "Test question"
        system, user = builder.build_answer_prompt(question, sample_passages)

        assert "citation" in system.lower()
        assert "JSON" in system
        assert "Evidence Pack" in system

    def test_build_answer_prompt_system_has_format(self, builder, sample_passages):
        """System prompt specifies output format."""
        question = "Test question"
        system, user = builder.build_answer_prompt(question, sample_passages)

        assert "answer" in system
        assert "citations" in system
        assert "confidence" in system

    def test_build_verify_prompt_includes_evidence(self, builder, sample_passages):
        """Verify prompt includes evidence pack."""
        draft = {"answer": "Test", "citations": ["C000001"]}
        system, user = builder.build_verify_prompt(sample_passages, draft)

        assert "C000001" in user
        assert "First passage text content" in user

    def test_build_verify_prompt_includes_draft(self, builder, sample_passages):
        """Verify prompt includes draft answer."""
        draft = {"answer": "Test answer", "citations": ["C000001"]}
        system, user = builder.build_verify_prompt(sample_passages, draft)

        assert "Test answer" in user

    def test_build_verify_prompt_system_has_rules(self, builder, sample_passages):
        """Verify system prompt contains verification rules."""
        draft = {"answer": "Test", "citations": []}
        system, user = builder.build_verify_prompt(sample_passages, draft)

        assert "verify" in system.lower() or "verification" in system.lower()
        assert "verdict" in system.lower()

    def test_estimate_prompt_tokens(self, builder, sample_passages):
        """Token estimation is reasonable."""
        question = "What are the results?"
        estimated = builder.estimate_prompt_tokens(question, sample_passages)

        # Should be positive and reasonable
        assert estimated > 0
        # Should account for system prompt + question + passages
        assert estimated > sum(p.token_count for p in sample_passages)


class TestModuleFunctions:
    """Tests for module-level convenience functions."""

    @pytest.fixture
    def sample_passages(self):
        return [
            Passage(
                id="C000001",
                source="doc.md",
                title="Test",
                text="Test content.",
                token_count=3,
            ),
        ]

    def test_build_answer_prompt_function(self, sample_passages):
        """Module function works correctly."""
        system, user = build_answer_prompt("Question?", sample_passages)
        assert "Question?" in user
        assert "C000001" in user

    def test_format_evidence_pack_function(self, sample_passages):
        """Module function works correctly."""
        formatted = format_evidence_pack(sample_passages)
        assert "C000001" in formatted


class TestPromptDelimiters:
    """Tests for passage delimiter formatting."""

    @pytest.fixture
    def builder(self):
        return PromptBuilder()

    def test_passage_has_start_delimiter(self, builder):
        """Each passage has start delimiter."""
        passage = Passage(
            id="C000001",
            source="doc.md",
            title=None,
            text="Content",
            token_count=1,
        )
        formatted = builder.format_evidence_pack([passage])
        assert "--- PASSAGE C000001 ---" in formatted

    def test_passage_has_end_delimiter(self, builder):
        """Each passage has end delimiter."""
        passage = Passage(
            id="C000001",
            source="doc.md",
            title=None,
            text="Content",
            token_count=1,
        )
        formatted = builder.format_evidence_pack([passage])
        assert "--- END PASSAGE ---" in formatted

    def test_multiple_passages_separated(self, builder):
        """Multiple passages are clearly separated."""
        passages = [
            Passage(id="C000001", source="doc.md", title=None, text="First", token_count=1),
            Passage(id="C000002", source="doc.md", title=None, text="Second", token_count=1),
        ]
        formatted = builder.format_evidence_pack(passages)

        # Count delimiters
        assert formatted.count("--- PASSAGE") == 2
        assert formatted.count("--- END PASSAGE ---") == 2
