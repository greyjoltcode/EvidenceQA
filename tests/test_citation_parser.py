"""Tests for citation parser module."""

import pytest

from evidenceqa.citation_parser import CitationParser, extract_citations, normalize_citation_id


class TestCitationParser:
    """Tests for CitationParser class."""

    @pytest.fixture
    def parser(self):
        """Create parser instance."""
        return CitationParser()

    def test_extract_single_citation(self, parser):
        """Extract single citation from text."""
        text = "The compound is safe [C000001]."
        citations = parser.extract_citations(text)
        assert citations == ["C000001"]

    def test_extract_multiple_citations(self, parser):
        """Extract multiple citations from text."""
        text = "Results [C000001] showed efficacy [C000002] and safety [C000003]."
        citations = parser.extract_citations(text)
        assert citations == ["C000001", "C000002", "C000003"]

    def test_extract_adjacent_citations(self, parser):
        """Extract adjacent citations."""
        text = "Multiple sources confirm this [C000001][C000002]."
        citations = parser.extract_citations(text)
        assert citations == ["C000001", "C000002"]

    def test_extract_citations_preserves_order(self, parser):
        """Citations are returned in order of appearance."""
        text = "First [C000003], then [C000001], finally [C000002]."
        citations = parser.extract_citations(text)
        assert citations == ["C000003", "C000001", "C000002"]

    def test_no_citations_returns_empty_list(self, parser):
        """Text without citations returns empty list."""
        text = "This text has no citations."
        citations = parser.extract_citations(text)
        assert citations == []

    def test_lenient_extraction_with_spaces(self, parser):
        """Lenient pattern handles spaces."""
        text = "Results [ C000001 ] are conclusive."
        # Strict pattern should not match
        strict = parser.extract_citations(text)
        assert strict == []
        # Lenient pattern should handle it
        lenient = parser.extract_citations_lenient(text)
        assert lenient == ["C000001"]

    def test_lenient_extraction_normalizes_ids(self, parser):
        """Lenient extraction normalizes IDs."""
        text = "Results [C123] and [c456]."
        lenient = parser.extract_citations_lenient(text)
        assert lenient == ["C000123", "C000456"]

    def test_extract_unique_citations(self, parser):
        """Extract unique citations in order."""
        text = "First [C000001], again [C000001], then [C000002]."
        unique = parser.extract_unique_citations(text)
        assert unique == ["C000001", "C000002"]

    def test_validate_citations_all_valid(self, parser):
        """Validation passes when all citations exist."""
        evidence_ids = {"C000001", "C000002", "C000003"}
        result = parser.validate_citations(
            answer_text="Safe [C000001] and effective [C000002].",
            declared_citations=["C000001", "C000002"],
            evidence_pack_ids=evidence_ids,
        )

        assert result.is_valid
        assert sorted(result.valid_citations) == ["C000001", "C000002"]
        assert result.invalid_citations == []

    def test_validate_citations_with_invalid(self, parser):
        """Validation fails when citation doesn't exist."""
        evidence_ids = {"C000001", "C000002"}
        result = parser.validate_citations(
            answer_text="Safe [C000001] and tested [C000999].",
            declared_citations=["C000001", "C000999"],
            evidence_pack_ids=evidence_ids,
        )

        assert not result.is_valid
        assert "C000999" in result.invalid_citations

    def test_validate_finds_undeclared_citations(self, parser):
        """Find citations in text but not in declared list."""
        evidence_ids = {"C000001", "C000002"}
        result = parser.validate_citations(
            answer_text="Safe [C000001] and [C000002].",
            declared_citations=["C000001"],  # Missing C000002
            evidence_pack_ids=evidence_ids,
        )

        assert "C000002" in result.undeclared_citations

    def test_normalize_citation_id_variants(self, parser):
        """Normalization handles various formats."""
        assert parser.normalize_citation_id("C123") == "C000123"
        assert parser.normalize_citation_id("c000123") == "C000123"
        assert parser.normalize_citation_id("123") == "C000123"
        assert parser.normalize_citation_id("C 456") == "C000456"

    def test_normalize_citation_id_error(self, parser):
        """Normalization raises error for invalid input."""
        with pytest.raises(ValueError):
            parser.normalize_citation_id("no-digits-here")

    def test_find_citation_positions(self, parser):
        """Find exact positions of citations."""
        text = "Result [C000001] shows [C000002] data."
        positions = parser.find_citation_positions(text)

        assert len(positions) == 2
        assert positions[0][2] == "C000001"
        assert positions[1][2] == "C000002"
        # Verify positions are correct
        assert text[positions[0][0] : positions[0][1]] == "[C000001]"

    def test_highlight_citations(self, parser):
        """Highlight citations in text."""
        text = "Result [C000001] shows data."
        highlighted = parser.highlight_citations(text, "**", "**")
        assert "**[C000001]**" in highlighted

    def test_remove_citations(self, parser):
        """Remove citations from text."""
        text = "Result [C000001] shows [C000002] data."
        cleaned = parser.remove_citations(text)
        assert "[C000001]" not in cleaned
        assert "[C000002]" not in cleaned
        assert "Result" in cleaned

    def test_count_citations(self, parser):
        """Count occurrences of each citation."""
        text = "First [C000001], again [C000001], then [C000002]."
        counts = parser.count_citations(text)
        assert counts["C000001"] == 2
        assert counts["C000002"] == 1


class TestModuleFunctions:
    """Tests for module-level convenience functions."""

    def test_extract_citations_function(self):
        """Module function works correctly."""
        citations = extract_citations("Test [C000001] citation.")
        assert citations == ["C000001"]

    def test_normalize_citation_id_function(self):
        """Module function works correctly."""
        normalized = normalize_citation_id("C123")
        assert normalized == "C000123"
