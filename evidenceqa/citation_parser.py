"""Citation parsing and validation for Evidence Pack Q&A Assistant."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Set


@dataclass
class CitationValidationResult:
    """Result of citation validation.

    Attributes:
        valid_citations: Citations that exist in evidence pack.
        invalid_citations: Citations that don't exist.
        undeclared_citations: Citations in text but not in citations list.
        is_valid: True if all citations are valid.
    """

    valid_citations: list[str]
    invalid_citations: list[str]
    undeclared_citations: list[str]
    is_valid: bool


class CitationParser:
    """Parse and validate citations in answer text.

    Citations are expected in format [C000001] where:
    - C is literal
    - 6 digits follow (zero-padded)
    """

    # Strict pattern: [C followed by exactly 6 digits]
    CITATION_PATTERN = re.compile(r"\[C(\d{6})\]")

    # Lenient pattern: [C followed by any digits, with optional spaces, case-insensitive]
    LENIENT_PATTERN = re.compile(r"\[\s*C\s*(\d+)\s*\]", re.IGNORECASE)

    def extract_citations(self, text: str) -> list[str]:
        """Extract citation IDs from text using strict pattern.

        Args:
            text: Text containing citations.

        Returns:
            List of citation IDs (e.g., ["C000001", "C000002"]).
        """
        matches = self.CITATION_PATTERN.findall(text)
        return [f"C{match}" for match in matches]

    def extract_citations_lenient(self, text: str) -> list[str]:
        """Extract citations with lenient matching.

        Handles variations like [C 123], [c000001], [C123].

        Args:
            text: Text containing citations.

        Returns:
            List of normalized citation IDs.
        """
        matches = self.LENIENT_PATTERN.findall(text)
        return [self.normalize_citation_id(match) for match in matches]

    def extract_unique_citations(self, text: str) -> list[str]:
        """Extract unique citations preserving order of first appearance.

        Args:
            text: Text containing citations.

        Returns:
            List of unique citation IDs in order of appearance.
        """
        seen = set()
        unique = []
        for cid in self.extract_citations(text):
            if cid not in seen:
                seen.add(cid)
                unique.append(cid)
        return unique

    def normalize_citation_id(self, raw_id: str) -> str:
        """Normalize a citation ID to standard format C000XXX.

        Handles: "123", "C123", "c000123", "C 456"

        Args:
            raw_id: Raw citation ID or just digits.

        Returns:
            Normalized ID like C000123.

        Raises:
            ValueError: If no digits found in ID.
        """
        # Extract digits
        digits = re.sub(r"\D", "", raw_id)
        if not digits:
            raise ValueError(f"No digits found in citation ID: {raw_id}")
        return f"C{int(digits):06d}"

    def validate_citations(
        self,
        answer_text: str,
        declared_citations: list[str],
        evidence_pack_ids: Set[str],
    ) -> CitationValidationResult:
        """Validate citations against evidence pack.

        Args:
            answer_text: Answer text with inline citations.
            declared_citations: Citations declared in response JSON.
            evidence_pack_ids: Set of valid passage IDs.

        Returns:
            CitationValidationResult with validation details.
        """
        # Extract citations from answer text
        inline_citations = set(self.extract_citations(answer_text))
        declared_set = set(declared_citations)

        # All citations referenced
        all_citations = inline_citations | declared_set

        # Check validity
        valid = []
        invalid = []
        for cid in sorted(all_citations):
            if cid in evidence_pack_ids:
                valid.append(cid)
            else:
                invalid.append(cid)

        # Find undeclared (in text but not in declared list)
        undeclared = sorted(inline_citations - declared_set)

        return CitationValidationResult(
            valid_citations=valid,
            invalid_citations=invalid,
            undeclared_citations=undeclared,
            is_valid=len(invalid) == 0,
        )

    def find_citation_positions(
        self, text: str
    ) -> list[tuple[int, int, str]]:
        """Find positions of all citations in text.

        Args:
            text: Text to search.

        Returns:
            List of (start, end, citation_id) tuples.
        """
        positions = []
        for match in self.CITATION_PATTERN.finditer(text):
            cid = f"C{match.group(1)}"
            positions.append((match.start(), match.end(), cid))
        return positions

    def highlight_citations(
        self,
        text: str,
        highlight_start: str = "**",
        highlight_end: str = "**",
    ) -> str:
        """Highlight citations in text.

        Args:
            text: Text with citations.
            highlight_start: String to insert before citation.
            highlight_end: String to insert after citation.

        Returns:
            Text with highlighted citations.
        """
        # Process in reverse order to maintain positions
        positions = self.find_citation_positions(text)

        result = text
        for start, end, _ in reversed(positions):
            citation = result[start:end]
            result = (
                result[:start]
                + highlight_start
                + citation
                + highlight_end
                + result[end:]
            )

        return result

    def remove_citations(self, text: str) -> str:
        """Remove all citations from text.

        Args:
            text: Text with citations.

        Returns:
            Text without citations.
        """
        return self.CITATION_PATTERN.sub("", text)

    def count_citations(self, text: str) -> dict[str, int]:
        """Count occurrences of each citation.

        Args:
            text: Text with citations.

        Returns:
            Dict mapping citation ID to count.
        """
        counts: dict[str, int] = {}
        for cid in self.extract_citations(text):
            counts[cid] = counts.get(cid, 0) + 1
        return counts


# Module-level convenience functions
_parser = CitationParser()


def extract_citations(text: str) -> list[str]:
    """Extract citation IDs from text.

    Args:
        text: Text containing citations.

    Returns:
        List of citation IDs.
    """
    return _parser.extract_citations(text)


def validate_citations(
    answer_text: str,
    declared_citations: list[str],
    evidence_pack_ids: Set[str],
) -> CitationValidationResult:
    """Validate citations against evidence pack.

    Args:
        answer_text: Answer text with inline citations.
        declared_citations: Citations declared in response JSON.
        evidence_pack_ids: Set of valid passage IDs.

    Returns:
        CitationValidationResult with validation details.
    """
    return _parser.validate_citations(
        answer_text, declared_citations, evidence_pack_ids
    )


def normalize_citation_id(raw_id: str) -> str:
    """Normalize a citation ID to standard format.

    Args:
        raw_id: Raw citation ID.

    Returns:
        Normalized ID like C000123.
    """
    return _parser.normalize_citation_id(raw_id)
