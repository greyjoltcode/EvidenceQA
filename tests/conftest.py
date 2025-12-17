"""Shared test fixtures for Evidence Pack Q&A Assistant."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from evidenceqa.chunking import Passage
from evidenceqa.llm_client import MockLLMClient

if TYPE_CHECKING:
    pass


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_markdown_text():
    """Sample markdown text for testing."""
    return """# Clinical Trial Report

## Executive Summary

This document summarizes the Phase 2 clinical trial for compound XYZ-42.
The trial was conducted between January 2023 and June 2023.

## Enrollment

The trial enrolled 200 participants across 15 clinical sites.
Inclusion criteria required participants to be between 18-65 years of age.

## Results

The primary efficacy endpoint was reduction in HbA1c levels at 12 weeks.
The trial met its primary endpoint with a mean reduction of 1.2% (p < 0.001).
"""


@pytest.fixture
def sample_plain_text():
    """Sample plain text for testing."""
    return """This is the first paragraph of plain text.
It contains multiple sentences about the topic.

This is the second paragraph.
It also has some information.

And here is a third paragraph with more content.
This should be split into separate chunks.
"""


@pytest.fixture
def sample_passages():
    """Sample passages for testing."""
    return [
        Passage(
            id="C000000",
            source="doc1.md",
            title="Executive Summary",
            text="The compound XYZ-42 showed efficacy in treating diabetes.",
            token_count=12,
        ),
        Passage(
            id="C000001",
            source="doc1.md",
            title="Enrollment",
            text="The trial enrolled 200 participants across 15 clinical sites.",
            token_count=11,
        ),
        Passage(
            id="C000002",
            source="doc2.md",
            title="Safety",
            text="The safety profile was acceptable with mild adverse events.",
            token_count=10,
        ),
        Passage(
            id="C000003",
            source="doc2.md",
            title="Results",
            text="HbA1c reduction of 1.2% was observed. Efficacy was confirmed.",
            token_count=12,
        ),
        Passage(
            id="C000004",
            source="doc3.md",
            title="Regulatory",
            text="The IND application requests Phase 3 authorization for diabetes treatment.",
            token_count=11,
        ),
    ]


@pytest.fixture
def sample_documents(temp_dir):
    """Create sample documents in temp directory."""
    doc1 = temp_dir / "clinical_trial.md"
    doc1.write_text("""# Clinical Trial Report

## Enrollment
The trial enrolled 200 participants across 15 clinical sites.

## Results
The primary endpoint showed a 1.2% HbA1c reduction.
""")

    doc2 = temp_dir / "safety.md"
    doc2.write_text("""# Safety Report

## Adverse Events
The safety profile was acceptable with mild events.

## Conclusions
No serious adverse events were attributed to the drug.
""")

    return temp_dir


@pytest.fixture
def mock_llm_client():
    """Mock LLM client for testing."""
    return MockLLMClient()


@pytest.fixture
def mock_answer_response():
    """Mock LLM response for answer generation."""
    return """{
    "answer": "The trial enrolled 200 participants [C000001] and showed a 1.2% HbA1c reduction [C000003].",
    "citations": ["C000001", "C000003"],
    "missing_info": [],
    "confidence": "high"
}"""


@pytest.fixture
def mock_verify_pass_response():
    """Mock LLM response for verification pass."""
    return '{"verdict": "pass"}'


@pytest.fixture
def mock_verify_correction_response():
    """Mock LLM response for verification with correction."""
    return """{
    "answer": "The trial enrolled 200 participants [C000001] and showed a 1.2% HbA1c reduction [C000003]. The safety profile was acceptable [C000002].",
    "citations": ["C000001", "C000002", "C000003"],
    "missing_info": [],
    "confidence": "high",
    "corrections_made": ["Added safety citation"]
}"""
