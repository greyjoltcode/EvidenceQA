"""Tests for verifier module."""

import pytest

from evidenceqa.chunking import Passage
from evidenceqa.json_parser import AnswerResponse
from evidenceqa.llm_client import MockLLMClient
from evidenceqa.retrieve import ScoredPassage
from evidenceqa.verify import Verifier, verify_answer, quick_validate_citations


class TestVerifier:
    """Tests for Verifier class."""

    @pytest.fixture
    def mock_client(self):
        """Create mock LLM client."""
        return MockLLMClient()

    @pytest.fixture
    def verifier(self, mock_client):
        """Create verifier with mock client."""
        return Verifier(llm_client=mock_client, max_verify_passages=10)

    @pytest.fixture
    def sample_evidence(self):
        """Sample evidence pack."""
        passages = [
            Passage(
                id="C000001",
                source="doc.md",
                title="Section 1",
                text="The drug is safe.",
                token_count=5,
            ),
            Passage(
                id="C000002",
                source="doc.md",
                title="Section 2",
                text="Efficacy was 85%.",
                token_count=4,
            ),
        ]
        return [ScoredPassage(passage=p, score=0.5) for p in passages]

    @pytest.fixture
    def draft_answer(self):
        """Sample draft answer."""
        return AnswerResponse(
            answer="The drug is safe [C000001].",
            citations=["C000001"],
            missing_info=[],
            confidence="high",
        )

    def test_verify_passes_correct_citations(
        self, verifier, mock_client, sample_evidence, draft_answer
    ):
        """Verification passes when citations are correct."""
        mock_client.set_response('{"verdict": "pass"}')

        result = verifier.verify(sample_evidence, draft_answer)

        assert result.passed
        assert result.final_answer == draft_answer
        assert result.original_answer == draft_answer

    def test_verify_returns_corrections(
        self, verifier, mock_client, sample_evidence, draft_answer
    ):
        """Verification returns corrected answer when needed."""
        corrected_response = """{
            "answer": "The drug is safe [C000001] with 85% efficacy [C000002].",
            "citations": ["C000001", "C000002"],
            "missing_info": [],
            "confidence": "high",
            "corrections_made": ["Added efficacy citation"]
        }"""
        mock_client.set_response(corrected_response)

        result = verifier.verify(sample_evidence, draft_answer)

        assert not result.passed
        assert result.final_answer != result.original_answer
        assert "C000002" in result.final_answer.citations
        assert "Added efficacy citation" in result.corrections_made

    def test_verify_tracks_attempts(
        self, verifier, mock_client, sample_evidence, draft_answer
    ):
        """Verification tracks number of attempts."""
        mock_client.set_response('{"verdict": "pass"}')

        result = verifier.verify(sample_evidence, draft_answer, max_attempts=3)

        # Should pass on first attempt
        assert result.attempts == 1

    def test_verify_limits_passages(
        self, verifier, mock_client, draft_answer
    ):
        """Verifier limits passages sent for verification."""
        # Create large evidence pack
        passages = [
            Passage(
                id=f"C{i:06d}",
                source="doc.md",
                title=None,
                text=f"Passage {i} content.",
                token_count=3,
            )
            for i in range(50)
        ]
        large_evidence = [ScoredPassage(passage=p, score=0.5) for p in passages]

        mock_client.set_response('{"verdict": "pass"}')
        verifier.verify(large_evidence, draft_answer)

        # Check that prompt was sent
        assert len(mock_client.calls) == 1
        system_prompt, user_message = mock_client.calls[0]

        # Should not include all 50 passages
        passage_count = user_message.count("--- PASSAGE")
        assert passage_count <= verifier.max_verify_passages

    def test_verify_includes_cited_passages(
        self, verifier, mock_client, sample_evidence, draft_answer
    ):
        """Verifier always includes cited passages."""
        mock_client.set_response('{"verdict": "pass"}')

        result = verifier.verify(sample_evidence, draft_answer)

        system_prompt, user_message = mock_client.calls[0]
        assert "C000001" in user_message

    def test_quick_validate_all_valid(self, verifier, sample_evidence, draft_answer):
        """Quick validation passes when all citations valid."""
        evidence_ids = {sp.id for sp in sample_evidence}

        is_valid, invalid = verifier.quick_validate(evidence_ids, draft_answer)

        assert is_valid
        assert invalid == []

    def test_quick_validate_finds_invalid(self, verifier, sample_evidence):
        """Quick validation finds invalid citations."""
        evidence_ids = {sp.id for sp in sample_evidence}

        answer_with_invalid = AnswerResponse(
            answer="Test [C000001] and [C000999].",
            citations=["C000001", "C000999"],
            missing_info=[],
            confidence="high",
        )

        is_valid, invalid = verifier.quick_validate(evidence_ids, answer_with_invalid)

        assert not is_valid
        assert "C000999" in invalid


class TestModuleFunctions:
    """Tests for module-level convenience functions."""

    @pytest.fixture
    def mock_client(self):
        return MockLLMClient()

    @pytest.fixture
    def sample_evidence(self):
        passage = Passage(
            id="C000001",
            source="doc.md",
            title=None,
            text="Test content.",
            token_count=2,
        )
        return [ScoredPassage(passage=passage, score=0.5)]

    @pytest.fixture
    def draft_answer(self):
        return AnswerResponse(
            answer="Test [C000001].",
            citations=["C000001"],
            missing_info=[],
            confidence="high",
        )

    def test_verify_answer_function(
        self, mock_client, sample_evidence, draft_answer
    ):
        """Module function works correctly."""
        mock_client.set_response('{"verdict": "pass"}')

        result = verify_answer(
            llm_client=mock_client,
            evidence_pack=sample_evidence,
            draft_answer=draft_answer,
        )

        assert result.passed

    def test_quick_validate_function(self, sample_evidence, draft_answer):
        """Module function works correctly."""
        evidence_ids = {sp.id for sp in sample_evidence}

        is_valid, invalid = quick_validate_citations(evidence_ids, draft_answer)

        assert is_valid
        assert invalid == []


class TestVerifierEdgeCases:
    """Edge case tests for verifier."""

    @pytest.fixture
    def mock_client(self):
        return MockLLMClient()

    def test_verify_handles_empty_citations(self, mock_client):
        """Handle answer with no citations."""
        passage = Passage(
            id="C000001",
            source="doc.md",
            title=None,
            text="Test content.",
            token_count=2,
        )
        evidence = [ScoredPassage(passage=passage, score=0.5)]

        answer = AnswerResponse(
            answer="Not in evidence.",
            citations=[],
            missing_info=["Required information not found"],
            confidence="low",
        )

        mock_client.set_response('{"verdict": "pass"}')

        verifier = Verifier(llm_client=mock_client)
        result = verifier.verify(evidence, answer)

        assert result.passed

    def test_verify_handles_llm_error_gracefully(self, mock_client):
        """Handle LLM errors during verification."""
        passage = Passage(
            id="C000001",
            source="doc.md",
            title=None,
            text="Test.",
            token_count=1,
        )
        evidence = [ScoredPassage(passage=passage, score=0.5)]

        answer = AnswerResponse(
            answer="Test [C000001].",
            citations=["C000001"],
            missing_info=[],
            confidence="high",
        )

        # Set up client to return invalid response
        mock_client.set_response("Not valid JSON at all")

        verifier = Verifier(llm_client=mock_client)

        # Should not raise, returns best effort
        result = verifier.verify(evidence, answer)

        # Verification failed but answer should be preserved
        assert not result.passed
        assert result.final_answer.answer == answer.answer
