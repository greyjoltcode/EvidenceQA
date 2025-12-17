"""Verification logic for Evidence Pack Q&A Assistant."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from evidenceqa.citation_parser import CitationParser, extract_citations
from evidenceqa.json_parser import AnswerResponse, parse_verify
from evidenceqa.prompt import build_verify_prompt
from evidenceqa.retrieve import ScoredPassage, filter_by_ids, merge_passages

if TYPE_CHECKING:
    from collections.abc import Sequence

    from evidenceqa.chunking import Passage

logger = logging.getLogger(__name__)


class LLMProtocol(Protocol):
    """Protocol for LLM client."""

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        """Generate response from LLM."""
        ...


@dataclass
class VerifyResult:
    """Result of verification.

    Attributes:
        passed: True if verification passed without changes.
        original_answer: The original answer that was verified.
        final_answer: The final answer (original if passed, corrected otherwise).
        corrections_made: List of corrections applied.
        attempts: Number of verification attempts made.
    """

    passed: bool
    original_answer: AnswerResponse
    final_answer: AnswerResponse
    corrections_made: list[str]
    attempts: int


class Verifier:
    """Verify and correct answers against evidence pack.

    Uses a second LLM call to verify that citations are accurate
    and claims are supported by the evidence.
    """

    def __init__(
        self,
        llm_client: LLMProtocol,
        max_verify_passages: int = 10,
    ) -> None:
        """Initialize verifier.

        Args:
            llm_client: LLM client for verification calls.
            max_verify_passages: Maximum passages to include in verify prompt.
        """
        self.llm_client = llm_client
        self.max_verify_passages = max_verify_passages
        self.citation_parser = CitationParser()

    def verify(
        self,
        evidence_pack: Sequence[ScoredPassage],
        draft_answer: AnswerResponse,
        max_attempts: int = 1,
    ) -> VerifyResult:
        """Verify an answer against the evidence pack.

        Args:
            evidence_pack: Full evidence pack used for generation.
            draft_answer: Draft answer to verify.
            max_attempts: Maximum verification attempts.

        Returns:
            VerifyResult with verification outcome.
        """
        current_answer = draft_answer
        all_corrections: list[str] = []

        for attempt in range(max_attempts):
            logger.debug(f"Verification attempt {attempt + 1}/{max_attempts}")

            # Select passages for verification
            verify_passages = self._select_verify_passages(
                evidence_pack, current_answer
            )

            # Build and send verify prompt
            system_prompt, user_message = build_verify_prompt(
                verify_passages,
                current_answer.to_dict(),
            )

            try:
                response = self.llm_client.generate(
                    system_prompt,
                    user_message,
                )

                verify_response = parse_verify(response)

                if verify_response.passed:
                    logger.debug("Verification passed")
                    return VerifyResult(
                        passed=True,
                        original_answer=draft_answer,
                        final_answer=current_answer,
                        corrections_made=all_corrections,
                        attempts=attempt + 1,
                    )

                # Apply corrections
                if verify_response.corrected_answer:
                    current_answer = verify_response.corrected_answer
                    all_corrections.extend(verify_response.corrections_made)
                    logger.debug(f"Applied corrections: {verify_response.corrections_made}")

            except Exception as e:
                logger.warning(f"Verification attempt {attempt + 1} failed: {e}")
                # Continue with current answer

        # Return best effort result
        return VerifyResult(
            passed=False,
            original_answer=draft_answer,
            final_answer=current_answer,
            corrections_made=all_corrections,
            attempts=max_attempts,
        )

    def _select_verify_passages(
        self,
        evidence_pack: Sequence[ScoredPassage],
        answer: AnswerResponse,
    ) -> list[ScoredPassage]:
        """Select passages to include in verification prompt.

        Includes all cited passages plus top-scoring uncited passages
        up to max_verify_passages limit.

        Args:
            evidence_pack: Full evidence pack.
            answer: Answer containing citations.

        Returns:
            Selected passages for verification.
        """
        # Get all cited passage IDs
        inline_citations = set(extract_citations(answer.answer))
        declared_citations = set(answer.citations)
        all_cited = inline_citations | declared_citations

        # Separate cited and uncited passages
        cited_passages = filter_by_ids(list(evidence_pack), all_cited)
        uncited_passages = [sp for sp in evidence_pack if sp.id not in all_cited]

        # Merge: all cited + top uncited up to limit
        remaining_slots = max(0, self.max_verify_passages - len(cited_passages))
        top_uncited = uncited_passages[:remaining_slots]

        return merge_passages(cited_passages, top_uncited, self.max_verify_passages)

    def quick_validate(
        self,
        evidence_pack_ids: set[str],
        answer: AnswerResponse,
    ) -> tuple[bool, list[str]]:
        """Quick validation without LLM call.

        Checks if all cited passage IDs exist in the evidence pack.

        Args:
            evidence_pack_ids: Set of valid passage IDs.
            answer: Answer to validate.

        Returns:
            Tuple of (is_valid, list of invalid citation IDs).
        """
        inline_citations = set(extract_citations(answer.answer))
        declared_citations = set(answer.citations)
        all_cited = inline_citations | declared_citations

        invalid = [cid for cid in all_cited if cid not in evidence_pack_ids]

        return len(invalid) == 0, invalid


def verify_answer(
    llm_client: LLMProtocol,
    evidence_pack: Sequence[ScoredPassage],
    draft_answer: AnswerResponse,
    max_attempts: int = 1,
    max_verify_passages: int = 10,
) -> VerifyResult:
    """Verify an answer against the evidence pack.

    Convenience function that creates a Verifier and runs verification.

    Args:
        llm_client: LLM client for verification.
        evidence_pack: Evidence pack used for generation.
        draft_answer: Answer to verify.
        max_attempts: Maximum verification attempts.
        max_verify_passages: Maximum passages in verify prompt.

    Returns:
        VerifyResult with verification outcome.
    """
    verifier = Verifier(
        llm_client=llm_client,
        max_verify_passages=max_verify_passages,
    )
    return verifier.verify(
        evidence_pack=evidence_pack,
        draft_answer=draft_answer,
        max_attempts=max_attempts,
    )


def quick_validate_citations(
    evidence_pack_ids: set[str],
    answer: AnswerResponse,
) -> tuple[bool, list[str]]:
    """Quick validation of citations without LLM call.

    Args:
        evidence_pack_ids: Set of valid passage IDs.
        answer: Answer to validate.

    Returns:
        Tuple of (is_valid, list of invalid citation IDs).
    """
    verifier = Verifier(llm_client=None)  # type: ignore
    return verifier.quick_validate(evidence_pack_ids, answer)
