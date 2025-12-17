"""Prompt templates for Evidence Pack Q&A Assistant."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from evidenceqa.chunking import Passage
    from evidenceqa.retrieve import ScoredPassage

# System prompt for answer generation
ANSWER_SYSTEM_PROMPT = """You are an Evidence Pack Q&A Assistant. Your role is to answer questions using ONLY the provided Evidence Pack.

STRICT RULES:
1. Every factual statement in your answer MUST be supported by at least one citation.
2. Citations use the format [C000123] where the ID matches a passage in the Evidence Pack.
3. Multiple citations per sentence are allowed: "The compound is effective [C000001] and safe [C000002]."
4. If the Evidence Pack does not contain sufficient information to answer the question, respond with "Not in evidence." and describe what information would be needed.
5. Do not use any external knowledge. Only use information from the Evidence Pack.
6. Do not speculate or infer beyond what is explicitly stated in the passages.

OUTPUT FORMAT:
You must respond with valid JSON in exactly this structure:
{
  "answer": "Your answer text with [C000123] citations inline.",
  "citations": ["C000123", "C000456"],
  "missing_info": ["Description of any information needed but not found"],
  "confidence": "low|medium|high"
}

CONFIDENCE LEVELS:
- "high": All claims are directly supported by clear passages
- "medium": Some claims require interpretation of evidence
- "low": Evidence is indirect or partially relevant

Respond ONLY with the JSON object. No additional text."""

# System prompt for verification
VERIFY_SYSTEM_PROMPT = """You are a Citation Verification Assistant. Your role is to verify that a draft answer correctly cites the Evidence Pack.

VERIFICATION RULES:
1. Every factual claim in the answer must have a supporting citation.
2. Each citation [C000XXX] must correspond to a passage that actually supports the claim.
3. Citations must not be fabricated (the ID must exist in the Evidence Pack).
4. Claims without sufficient evidence should be marked for revision.

VERIFICATION PROCESS:
1. For each citation in the answer, verify the passage supports the claim.
2. Check for uncited factual claims that need citations.
3. Check for incorrect or misleading citations.

OUTPUT FORMAT:
If the answer passes verification, respond:
{"verdict": "pass"}

If the answer needs correction, provide the corrected answer JSON:
{
  "answer": "Corrected answer text with proper [C000123] citations.",
  "citations": ["C000123"],
  "missing_info": ["Any information still missing"],
  "confidence": "low|medium|high",
  "corrections_made": ["List of corrections applied"]
}

Respond ONLY with the JSON object. No additional text."""


class PromptBuilder:
    """Build prompts for LLM calls."""

    def __init__(self) -> None:
        """Initialize prompt builder."""
        self.answer_system_prompt = ANSWER_SYSTEM_PROMPT
        self.verify_system_prompt = VERIFY_SYSTEM_PROMPT

    def format_evidence_pack(
        self,
        passages: Sequence[Passage | ScoredPassage],
    ) -> str:
        """Format passages into evidence pack text.

        Args:
            passages: Sequence of passages or scored passages.

        Returns:
            Formatted evidence pack string.
        """
        parts = []
        for p in passages:
            # Handle both Passage and ScoredPassage
            if hasattr(p, "passage"):
                passage = p.passage  # type: ignore
            else:
                passage = p

            lines = [
                f"--- PASSAGE {passage.id} ---",
                f"Source: {passage.source}",
            ]
            if passage.title:
                lines.append(f"Title: {passage.title}")
            lines.extend([
                "",
                passage.text,
                "",
                "--- END PASSAGE ---",
            ])
            parts.append("\n".join(lines))

        return "\n\n".join(parts)

    def build_answer_prompt(
        self,
        question: str,
        passages: Sequence[Passage | ScoredPassage],
    ) -> tuple[str, str]:
        """Build prompt for answer generation.

        Args:
            question: User's question.
            passages: Evidence pack passages.

        Returns:
            Tuple of (system_prompt, user_message).
        """
        evidence_pack = self.format_evidence_pack(passages)

        user_message = f"""QUESTION:
{question}

EVIDENCE PACK:
{evidence_pack}

Provide your answer as JSON."""

        return self.answer_system_prompt, user_message

    def build_verify_prompt(
        self,
        passages: Sequence[Passage | ScoredPassage],
        draft_answer: dict,
    ) -> tuple[str, str]:
        """Build prompt for verification.

        Args:
            passages: Evidence pack passages (cited + top relevant).
            draft_answer: Draft answer dictionary to verify.

        Returns:
            Tuple of (system_prompt, user_message).
        """
        evidence_pack = self.format_evidence_pack(passages)

        # Format draft answer for display
        import json
        draft_json = json.dumps(draft_answer, indent=2)

        user_message = f"""EVIDENCE PACK:
{evidence_pack}

DRAFT ANSWER TO VERIFY:
{draft_json}

Verify the citations and provide your verdict as JSON."""

        return self.verify_system_prompt, user_message

    def estimate_prompt_tokens(
        self,
        question: str,
        passages: Sequence[Passage | ScoredPassage],
    ) -> int:
        """Estimate token count for answer prompt.

        Uses pre-computed passage token counts plus overhead.

        Args:
            question: User's question.
            passages: Evidence pack passages.

        Returns:
            Estimated total tokens.
        """
        # System prompt is roughly 350 tokens
        system_tokens = 350

        # Question tokens (rough estimate: 1 token per 4 chars)
        question_tokens = len(question) // 4 + 10

        # Passage tokens
        passage_tokens = 0
        for p in passages:
            if hasattr(p, "passage"):
                passage_tokens += p.passage.token_count  # type: ignore
            else:
                passage_tokens += p.token_count  # type: ignore
            # Add overhead for formatting (~30 tokens per passage)
            passage_tokens += 30

        return system_tokens + question_tokens + passage_tokens


# Module-level convenience functions
_builder = PromptBuilder()


def build_answer_prompt(
    question: str,
    passages: Sequence[Passage | ScoredPassage],
) -> tuple[str, str]:
    """Build prompt for answer generation.

    Args:
        question: User's question.
        passages: Evidence pack passages.

    Returns:
        Tuple of (system_prompt, user_message).
    """
    return _builder.build_answer_prompt(question, passages)


def build_verify_prompt(
    passages: Sequence[Passage | ScoredPassage],
    draft_answer: dict,
) -> tuple[str, str]:
    """Build prompt for verification.

    Args:
        passages: Evidence pack passages.
        draft_answer: Draft answer to verify.

    Returns:
        Tuple of (system_prompt, user_message).
    """
    return _builder.build_verify_prompt(passages, draft_answer)


def format_evidence_pack(
    passages: Sequence[Passage | ScoredPassage],
) -> str:
    """Format passages into evidence pack text.

    Args:
        passages: Sequence of passages.

    Returns:
        Formatted evidence pack string.
    """
    return _builder.format_evidence_pack(passages)
