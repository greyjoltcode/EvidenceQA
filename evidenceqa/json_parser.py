"""Robust JSON parsing for LLM outputs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from evidenceqa.errors import JSONParseError


@dataclass
class AnswerResponse:
    """Structured answer response from LLM.

    Attributes:
        answer: The answer text with inline citations.
        citations: List of citation IDs referenced.
        missing_info: List of information not found in evidence.
        confidence: Confidence level (low/medium/high).
        raw_response: Original raw response from LLM.
    """

    answer: str
    citations: list[str]
    missing_info: list[str]
    confidence: str
    raw_response: str | None = None

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "answer": self.answer,
            "citations": self.citations,
            "missing_info": self.missing_info,
            "confidence": self.confidence,
        }


@dataclass
class VerifyResponse:
    """Verification response from LLM.

    Attributes:
        verdict: "pass" if verification passed.
        corrected_answer: Corrected answer if verification failed.
        corrections_made: List of corrections applied.
        raw_response: Original raw response from LLM.
    """

    verdict: str | None
    corrected_answer: AnswerResponse | None
    corrections_made: list[str]
    raw_response: str | None = None

    @property
    def passed(self) -> bool:
        """Check if verification passed."""
        return self.verdict == "pass"


class JSONParser:
    """Robust JSON parser for LLM outputs.

    Implements multiple parsing strategies with fallbacks:
    1. Direct JSON parse
    2. Extract from markdown code blocks
    3. Find JSON boundaries with regex
    4. Repair common formatting issues
    """

    def parse(self, raw_output: str) -> dict[str, Any]:
        """Parse JSON from LLM output.

        Tries multiple strategies to extract valid JSON.

        Args:
            raw_output: Raw text output from LLM.

        Returns:
            Parsed dictionary.

        Raises:
            JSONParseError: If all parsing strategies fail.
        """
        strategies = [
            ("direct", self._try_direct_parse),
            ("code_block", self._try_extract_code_block),
            ("regex", self._try_regex_extract),
            ("repair", self._try_repair),
        ]

        attempted = []
        for name, strategy in strategies:
            attempted.append(name)
            result = strategy(raw_output)
            if result is not None:
                return result

        raise JSONParseError(raw_output, attempted)

    def parse_answer_response(self, raw_output: str) -> AnswerResponse:
        """Parse an answer response from LLM.

        Args:
            raw_output: Raw text output from LLM.

        Returns:
            Validated AnswerResponse.

        Raises:
            JSONParseError: If parsing or validation fails.
        """
        data = self.parse(raw_output)
        validated = self._validate_answer_response(data)
        validated["raw_response"] = raw_output
        return AnswerResponse(**validated)

    def parse_verify_response(self, raw_output: str) -> VerifyResponse:
        """Parse a verification response from LLM.

        Args:
            raw_output: Raw text output from LLM.

        Returns:
            VerifyResponse object.

        Raises:
            JSONParseError: If parsing fails.
        """
        data = self.parse(raw_output)

        # Check if it's a "pass" verdict
        if data.get("verdict") == "pass":
            return VerifyResponse(
                verdict="pass",
                corrected_answer=None,
                corrections_made=[],
                raw_response=raw_output,
            )

        # Otherwise, it should be a corrected answer
        corrected_data = self._validate_answer_response(data)
        corrected_answer = AnswerResponse(**corrected_data)

        return VerifyResponse(
            verdict=None,
            corrected_answer=corrected_answer,
            corrections_made=data.get("corrections_made", []),
            raw_response=raw_output,
        )

    def _try_direct_parse(self, text: str) -> dict[str, Any] | None:
        """Try direct JSON parsing.

        Args:
            text: Text to parse.

        Returns:
            Parsed dict or None if failed.
        """
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            return None

    def _try_extract_code_block(self, text: str) -> dict[str, Any] | None:
        """Extract JSON from markdown code blocks.

        Args:
            text: Text containing code blocks.

        Returns:
            Parsed dict or None if not found.
        """
        patterns = [
            r"```json\s*([\s\S]*?)\s*```",
            r"```\s*([\s\S]*?)\s*```",
        ]

        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                try:
                    return json.loads(match.group(1).strip())
                except json.JSONDecodeError:
                    continue

        return None

    def _try_regex_extract(self, text: str) -> dict[str, Any] | None:
        """Find JSON object boundaries and extract.

        Args:
            text: Text containing JSON somewhere.

        Returns:
            Parsed dict or None if not found.
        """
        # Find first { and matching }
        start = text.find("{")
        if start == -1:
            return None

        # Find matching closing brace
        depth = 0
        end = -1
        in_string = False
        escape_next = False

        for i, char in enumerate(text[start:], start):
            if escape_next:
                escape_next = False
                continue

            if char == "\\":
                escape_next = True
                continue

            if char == '"' and not escape_next:
                in_string = not in_string
                continue

            if in_string:
                continue

            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break

        if end == -1:
            # Fallback to simple rfind
            end = text.rfind("}")

        if end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass

        return None

    def _try_repair(self, text: str) -> dict[str, Any] | None:
        """Attempt to repair common JSON issues.

        Args:
            text: Text with potentially malformed JSON.

        Returns:
            Parsed dict or None if repair failed.
        """
        # Extract potential JSON region
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None

        json_str = text[start : end + 1]

        # Apply repairs in order
        repairs = [
            # Fix trailing commas before } or ]
            (r",\s*}", "}"),
            (r",\s*]", "]"),
            # Fix missing quotes around keys (simple cases)
            (r'(?<=\{|,)\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*:', r'"\1":'),
            # Fix single quotes to double quotes (careful with apostrophes)
            (r"(?<=[:\[,{])\s*'([^']*)'(?=\s*[,}\]])", r'"\1"'),
        ]

        repaired = json_str
        for pattern, replacement in repairs:
            repaired = re.sub(pattern, replacement, repaired)

        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            pass

        # Try more aggressive repairs
        # Replace single quotes with double quotes
        aggressive = json_str.replace("'", '"')
        try:
            return json.loads(aggressive)
        except json.JSONDecodeError:
            pass

        return None

    def _validate_answer_response(self, data: dict[str, Any]) -> dict[str, Any]:
        """Validate and normalize answer response data.

        Args:
            data: Parsed JSON data.

        Returns:
            Validated dictionary with all required fields.

        Raises:
            JSONParseError: If required fields missing and cannot be recovered.
        """
        result = {}

        # Answer is required
        if "answer" not in data:
            raise JSONParseError(
                str(data),
                ["validation"],
            )
        result["answer"] = str(data["answer"])

        # Citations - ensure it's a list
        citations = data.get("citations", [])
        if isinstance(citations, str):
            citations = [citations]
        elif not isinstance(citations, list):
            citations = []
        result["citations"] = [str(c) for c in citations]

        # Missing info - ensure it's a list
        missing = data.get("missing_info", [])
        if isinstance(missing, str):
            missing = [missing] if missing else []
        elif not isinstance(missing, list):
            missing = []
        result["missing_info"] = [str(m) for m in missing]

        # Confidence - validate or default
        confidence = data.get("confidence", "low")
        valid_confidence = ["low", "medium", "high"]
        if confidence not in valid_confidence:
            confidence = "low"
        result["confidence"] = confidence

        return result


# Module-level convenience function
_parser = JSONParser()


def parse_json(raw_output: str) -> dict[str, Any]:
    """Parse JSON from LLM output.

    Args:
        raw_output: Raw text output from LLM.

    Returns:
        Parsed dictionary.

    Raises:
        JSONParseError: If parsing fails.
    """
    return _parser.parse(raw_output)


def parse_answer(raw_output: str) -> AnswerResponse:
    """Parse answer response from LLM.

    Args:
        raw_output: Raw text output from LLM.

    Returns:
        AnswerResponse object.

    Raises:
        JSONParseError: If parsing fails.
    """
    return _parser.parse_answer_response(raw_output)


def parse_verify(raw_output: str) -> VerifyResponse:
    """Parse verification response from LLM.

    Args:
        raw_output: Raw text output from LLM.

    Returns:
        VerifyResponse object.

    Raises:
        JSONParseError: If parsing fails.
    """
    return _parser.parse_verify_response(raw_output)
