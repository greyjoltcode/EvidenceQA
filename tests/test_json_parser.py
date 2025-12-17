"""Tests for JSON parser module."""

import pytest

from evidenceqa.errors import JSONParseError
from evidenceqa.json_parser import JSONParser, parse_answer, parse_json


class TestJSONParser:
    """Tests for JSONParser class."""

    @pytest.fixture
    def parser(self):
        """Create parser instance."""
        return JSONParser()

    def test_parse_valid_json(self, parser):
        """Parse clean JSON directly."""
        raw = '{"answer": "Test", "citations": ["C000001"], "confidence": "high"}'
        result = parser.parse(raw)

        assert result["answer"] == "Test"
        assert result["citations"] == ["C000001"]

    def test_parse_json_in_markdown_block(self, parser):
        """Extract JSON from markdown code block."""
        raw = '''Here is the answer:
```json
{"answer": "Test", "citations": ["C000001"], "confidence": "high"}
```
'''
        result = parser.parse(raw)
        assert result["answer"] == "Test"

    def test_parse_json_in_plain_code_block(self, parser):
        """Extract JSON from plain code block."""
        raw = '''Here is the answer:
```
{"answer": "Test", "citations": [], "confidence": "low"}
```
'''
        result = parser.parse(raw)
        assert result["answer"] == "Test"

    def test_parse_json_with_preamble(self, parser):
        """Extract JSON with text before it."""
        raw = '''I'll provide the answer:
{"answer": "Test answer [C000001].", "citations": ["C000001"], "confidence": "medium"}'''
        result = parser.parse(raw)
        assert result["answer"] == "Test answer [C000001]."

    def test_parse_json_with_trailing_comma(self, parser):
        """Repair JSON with trailing comma."""
        raw = '{"answer": "Test", "citations": ["C000001",], "confidence": "high"}'
        result = parser.parse(raw)
        assert result["citations"] == ["C000001"]

    def test_parse_verdict_response(self, parser):
        """Parse verification verdict response."""
        raw = '{"verdict": "pass"}'
        result = parser.parse(raw)
        assert result["verdict"] == "pass"

    def test_raises_on_unparseable(self, parser):
        """Raise error on completely unparseable input."""
        raw = "This is not JSON at all, just plain text without any braces."
        with pytest.raises(JSONParseError):
            parser.parse(raw)

    def test_parse_answer_response(self, parser):
        """Parse and validate answer response."""
        raw = '{"answer": "Test [C000001]", "citations": ["C000001"], "confidence": "high"}'
        response = parser.parse_answer_response(raw)

        assert response.answer == "Test [C000001]"
        assert response.citations == ["C000001"]
        assert response.confidence == "high"
        assert response.missing_info == []

    def test_parse_answer_normalizes_confidence(self, parser):
        """Invalid confidence is normalized to low."""
        raw = '{"answer": "Test", "citations": [], "confidence": "maybe"}'
        response = parser.parse_answer_response(raw)
        assert response.confidence == "low"

    def test_parse_answer_adds_missing_info(self, parser):
        """Missing fields are added with defaults."""
        raw = '{"answer": "Test", "citations": [], "confidence": "low"}'
        response = parser.parse_answer_response(raw)
        assert response.missing_info == []

    def test_parse_answer_missing_required_field(self, parser):
        """Raise error when answer field is missing."""
        raw = '{"citations": ["C000001"], "confidence": "high"}'
        with pytest.raises(JSONParseError):
            parser.parse_answer_response(raw)

    def test_parse_verify_pass_response(self, parser):
        """Parse verification pass response."""
        raw = '{"verdict": "pass"}'
        response = parser.parse_verify_response(raw)

        assert response.passed
        assert response.verdict == "pass"
        assert response.corrected_answer is None

    def test_parse_verify_correction_response(self, parser):
        """Parse verification correction response."""
        raw = '''{
            "answer": "Corrected answer [C000001].",
            "citations": ["C000001"],
            "missing_info": [],
            "confidence": "high",
            "corrections_made": ["Fixed citation"]
        }'''
        response = parser.parse_verify_response(raw)

        assert not response.passed
        assert response.corrected_answer is not None
        assert response.corrected_answer.answer == "Corrected answer [C000001]."
        assert "Fixed citation" in response.corrections_made

    def test_parse_nested_json(self, parser):
        """Handle nested JSON structures."""
        raw = '''{"answer": "Test", "citations": ["C000001"], "confidence": "high", "metadata": {"source": "test"}}'''
        result = parser.parse(raw)
        assert result["answer"] == "Test"
        assert result["metadata"]["source"] == "test"


class TestModuleFunctions:
    """Tests for module-level convenience functions."""

    def test_parse_json_function(self):
        """Module function works correctly."""
        result = parse_json('{"key": "value"}')
        assert result["key"] == "value"

    def test_parse_answer_function(self):
        """Module function works correctly."""
        raw = '{"answer": "Test", "citations": [], "confidence": "low"}'
        response = parse_answer(raw)
        assert response.answer == "Test"


class TestJSONRepair:
    """Tests for JSON repair functionality."""

    @pytest.fixture
    def parser(self):
        return JSONParser()

    def test_repair_trailing_comma_in_object(self, parser):
        """Repair trailing comma in object."""
        raw = '{"answer": "Test", "citations": [],}'
        # Should not raise
        result = parser.parse(raw)
        assert "answer" in result

    def test_repair_trailing_comma_in_array(self, parser):
        """Repair trailing comma in array."""
        raw = '{"answer": "Test", "citations": ["C000001", "C000002",], "confidence": "high"}'
        result = parser.parse(raw)
        assert result["citations"] == ["C000001", "C000002"]

    def test_extract_json_from_text(self, parser):
        """Extract JSON object from surrounding text."""
        raw = '''Here's my response:

{"answer": "The answer is here", "citations": [], "confidence": "medium"}

That's the answer.'''
        result = parser.parse(raw)
        assert result["answer"] == "The answer is here"
