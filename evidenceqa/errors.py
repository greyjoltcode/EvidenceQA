"""Error handling for Evidence Pack Q&A Assistant."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class ErrorCode(Enum):
    """Error codes for Evidence Pack Q&A Assistant."""

    # Connection errors (1xx)
    MODEL_SERVER_UNAVAILABLE = 101
    MODEL_SERVER_TIMEOUT = 102
    MODEL_SERVER_ERROR = 103

    # File/input errors (2xx)
    UNSUPPORTED_FILE_TYPE = 201
    FILE_NOT_FOUND = 202
    FILE_READ_ERROR = 203
    EMPTY_DOCUMENT = 204
    DIRECTORY_NOT_FOUND = 205

    # Index errors (3xx)
    EMPTY_INDEX = 301
    INDEX_NOT_FOUND = 302
    INDEX_CORRUPTED = 303
    INDEX_VERSION_MISMATCH = 304

    # Processing errors (4xx)
    JSON_PARSE_FAILURE = 401
    CITATION_VALIDATION_FAILED = 402
    VERIFICATION_FAILED = 403
    INVALID_RESPONSE = 404

    # Retrieval errors (5xx)
    NO_RELEVANT_PASSAGES = 501
    QUERY_TOO_SHORT = 502


@dataclass
class ErrorInfo:
    """Structured error information."""

    code: ErrorCode
    title: str
    description: str
    suggestion: str


# Error catalog with detailed messages and suggestions
ERROR_CATALOG: dict[ErrorCode, ErrorInfo] = {
    ErrorCode.MODEL_SERVER_UNAVAILABLE: ErrorInfo(
        code=ErrorCode.MODEL_SERVER_UNAVAILABLE,
        title="Model Server Unavailable",
        description="Cannot connect to the vLLM server at {server_url}.",
        suggestion="""Ensure the vLLM server is running:
  1. Check if the server is started: curl {server_url}/health
  2. Start the server with:
     vllm serve nvidia/Nemotron-3-8B-Chat --port 8000
  3. Verify firewall settings allow connections to the port.""",
    ),
    ErrorCode.MODEL_SERVER_TIMEOUT: ErrorInfo(
        code=ErrorCode.MODEL_SERVER_TIMEOUT,
        title="Model Server Timeout",
        description="Request to model server timed out after {timeout_seconds} seconds.",
        suggestion="""The model may be overloaded or processing a complex request.
  1. Try again with a simpler query
  2. Increase timeout: --timeout 120
  3. Check server load and available GPU memory""",
    ),
    ErrorCode.MODEL_SERVER_ERROR: ErrorInfo(
        code=ErrorCode.MODEL_SERVER_ERROR,
        title="Model Server Error",
        description="The model server returned an error: {error_message}",
        suggestion="""Check the vLLM server logs for details:
  1. Review server console output for errors
  2. Ensure model is fully loaded
  3. Check GPU memory availability""",
    ),
    ErrorCode.UNSUPPORTED_FILE_TYPE: ErrorInfo(
        code=ErrorCode.UNSUPPORTED_FILE_TYPE,
        title="Unsupported File Type",
        description="File '{filename}' has unsupported type '{extension}'.",
        suggestion="""Evidence Pack supports these file types:
  - Markdown: .md
  - Text: .txt
  - PDF: .pdf

Convert your document to a supported format.""",
    ),
    ErrorCode.FILE_NOT_FOUND: ErrorInfo(
        code=ErrorCode.FILE_NOT_FOUND,
        title="File Not Found",
        description="Cannot find file: {path}",
        suggestion="""Verify the path exists and is accessible:
  1. Check for typos in the path
  2. Use absolute paths to avoid ambiguity
  3. Ensure read permissions are set""",
    ),
    ErrorCode.DIRECTORY_NOT_FOUND: ErrorInfo(
        code=ErrorCode.DIRECTORY_NOT_FOUND,
        title="Directory Not Found",
        description="Cannot find directory: {path}",
        suggestion="""Verify the directory exists:
  1. Check for typos in the path
  2. Use absolute paths
  3. Ensure the directory contains documents to index""",
    ),
    ErrorCode.FILE_READ_ERROR: ErrorInfo(
        code=ErrorCode.FILE_READ_ERROR,
        title="File Read Error",
        description="Cannot read file '{filename}': {error}",
        suggestion="""Check file permissions and encoding:
  1. Ensure the file is readable
  2. For PDFs, check if text is embedded (not just images)
  3. The file may be corrupted""",
    ),
    ErrorCode.EMPTY_DOCUMENT: ErrorInfo(
        code=ErrorCode.EMPTY_DOCUMENT,
        title="Empty Document",
        description="Document '{filename}' contains no extractable text.",
        suggestion="""The document appears to be empty or contains only whitespace.
  1. Verify the file contains text content
  2. For PDFs, check if text is embedded (not scanned images)""",
    ),
    ErrorCode.EMPTY_INDEX: ErrorInfo(
        code=ErrorCode.EMPTY_INDEX,
        title="Empty Index",
        description="The evidence index contains no passages.",
        suggestion="""Index documents before asking questions:
  1. Run: evidenceqa index /path/to/documents --out index.db
  2. Verify documents exist in the source directory
  3. Check that documents are not empty""",
    ),
    ErrorCode.INDEX_NOT_FOUND: ErrorInfo(
        code=ErrorCode.INDEX_NOT_FOUND,
        title="Index Not Found",
        description="No evidence index found at '{index_path}'.",
        suggestion="""Create an index before asking questions:
  1. Run: evidenceqa index /path/to/documents --out index.db
  2. Or specify index location: --index /path/to/index.db""",
    ),
    ErrorCode.INDEX_CORRUPTED: ErrorInfo(
        code=ErrorCode.INDEX_CORRUPTED,
        title="Index Corrupted",
        description="The evidence index at '{index_path}' is corrupted or invalid.",
        suggestion="""Rebuild the index:
  1. Delete the corrupted index
  2. Re-index documents: evidenceqa index /path/to/documents --out index.db""",
    ),
    ErrorCode.INDEX_VERSION_MISMATCH: ErrorInfo(
        code=ErrorCode.INDEX_VERSION_MISMATCH,
        title="Index Version Mismatch",
        description="Index version {index_version} is incompatible with current version {current_version}.",
        suggestion="""Rebuild the index with the current version:
  1. Delete old index
  2. Re-index documents: evidenceqa index /path/to/documents --out index.db""",
    ),
    ErrorCode.JSON_PARSE_FAILURE: ErrorInfo(
        code=ErrorCode.JSON_PARSE_FAILURE,
        title="JSON Parse Failure",
        description="Failed to parse model output as JSON.",
        suggestion="""The model did not return valid JSON. This may indicate:
  1. Model output was truncated (try increasing --max-tokens)
  2. Model generated non-JSON text
  3. Prompt template issue

Raw output preview:
{output_preview}""",
    ),
    ErrorCode.CITATION_VALIDATION_FAILED: ErrorInfo(
        code=ErrorCode.CITATION_VALIDATION_FAILED,
        title="Citation Validation Failed",
        description="Answer contains invalid citations: {invalid_citations}",
        suggestion="""The model cited passage IDs that do not exist in the evidence pack.
  1. This may indicate model hallucination
  2. Re-run with --verify to enable automatic verification
  3. Check if the evidence pack was modified after indexing""",
    ),
    ErrorCode.VERIFICATION_FAILED: ErrorInfo(
        code=ErrorCode.VERIFICATION_FAILED,
        title="Verification Failed",
        description="Citation verification failed after {attempts} attempts.",
        suggestion="""The verifier could not confirm citation accuracy.
  1. Review the answer manually for accuracy
  2. Try a simpler question
  3. Check if relevant passages exist in the evidence pack""",
    ),
    ErrorCode.INVALID_RESPONSE: ErrorInfo(
        code=ErrorCode.INVALID_RESPONSE,
        title="Invalid Response",
        description="Model response is missing required fields: {missing_fields}",
        suggestion="""The model response was incomplete.
  1. Try again - this may be a transient issue
  2. Check if the model supports the required output format""",
    ),
    ErrorCode.NO_RELEVANT_PASSAGES: ErrorInfo(
        code=ErrorCode.NO_RELEVANT_PASSAGES,
        title="No Relevant Passages Found",
        description="No passages in the evidence pack match query: '{query}'",
        suggestion="""The evidence pack may not contain relevant information.
  1. Try rephrasing your question
  2. Use different keywords
  3. Check what documents are indexed
  4. Lower relevance threshold with --min-score""",
    ),
    ErrorCode.QUERY_TOO_SHORT: ErrorInfo(
        code=ErrorCode.QUERY_TOO_SHORT,
        title="Query Too Short",
        description="Query must be at least {min_length} characters.",
        suggestion="""Provide a more detailed question for better results.""",
    ),
}


class EvidenceQAError(Exception):
    """Base exception for Evidence Pack Q&A errors."""

    def __init__(
        self,
        code: ErrorCode,
        **kwargs: Any,
    ) -> None:
        """Initialize error with code and context.

        Args:
            code: Error code from ErrorCode enum.
            **kwargs: Context variables for message formatting.
        """
        self.code = code
        self.context = kwargs
        self.info = ERROR_CATALOG.get(code)

        if self.info:
            try:
                self.description = self.info.description.format(**kwargs)
                self.suggestion = self.info.suggestion.format(**kwargs)
            except KeyError:
                # If formatting fails, use raw templates
                self.description = self.info.description
                self.suggestion = self.info.suggestion
            message = f"{self.info.title}: {self.description}"
        else:
            message = f"Error {code.value}: Unknown error"
            self.description = message
            self.suggestion = ""

        super().__init__(message)

    def format_full(self) -> str:
        """Format full error message with suggestions.

        Returns:
            Formatted error string.
        """
        lines = [
            "=" * 60,
            f"ERROR [{self.code.value}]: {self.info.title if self.info else 'Unknown'}",
            "=" * 60,
            "",
            self.description,
            "",
            "SUGGESTION:",
            self.suggestion,
        ]
        return "\n".join(lines)


class JSONParseError(EvidenceQAError):
    """Error parsing JSON from model output."""

    def __init__(self, raw_output: str, attempted_strategies: list[str] | None = None) -> None:
        """Initialize JSON parse error.

        Args:
            raw_output: The raw output that failed to parse.
            attempted_strategies: List of parsing strategies attempted.
        """
        self.raw_output = raw_output
        self.attempted_strategies = attempted_strategies or []

        # Create preview of raw output
        preview = raw_output[:200] + "..." if len(raw_output) > 200 else raw_output

        super().__init__(
            ErrorCode.JSON_PARSE_FAILURE,
            output_preview=preview,
        )


class IndexError(EvidenceQAError):
    """Error related to the evidence index."""

    pass


class FileError(EvidenceQAError):
    """Error related to file operations."""

    pass


class ModelError(EvidenceQAError):
    """Error related to model/LLM operations."""

    pass
