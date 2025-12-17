"""Document ingestion for Evidence Pack Q&A Assistant."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from evidenceqa.errors import ErrorCode, EvidenceQAError

if TYPE_CHECKING:
    from collections.abc import Iterator

logger = logging.getLogger(__name__)

# Supported file extensions
SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}


def get_file_type(path: Path) -> str | None:
    """Get the file type from extension.

    Args:
        path: Path to file.

    Returns:
        File type string ('markdown', 'text', 'pdf') or None if unsupported.
    """
    ext = path.suffix.lower()
    if ext == ".md":
        return "markdown"
    elif ext == ".txt":
        return "text"
    elif ext == ".pdf":
        return "pdf"
    return None


def ingest_text_file(path: Path) -> str:
    """Read a text or markdown file.

    Args:
        path: Path to text/markdown file.

    Returns:
        File contents as string.

    Raises:
        EvidenceQAError: If file cannot be read.
    """
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        # Try with latin-1 as fallback
        try:
            return path.read_text(encoding="latin-1")
        except Exception as e:
            raise EvidenceQAError(
                ErrorCode.FILE_READ_ERROR,
                filename=str(path),
                error=str(e),
            ) from e
    except FileNotFoundError as e:
        raise EvidenceQAError(
            ErrorCode.FILE_NOT_FOUND,
            path=str(path),
        ) from e
    except Exception as e:
        raise EvidenceQAError(
            ErrorCode.FILE_READ_ERROR,
            filename=str(path),
            error=str(e),
        ) from e


def ingest_pdf_file(path: Path) -> str:
    """Read a PDF file and extract text.

    Uses pypdf for extraction. Each page is separated by double newlines.

    Args:
        path: Path to PDF file.

    Returns:
        Extracted text from all pages.

    Raises:
        EvidenceQAError: If file cannot be read or parsed.
    """
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise EvidenceQAError(
            ErrorCode.FILE_READ_ERROR,
            filename=str(path),
            error="pypdf is not installed. Install with: pip install pypdf",
        ) from e

    try:
        reader = PdfReader(path)
        pages = []
        for i, page in enumerate(reader.pages):
            try:
                text = page.extract_text()
                if text:
                    pages.append(text.strip())
            except Exception as e:
                logger.warning(f"Failed to extract text from page {i + 1} of {path}: {e}")
                continue

        if not pages:
            raise EvidenceQAError(
                ErrorCode.EMPTY_DOCUMENT,
                filename=str(path),
            )

        return "\n\n".join(pages)

    except EvidenceQAError:
        raise
    except FileNotFoundError as e:
        raise EvidenceQAError(
            ErrorCode.FILE_NOT_FOUND,
            path=str(path),
        ) from e
    except Exception as e:
        raise EvidenceQAError(
            ErrorCode.FILE_READ_ERROR,
            filename=str(path),
            error=str(e),
        ) from e


def ingest_file(path: Path) -> tuple[str, str]:
    """Read a file and return its contents with file type.

    Args:
        path: Path to file.

    Returns:
        Tuple of (content, file_type).

    Raises:
        EvidenceQAError: If file type unsupported or cannot be read.
    """
    file_type = get_file_type(path)

    if file_type is None:
        raise EvidenceQAError(
            ErrorCode.UNSUPPORTED_FILE_TYPE,
            filename=str(path),
            extension=path.suffix,
        )

    if file_type in ("markdown", "text"):
        content = ingest_text_file(path)
    elif file_type == "pdf":
        content = ingest_pdf_file(path)
    else:
        raise EvidenceQAError(
            ErrorCode.UNSUPPORTED_FILE_TYPE,
            filename=str(path),
            extension=path.suffix,
        )

    # Check for empty content
    if not content or not content.strip():
        raise EvidenceQAError(
            ErrorCode.EMPTY_DOCUMENT,
            filename=str(path),
        )

    return content, file_type


def walk_directory(
    directory: Path,
    recursive: bool = True,
) -> Iterator[tuple[Path, str, str]]:
    """Walk directory and yield supported files with contents.

    Args:
        directory: Directory to walk.
        recursive: Whether to recurse into subdirectories.

    Yields:
        Tuples of (path, content, file_type) for each supported file.

    Raises:
        EvidenceQAError: If directory does not exist.
    """
    if not directory.exists():
        raise EvidenceQAError(
            ErrorCode.DIRECTORY_NOT_FOUND,
            path=str(directory),
        )

    if not directory.is_dir():
        raise EvidenceQAError(
            ErrorCode.DIRECTORY_NOT_FOUND,
            path=str(directory),
        )

    pattern = "**/*" if recursive else "*"

    for path in sorted(directory.glob(pattern)):
        if not path.is_file():
            continue

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            logger.debug(f"Skipping unsupported file: {path}")
            continue

        try:
            content, file_type = ingest_file(path)
            yield path, content, file_type
        except EvidenceQAError as e:
            logger.warning(f"Skipping file {path}: {e}")
            continue


def count_supported_files(directory: Path, recursive: bool = True) -> int:
    """Count supported files in directory.

    Args:
        directory: Directory to count files in.
        recursive: Whether to count recursively.

    Returns:
        Number of supported files.
    """
    if not directory.exists() or not directory.is_dir():
        return 0

    pattern = "**/*" if recursive else "*"
    count = 0
    for path in directory.glob(pattern):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            count += 1
    return count
