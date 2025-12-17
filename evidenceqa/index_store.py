"""SQLite index storage for Evidence Pack Q&A Assistant."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from evidenceqa.chunking import Passage
from evidenceqa.errors import ErrorCode, EvidenceQAError

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

# Current index schema version
INDEX_VERSION = "1.0"


class IndexStore:
    """SQLite-based storage for passage index.

    Provides persistent storage for passages with metadata.
    """

    def __init__(self, path: Path | str) -> None:
        """Initialize index store.

        Args:
            path: Path to SQLite database file.
        """
        self.path = Path(path)
        self._connection: sqlite3.Connection | None = None

    @contextmanager
    def _get_connection(self) -> Iterator[sqlite3.Connection]:
        """Get database connection with proper cleanup.

        Yields:
            SQLite connection.
        """
        if self._connection is None:
            self._connection = sqlite3.connect(str(self.path))
            self._connection.row_factory = sqlite3.Row
        yield self._connection

    def close(self) -> None:
        """Close database connection."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    @classmethod
    def create(cls, path: Path | str) -> IndexStore:
        """Create a new index database.

        Args:
            path: Path for new database file.

        Returns:
            IndexStore instance.

        Raises:
            EvidenceQAError: If database creation fails.
        """
        store = cls(path)
        store._initialize_schema()
        return store

    @classmethod
    def load(cls, path: Path | str) -> IndexStore:
        """Load an existing index database.

        Args:
            path: Path to existing database file.

        Returns:
            IndexStore instance.

        Raises:
            EvidenceQAError: If database doesn't exist or is invalid.
        """
        path = Path(path)
        if not path.exists():
            raise EvidenceQAError(
                ErrorCode.INDEX_NOT_FOUND,
                index_path=str(path),
            )

        store = cls(path)

        # Verify it's a valid index
        try:
            version = store.get_metadata("version")
            if version is None:
                raise EvidenceQAError(
                    ErrorCode.INDEX_CORRUPTED,
                    index_path=str(path),
                )
        except sqlite3.Error as e:
            raise EvidenceQAError(
                ErrorCode.INDEX_CORRUPTED,
                index_path=str(path),
            ) from e

        return store

    @classmethod
    def load_or_create(cls, path: Path | str) -> IndexStore:
        """Load existing index or create new one.

        Args:
            path: Path to database file.

        Returns:
            IndexStore instance.
        """
        path = Path(path)
        if path.exists():
            return cls.load(path)
        return cls.create(path)

    def _initialize_schema(self) -> None:
        """Initialize database schema."""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Create passages table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS passages (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    title TEXT,
                    text TEXT NOT NULL,
                    token_count INTEGER DEFAULT 0
                )
            """)

            # Create metadata table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT
                )
            """)

            # Create index on source for filtering
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_passages_source
                ON passages(source)
            """)

            # Set version
            cursor.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                ("version", INDEX_VERSION),
            )

            conn.commit()

    def add_passages(self, passages: Sequence[Passage]) -> int:
        """Add passages to the index.

        Args:
            passages: Sequence of Passage objects to add.

        Returns:
            Number of passages added.
        """
        if not passages:
            return 0

        with self._get_connection() as conn:
            cursor = conn.cursor()

            data = [
                (p.id, p.source, p.title, p.text, p.token_count)
                for p in passages
            ]

            cursor.executemany(
                """
                INSERT OR REPLACE INTO passages
                (id, source, title, text, token_count)
                VALUES (?, ?, ?, ?, ?)
                """,
                data,
            )

            conn.commit()
            return len(data)

    def get_passage(self, passage_id: str) -> Passage | None:
        """Get a single passage by ID.

        Args:
            passage_id: Passage ID to retrieve.

        Returns:
            Passage object or None if not found.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, source, title, text, token_count FROM passages WHERE id = ?",
                (passage_id,),
            )
            row = cursor.fetchone()

            if row is None:
                return None

            return Passage(
                id=row["id"],
                source=row["source"],
                title=row["title"],
                text=row["text"],
                token_count=row["token_count"],
            )

    def get_passages_by_ids(self, passage_ids: Sequence[str]) -> list[Passage]:
        """Get multiple passages by IDs.

        Args:
            passage_ids: Sequence of passage IDs.

        Returns:
            List of Passage objects (in order of input IDs, missing IDs skipped).
        """
        if not passage_ids:
            return []

        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Use placeholder for each ID
            placeholders = ",".join("?" for _ in passage_ids)
            cursor.execute(
                f"SELECT id, source, title, text, token_count FROM passages WHERE id IN ({placeholders})",
                list(passage_ids),
            )

            # Build lookup dict
            rows_by_id = {}
            for row in cursor.fetchall():
                rows_by_id[row["id"]] = row

            # Return in order of input IDs
            passages = []
            for pid in passage_ids:
                if pid in rows_by_id:
                    row = rows_by_id[pid]
                    passages.append(
                        Passage(
                            id=row["id"],
                            source=row["source"],
                            title=row["title"],
                            text=row["text"],
                            token_count=row["token_count"],
                        )
                    )

            return passages

    def get_all_passages(self) -> list[Passage]:
        """Get all passages in the index.

        Returns:
            List of all Passage objects, ordered by ID.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, source, title, text, token_count FROM passages ORDER BY id"
            )

            return [
                Passage(
                    id=row["id"],
                    source=row["source"],
                    title=row["title"],
                    text=row["text"],
                    token_count=row["token_count"],
                )
                for row in cursor.fetchall()
            ]

    def get_passage_count(self) -> int:
        """Get total number of passages.

        Returns:
            Number of passages in the index.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) as count FROM passages")
            row = cursor.fetchone()
            return row["count"] if row else 0

    def get_total_tokens(self) -> int:
        """Get total token count across all passages.

        Returns:
            Total tokens.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COALESCE(SUM(token_count), 0) as total FROM passages")
            row = cursor.fetchone()
            return row["total"] if row else 0

    def get_sources(self) -> list[str]:
        """Get list of unique source files.

        Returns:
            List of source paths.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT DISTINCT source FROM passages ORDER BY source")
            return [row["source"] for row in cursor.fetchall()]

    def get_passages_by_source(self, source: str) -> list[Passage]:
        """Get all passages from a specific source.

        Args:
            source: Source file path.

        Returns:
            List of Passage objects from that source.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, source, title, text, token_count FROM passages WHERE source = ? ORDER BY id",
                (source,),
            )

            return [
                Passage(
                    id=row["id"],
                    source=row["source"],
                    title=row["title"],
                    text=row["text"],
                    token_count=row["token_count"],
                )
                for row in cursor.fetchall()
            ]

    def clear(self) -> None:
        """Remove all passages from the index."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM passages")
            conn.commit()

    def delete_by_source(self, source: str) -> int:
        """Delete all passages from a source.

        Args:
            source: Source file path.

        Returns:
            Number of passages deleted.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM passages WHERE source = ?", (source,))
            deleted = cursor.rowcount
            conn.commit()
            return deleted

    def get_metadata(self, key: str) -> str | None:
        """Get metadata value.

        Args:
            key: Metadata key.

        Returns:
            Value or None if not set.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT value FROM metadata WHERE key = ?",
                (key,),
            )
            row = cursor.fetchone()
            return row["value"] if row else None

    def set_metadata(self, key: str, value: str) -> None:
        """Set metadata value.

        Args:
            key: Metadata key.
            value: Value to set.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                (key, value),
            )
            conn.commit()

    def get_all_passage_ids(self) -> set[str]:
        """Get set of all passage IDs.

        Returns:
            Set of passage IDs.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id FROM passages")
            return {row["id"] for row in cursor.fetchall()}
