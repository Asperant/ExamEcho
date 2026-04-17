"""SQLite repository for persistent generation feedback records."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from src.memory import GenerationFeedback
from src.models.domain import SubjectType
from src.repositories.feedback_repository_interface import FeedbackRepositoryInterface


class FeedbackRepository(FeedbackRepositoryInterface):
    """SQLite implementation of `FeedbackRepositoryInterface`."""

    def __init__(self, db_path: str) -> None:
        """Initialize repository and ensure schema exists.

        Args:
            db_path: SQLite database file path.
        """

        self._db_path = db_path
        self._ensure_database_directory()
        self._initialize_schema()

    def insert_feedback(self, feedback: GenerationFeedback) -> None:
        """Persist a single feedback record.

        Args:
            feedback: Feedback domain model to store.
        """

        query = """
            INSERT INTO generation_feedback (
                user_id,
                subject,
                topic,
                difficulty_level,
                is_valid,
                was_fixed,
                validation_score,
                confidence_score,
                reward,
                timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        parameters = (
            feedback.user_id,
            feedback.subject.value,
            feedback.topic,
            int(feedback.difficulty_level),
            int(feedback.is_valid),
            int(feedback.was_fixed),
            float(feedback.validation_score),
            float(feedback.confidence_score),
            float(feedback.reward) if feedback.reward is not None else None,
            feedback.timestamp.isoformat(),
        )

        with self._get_connection() as connection:
            connection.execute(query, parameters)
            connection.commit()

    def get_all_feedback(self) -> list[GenerationFeedback]:
        """Return all feedback records from persistence.

        Returns:
            Feedback records ordered by insertion id.
        """

        query = """
            SELECT
                user_id,
                subject,
                topic,
                difficulty_level,
                is_valid,
                was_fixed,
                validation_score,
                confidence_score,
                reward,
                timestamp
            FROM generation_feedback
            ORDER BY id ASC
        """

        with self._get_connection() as connection:
            rows = connection.execute(query).fetchall()
        return [self._row_to_feedback(row) for row in rows]

    def get_feedback_by_user(self, user_id: str) -> list[GenerationFeedback]:
        """Return feedback records for a specific user.

        Args:
            user_id: User identifier.

        Returns:
            User-scoped feedback records ordered by insertion id.
        """

        query = """
            SELECT
                user_id,
                subject,
                topic,
                difficulty_level,
                is_valid,
                was_fixed,
                validation_score,
                confidence_score,
                reward,
                timestamp
            FROM generation_feedback
            WHERE user_id = ?
            ORDER BY id ASC
        """

        with self._get_connection() as connection:
            rows = connection.execute(query, (user_id,)).fetchall()
        return [self._row_to_feedback(row) for row in rows]

    def _initialize_schema(self) -> None:
        """Create required SQLite table if it does not exist."""

        schema_query = """
            CREATE TABLE IF NOT EXISTS generation_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                subject TEXT NOT NULL,
                topic TEXT NOT NULL,
                difficulty_level INTEGER NOT NULL,
                is_valid INTEGER NOT NULL,
                was_fixed INTEGER NOT NULL,
                validation_score REAL NOT NULL,
                confidence_score REAL NOT NULL,
                reward REAL NULL,
                timestamp TEXT NOT NULL
            )
        """
        with self._get_connection() as connection:
            connection.execute(schema_query)
            self._ensure_reward_column(connection)
            connection.commit()

    def _get_connection(self) -> sqlite3.Connection:
        """Create SQLite connection configured for concurrent access safety."""
        connection = sqlite3.connect(
            self._db_path,
            timeout=30,
            check_same_thread=False,
        )
        connection.execute("PRAGMA journal_mode=WAL;")
        connection.execute("PRAGMA busy_timeout=30000;")
        connection.execute("PRAGMA synchronous=NORMAL;")
        return connection

    @staticmethod
    def _ensure_reward_column(connection: sqlite3.Connection) -> None:
        """Ensure backward-compatible reward column exists in table schema.

        Args:
            connection: Open SQLite connection.
        """

        table_info_rows = connection.execute(
            "PRAGMA table_info(generation_feedback)"
        ).fetchall()
        column_names = {
            str(row[1]).strip().lower()
            for row in table_info_rows
            if len(row) > 1 and row[1] is not None
        }
        if "reward" in column_names:
            return

        connection.execute("ALTER TABLE generation_feedback ADD COLUMN reward REAL NULL")

    def _ensure_database_directory(self) -> None:
        """Ensure parent directory for SQLite database exists."""

        database_path = Path(self._db_path)
        if database_path.parent != Path("."):
            database_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _row_to_feedback(row: tuple[object, ...]) -> GenerationFeedback:
        """Convert a SQLite row into `GenerationFeedback`.

        Args:
            row: SQLite row tuple.

        Returns:
            Parsed and validated feedback model.
        """

        (
            user_id,
            subject,
            topic,
            difficulty_level,
            is_valid,
            was_fixed,
            validation_score,
            confidence_score,
            reward,
            timestamp,
        ) = row

        if not isinstance(user_id, str):
            raise ValueError("Invalid user_id value in feedback row.")
        if not isinstance(subject, str):
            raise ValueError("Invalid subject value in feedback row.")
        if not isinstance(topic, str):
            raise ValueError("Invalid topic value in feedback row.")
        if not isinstance(difficulty_level, int):
            raise ValueError("Invalid difficulty_level value in feedback row.")
        if not isinstance(is_valid, int):
            raise ValueError("Invalid is_valid value in feedback row.")
        if not isinstance(was_fixed, int):
            raise ValueError("Invalid was_fixed value in feedback row.")
        if not isinstance(validation_score, (float, int)):
            raise ValueError("Invalid validation_score value in feedback row.")
        if not isinstance(confidence_score, (float, int)):
            raise ValueError("Invalid confidence_score value in feedback row.")
        if reward is not None and not isinstance(reward, (float, int)):
            raise ValueError("Invalid reward value in feedback row.")
        if not isinstance(timestamp, str):
            raise ValueError("Invalid timestamp value in feedback row.")
        parsed_timestamp = datetime.fromisoformat(timestamp)

        return GenerationFeedback(
            user_id=user_id,
            subject=SubjectType(subject),
            topic=topic,
            difficulty_level=difficulty_level,
            is_valid=bool(is_valid),
            was_fixed=bool(was_fixed),
            validation_score=float(validation_score),
            confidence_score=float(confidence_score),
            reward=float(reward) if reward is not None else None,
            timestamp=parsed_timestamp,
        )
