"""Unit tests for feedback repository persistence and hydration behavior."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from src.memory import GenerationFeedback
from src.models.domain import SubjectType
from src.repositories import FeedbackRepository, FeedbackRepositoryInterface


def _build_feedback(
    *,
    user_id: str,
    topic: str,
    difficulty_level: int,
    reward: float | None,
    is_valid: bool = True,
) -> GenerationFeedback:
    """Create a valid feedback object for repository tests."""

    return GenerationFeedback(
        user_id=user_id,
        subject=SubjectType.SOFTWARE,
        topic=topic,
        difficulty_level=difficulty_level,
        is_valid=is_valid,
        was_fixed=False,
        validation_score=0.9 if is_valid else 0.1,
        confidence_score=0.8 if is_valid else 0.2,
        reward=reward,
    )


def test_insert_and_read_reward_field(tmp_path: Path) -> None:
    """Repository should persist and hydrate non-null reward values."""

    repository = FeedbackRepository(db_path=str(tmp_path / "feedback.db"))
    assert isinstance(repository, FeedbackRepositoryInterface)
    feedback = _build_feedback(
        user_id="user-a",
        topic="algorithms",
        difficulty_level=5,
        reward=0.66,
    )

    repository.insert_feedback(feedback)
    stored = repository.get_all_feedback()

    assert len(stored) == 1
    assert stored[0].reward == 0.66


def test_null_reward_rows_are_hydrated_as_none(tmp_path: Path) -> None:
    """Legacy rows with NULL reward should map to `reward=None`."""

    db_path = tmp_path / "feedback.db"
    repository = FeedbackRepository(db_path=str(db_path))

    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """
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
            """,
            (
                "legacy-user",
                SubjectType.GENERAL.value,
                "legacy-topic",
                4,
                1,
                0,
                0.9,
                0.8,
                None,
                "2026-01-01T00:00:00+00:00",
            ),
        )
        connection.commit()

    records = repository.get_all_feedback()
    assert len(records) == 1
    assert records[0].reward is None


def test_get_feedback_by_user_filters_correctly(tmp_path: Path) -> None:
    """User-scoped retrieval should return only matching user records."""

    repository = FeedbackRepository(db_path=str(tmp_path / "feedback.db"))
    repository.insert_feedback(
        _build_feedback(
            user_id="user-a",
            topic="graphs",
            difficulty_level=6,
            reward=0.7,
        )
    )
    repository.insert_feedback(
        _build_feedback(
            user_id="user-b",
            topic="databases",
            difficulty_level=4,
            reward=0.4,
        )
    )

    user_a_records = repository.get_feedback_by_user(user_id="user-a")
    user_b_records = repository.get_feedback_by_user(user_id="user-b")

    assert len(user_a_records) == 1
    assert user_a_records[0].user_id == "user-a"
    assert user_a_records[0].topic == "graphs"
    assert len(user_b_records) == 1
    assert user_b_records[0].user_id == "user-b"
    assert user_b_records[0].topic == "databases"
