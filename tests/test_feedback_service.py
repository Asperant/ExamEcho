"""Unit tests for feedback persistence and user-scoped memory behavior."""

from __future__ import annotations

from math import isclose
from pathlib import Path

from src.memory import GenerationFeedback
from src.models.domain import SubjectType
from src.repositories import FeedbackRepository
from src.services.feedback_service import FeedbackService


def _build_feedback(
    *,
    user_id: str,
    topic: str,
    difficulty_level: int,
    is_valid: bool,
    reward: float | None,
) -> GenerationFeedback:
    """Create a minimal valid `GenerationFeedback` test object."""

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


def _build_service(db_path: Path) -> FeedbackService:
    """Create feedback service backed by a temporary SQLite repository."""

    repository = FeedbackRepository(db_path=str(db_path))
    return FeedbackService(repository=repository)


def test_record_feedback_persists_without_mutating_source(tmp_path: Path) -> None:
    """Input feedback should not be mutated and reward should stay unchanged."""

    service = _build_service(tmp_path / "feedback.db")
    source_feedback = _build_feedback(
        user_id="user-a",
        topic="algorithms",
        difficulty_level=5,
        is_valid=True,
        reward=0.77,
    )

    stored_feedback = service.record_feedback(source_feedback)

    assert source_feedback.reward == 0.77
    assert stored_feedback.reward == 0.77
    assert stored_feedback.user_id == "user-a"
    assert stored_feedback is not source_feedback


def test_record_feedback_does_not_override_reward(tmp_path: Path) -> None:
    """Given reward should be persisted exactly as provided."""

    service = _build_service(tmp_path / "feedback.db")
    source_feedback = _build_feedback(
        user_id="user-a",
        topic="databases",
        difficulty_level=4,
        is_valid=False,
        reward=0.05,
    )

    stored_feedback = service.record_feedback(source_feedback)
    persisted = service.list_topics(user_id="user-a")

    assert stored_feedback.reward == 0.05
    assert "databases" in persisted


def test_user_scoped_metrics_are_isolated(tmp_path: Path) -> None:
    """Topic and performance metrics should be isolated per user."""

    service = _build_service(tmp_path / "feedback.db")
    service.record_feedback(
        _build_feedback(
            user_id="user-a",
            topic="graphs",
            difficulty_level=6,
            is_valid=True,
            reward=0.8,
        )
    )
    service.record_feedback(
        _build_feedback(
            user_id="user-b",
            topic="graphs",
            difficulty_level=6,
            is_valid=False,
            reward=0.1,
        )
    )

    assert service.list_topics(user_id="user-a") == ["graphs"]
    assert service.list_topics(user_id="user-b") == ["graphs"]
    assert service.get_topic_performance(topic="graphs", user_id="user-a") == 1.0
    assert service.get_topic_performance(topic="graphs", user_id="user-b") == 0.0


def test_user_learning_state_updates_after_each_feedback(tmp_path: Path) -> None:
    """User learning state should track topic/difficulty mastery and velocity."""

    service = _build_service(tmp_path / "feedback.db")

    service.record_feedback(
        _build_feedback(
            user_id="user-a",
            topic="graphs",
            difficulty_level=5,
            is_valid=True,
            reward=0.8,
        )
    )
    first_state = service.get_user_learning_state(user_id="user-a")
    assert isclose(first_state.topic_mastery["graphs"], 0.85, abs_tol=1e-9)
    assert isclose(first_state.difficulty_mastery[5], 0.85, abs_tol=1e-9)
    assert isclose(first_state.learning_velocity, 0.0, abs_tol=1e-9)

    service.record_feedback(
        _build_feedback(
            user_id="user-a",
            topic="graphs",
            difficulty_level=5,
            is_valid=False,
            reward=0.2,
        )
    )
    second_state = service.get_user_learning_state(user_id="user-a")
    assert isclose(second_state.topic_mastery["graphs"], 0.50, abs_tol=1e-9)
    assert isclose(second_state.difficulty_mastery[5], 0.50, abs_tol=1e-9)
    assert isclose(second_state.learning_velocity, -0.70, abs_tol=1e-9)

    service.record_feedback(
        _build_feedback(
            user_id="user-a",
            topic="dynamic programming",
            difficulty_level=7,
            is_valid=True,
            reward=0.9,
        )
    )
    third_state = service.get_user_learning_state(user_id="user-a")
    assert isclose(third_state.topic_mastery["dynamic programming"], 0.85, abs_tol=1e-9)
    assert isclose(third_state.difficulty_mastery[7], 0.85, abs_tol=1e-9)
    assert isclose(third_state.learning_velocity, 0.0, abs_tol=1e-9)

    service.record_feedback(
        _build_feedback(
            user_id="user-b",
            topic="graphs",
            difficulty_level=5,
            is_valid=False,
            reward=0.1,
        )
    )
    user_b_state = service.get_user_learning_state(user_id="user-b")
    assert isclose(user_b_state.topic_mastery["graphs"], 0.15, abs_tol=1e-9)
    assert isclose(user_b_state.difficulty_mastery[5], 0.15, abs_tol=1e-9)
    assert isclose(user_b_state.learning_velocity, 0.0, abs_tol=1e-9)
