"""Memory models for generation feedback tracking."""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing import Annotated

from src.models.domain import DifficultyLevel, SubjectType

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class GenerationFeedback(BaseModel):
    """Structured feedback entry produced after question validation.

    Attributes:
        user_id: Owner identifier for this feedback record.
        subject: Subject domain of the generated question.
        topic: Primary question topic.
        difficulty_level: Difficulty level of the question.
        is_valid: Whether the generated question passed validation.
        was_fixed: Whether the question came from the fix loop.
        validation_score: Numeric validation quality score.
        confidence_score: Confidence score assigned to validation quality.
        reward: Policy learning reward score derived from quality signals.
        timestamp: UTC timestamp when feedback was recorded.
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    user_id: NonEmptyStr = Field(..., description="User identifier for feedback ownership.")
    subject: SubjectType = Field(..., description="Subject domain for the question.")
    topic: NonEmptyStr = Field(..., description="Primary topic of the question.")
    difficulty_level: DifficultyLevel = Field(..., description="Question difficulty level.")
    is_valid: bool = Field(..., description="Validation result status.")
    was_fixed: bool = Field(..., description="Whether question was produced by fix flow.")
    validation_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Normalized validation quality score in [0, 1].",
    )
    confidence_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score for generated question quality in [0, 1].",
    )
    reward: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Reward score computed from validation, confidence, and mastery delta.",
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp of feedback record creation.",
    )


class UserLearningState(BaseModel):
    """In-memory learning state snapshot for one user.

    Attributes:
        user_id: Owner identifier for this state.
        topic_mastery: Topic-level mastery map in [0, 1].
        difficulty_mastery: Difficulty-level mastery map in [0, 1].
        learning_velocity: Recent learning velocity in [-1, 1].
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    user_id: NonEmptyStr = Field(..., description="User identifier for state ownership.")
    topic_mastery: dict[str, float] = Field(
        default_factory=dict,
        description="Per-topic mastery values in [0, 1]. Topic keys are normalized lowercase.",
    )
    difficulty_mastery: dict[int, float] = Field(
        default_factory=dict,
        description="Per-difficulty mastery values in [0, 1].",
    )
    learning_velocity: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        description="Recent learning velocity in range [-1, 1].",
    )
