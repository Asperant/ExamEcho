"""Repository interface for feedback persistence backends."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.memory import GenerationFeedback


class FeedbackRepositoryInterface(ABC):
    """Abstract contract for feedback persistence implementations.

    Concrete implementations may use SQLite, PostgreSQL, or other storage
    engines, while exposing a stable API to service layers.
    """

    @abstractmethod
    def insert_feedback(self, feedback: GenerationFeedback) -> None:
        """Persist a single feedback record."""

    @abstractmethod
    def get_all_feedback(self) -> list[GenerationFeedback]:
        """Return all persisted feedback records."""

    @abstractmethod
    def get_feedback_by_user(self, user_id: str) -> list[GenerationFeedback]:
        """Return feedback records scoped to one user."""
