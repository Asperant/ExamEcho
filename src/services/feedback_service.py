"""Feedback memory service for generation quality tracking."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from math import fsum
from threading import Lock

from src.memory import GenerationFeedback, UserLearningState
from src.repositories import FeedbackRepositoryInterface

LOGGER = logging.getLogger(__name__)
_LEARNING_VELOCITY_WINDOW = 5


class FeedbackService:
    """In-memory + persistent feedback service for adaptive strategy decisions."""

    def __init__(self, repository: FeedbackRepositoryInterface) -> None:
        """Initialize feedback service and hydrate memory from persistence.

        Args:
            repository: Feedback repository implementation.
        """

        self._repository = repository
        self._records: list[GenerationFeedback] = []
        self._topic_last_seen_timestamp: dict[tuple[str, str], datetime] = {}
        self._topic_attempt_count: dict[tuple[str, str], int] = {}
        self._topic_mastery_history: dict[tuple[str, str], list[float]] = {}
        self._difficulty_mastery_history: dict[tuple[str, int], list[float]] = {}
        self._user_mastery_timeline: dict[str, list[float]] = {}
        self._user_learning_states: dict[str, UserLearningState] = {}
        self._lock = Lock()
        self._load_records_from_repository()

    def record_feedback(self, feedback: GenerationFeedback) -> GenerationFeedback:
        """Persist a precomputed feedback record without mutating reward fields.

        Args:
            feedback: Fully constructed feedback entry. Reward must be computed
                by `RewardService` before calling this method.

        Returns:
            Stored `GenerationFeedback` record with normalized user id.

        Raises:
            RuntimeError: If persistence fails.
        """

        normalized_user_id = self._normalize_user_id(feedback.user_id)
        normalized_feedback = feedback.model_copy(update={"user_id": normalized_user_id})

        with self._lock:
            self._append_record(normalized_feedback)

        try:
            self._repository.insert_feedback(normalized_feedback)
            LOGGER.info(
                (
                    "Feedback persisted successfully for user '%s' with reward=%s "
                    "(reward source=RewardService)."
                ),
                normalized_user_id,
                normalized_feedback.reward,
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("Feedback persistence failed for user '%s'.", normalized_user_id)
            raise RuntimeError("Failed to persist feedback record.") from exc

        return normalized_feedback

    def get_topic_performance(self, topic: str, user_id: str) -> float:
        """Return validation success rate for a topic and user.

        Args:
            topic: Topic name to evaluate.
            user_id: User identifier.

        Returns:
            Success rate in range [0, 1]. Returns 0.0 if no records exist.
        """

        records = self._topic_records(topic=topic, user_id=user_id)
        return self._success_rate(records)

    def get_difficulty_performance(self, level: int, user_id: str) -> float:
        """Return validation success rate for a difficulty level and user.

        Args:
            level: Difficulty level in range [1, 10].
            user_id: User identifier.

        Returns:
            Success rate in range [0, 1]. Returns 0.0 if no records exist.
        """

        normalized_user_id = self._normalize_user_id(user_id)
        with self._lock:
            level_records = [
                record
                for record in self._records
                if record.user_id == normalized_user_id and int(record.difficulty_level) == level
            ]
        return self._success_rate(level_records)

    def get_average_confidence(self, user_id: str) -> float:
        """Return average confidence score across all records of one user.

        Args:
            user_id: User identifier.

        Returns:
            Average confidence in [0, 1]. Returns 0.0 if no records exist.
        """

        normalized_user_id = self._normalize_user_id(user_id)
        with self._lock:
            user_records = [record for record in self._records if record.user_id == normalized_user_id]
            if not user_records:
                return 0.0
            return fsum(record.confidence_score for record in user_records) / len(user_records)

    def get_topic_confidence(self, topic: str, user_id: str) -> float:
        """Return average confidence score for a topic and user.

        Args:
            topic: Topic name to evaluate.
            user_id: User identifier.

        Returns:
            Average confidence in [0, 1]. Returns 0.0 if no records exist.
        """

        records = self._topic_records(topic=topic, user_id=user_id)
        return self._average_confidence(records)

    def get_difficulty_confidence(self, level: int, user_id: str) -> float:
        """Return average confidence score for a difficulty level and user.

        Args:
            level: Difficulty level in range [1, 10].
            user_id: User identifier.

        Returns:
            Average confidence in [0, 1]. Returns 0.0 if no records exist.
        """

        normalized_user_id = self._normalize_user_id(user_id)
        with self._lock:
            level_records = [
                record
                for record in self._records
                if record.user_id == normalized_user_id and int(record.difficulty_level) == level
            ]
        return self._average_confidence(level_records)

    def list_topics(self, user_id: str) -> list[str]:
        """Return sorted list of unique topics observed in one user's history.

        Args:
            user_id: User identifier.

        Returns:
            Alphabetically sorted unique topic list.
        """

        normalized_user_id = self._normalize_user_id(user_id)
        with self._lock:
            topics = {
                record.topic.strip()
                for record in self._records
                if record.user_id == normalized_user_id and record.topic.strip()
            }
        return sorted(topics)

    def list_difficulty_levels(self, user_id: str) -> list[int]:
        """Return sorted unique difficulty levels for one user.

        Args:
            user_id: User identifier.

        Returns:
            Ascending unique difficulty levels.
        """

        normalized_user_id = self._normalize_user_id(user_id)
        with self._lock:
            levels = {
                int(record.difficulty_level)
                for record in self._records
                if record.user_id == normalized_user_id
            }
        return sorted(levels)

    def get_topic_last_seen_timestamp(self, topic: str, user_id: str) -> datetime | None:
        """Return last seen UTC timestamp for a topic and user.

        Args:
            topic: Topic name.
            user_id: User identifier.

        Returns:
            Last seen UTC timestamp, or `None` if topic has no history.
        """

        normalized_topic = self._normalize_topic_key(topic)
        if not normalized_topic:
            return None
        normalized_user_id = self._normalize_user_id(user_id)
        with self._lock:
            return self._topic_last_seen_timestamp.get((normalized_user_id, normalized_topic))

    def get_topic_days_since_last_seen(self, topic: str, user_id: str) -> int | None:
        """Return number of days since a topic was last seen for one user.

        Args:
            topic: Topic name.
            user_id: User identifier.

        Returns:
            Non-negative number of days, or `None` if topic has no history.
        """

        last_seen = self.get_topic_last_seen_timestamp(topic=topic, user_id=user_id)
        if last_seen is None:
            return None
        now = datetime.now(timezone.utc)
        seconds = (now - last_seen).total_seconds()
        return max(int(seconds // 86_400), 0)

    def get_topic_attempt_count(self, topic: str, user_id: str) -> int:
        """Return how many times a topic has been attempted by one user.

        Args:
            topic: Topic name.
            user_id: User identifier.

        Returns:
            Attempt count for the topic. Returns `0` if unseen.
        """

        normalized_topic = self._normalize_topic_key(topic)
        if not normalized_topic:
            return 0
        normalized_user_id = self._normalize_user_id(user_id)
        with self._lock:
            return self._topic_attempt_count.get((normalized_user_id, normalized_topic), 0)

    def get_topic_mastery_history(self, topic: str, user_id: str) -> list[float]:
        """Return historical mastery points for a topic and user.

        Args:
            topic: Topic name.
            user_id: User identifier.

        Returns:
            Ordered mastery history list in [0, 1]. Returns empty list if unseen.
        """

        normalized_topic = self._normalize_topic_key(topic)
        if not normalized_topic:
            return []
        normalized_user_id = self._normalize_user_id(user_id)
        with self._lock:
            history = self._topic_mastery_history.get((normalized_user_id, normalized_topic), [])
            return list(history)

    def get_user_learning_state(self, user_id: str) -> UserLearningState:
        """Return in-memory learning state for one user.

        Args:
            user_id: User identifier.

        Returns:
            Snapshot of user learning state.
        """

        normalized_user_id = self._normalize_user_id(user_id)
        with self._lock:
            state = self._user_learning_states.get(normalized_user_id)
            if state is None:
                return UserLearningState(user_id=normalized_user_id)
            return state.model_copy(deep=True)

    def _load_records_from_repository(self) -> None:
        """Hydrate in-memory state from repository records."""

        persisted_records = self._repository.get_all_feedback()
        with self._lock:
            for record in persisted_records:
                self._append_record(record)
        LOGGER.info("Feedback memory hydrated. loaded_records=%s", len(persisted_records))

    def _append_record(self, feedback: GenerationFeedback) -> None:
        """Append one feedback record and update cached learning indexes.

        Args:
            feedback: Feedback record to cache.
        """

        self._records.append(feedback)
        normalized_topic = self._normalize_topic_key(feedback.topic)
        topic_key = (feedback.user_id, normalized_topic)
        difficulty_level = int(feedback.difficulty_level)
        difficulty_key = (feedback.user_id, difficulty_level)
        mastery_point = (feedback.validation_score + feedback.confidence_score) / 2.0
        self._topic_last_seen_timestamp[topic_key] = feedback.timestamp
        self._topic_attempt_count[topic_key] = self._topic_attempt_count.get(topic_key, 0) + 1
        self._topic_mastery_history.setdefault(topic_key, []).append(mastery_point)
        self._difficulty_mastery_history.setdefault(difficulty_key, []).append(mastery_point)
        self._user_mastery_timeline.setdefault(feedback.user_id, []).append(mastery_point)
        self._update_user_learning_state(
            user_id=feedback.user_id,
            topic_key=normalized_topic,
            difficulty_level=difficulty_level,
        )

    def _update_user_learning_state(
        self,
        user_id: str,
        topic_key: str,
        difficulty_level: int,
    ) -> None:
        """Update in-memory `UserLearningState` after one feedback append."""

        state = self._user_learning_states.get(user_id)
        if state is None:
            state = UserLearningState(user_id=user_id)
            self._user_learning_states[user_id] = state

        topic_history = self._topic_mastery_history.get((user_id, topic_key), [])
        if topic_history:
            state.topic_mastery[topic_key] = self._average_score(topic_history)

        difficulty_history = self._difficulty_mastery_history.get((user_id, difficulty_level), [])
        if difficulty_history:
            state.difficulty_mastery[difficulty_level] = self._average_score(difficulty_history)

        mastery_timeline = self._user_mastery_timeline.get(user_id, [])
        state.learning_velocity = self._calculate_learning_velocity(mastery_timeline)

    def _topic_records(self, topic: str, user_id: str) -> list[GenerationFeedback]:
        """Return all user-scoped records for one normalized topic.

        Args:
            topic: Topic name.
            user_id: User identifier.

        Returns:
            Matching feedback records.
        """

        normalized_topic = self._normalize_topic_key(topic)
        if not normalized_topic:
            return []
        normalized_user_id = self._normalize_user_id(user_id)
        with self._lock:
            return [
                record
                for record in self._records
                if record.user_id == normalized_user_id and record.topic.strip().lower() == normalized_topic
            ]

    @staticmethod
    def _success_rate(records: list[GenerationFeedback]) -> float:
        """Compute success rate from feedback records.

        Args:
            records: Feedback records for the same slice.

        Returns:
            Validation success ratio in [0, 1].
        """

        if not records:
            return 0.0
        valid_count = sum(1 for record in records if record.is_valid)
        return valid_count / len(records)

    @staticmethod
    def _average_confidence(records: list[GenerationFeedback]) -> float:
        """Compute average confidence from feedback records.

        Args:
            records: Feedback records for the same slice.

        Returns:
            Average confidence in [0, 1].
        """

        if not records:
            return 0.0
        return fsum(record.confidence_score for record in records) / len(records)

    @staticmethod
    def _average_score(values: list[float]) -> float:
        """Compute arithmetic mean of non-empty float list."""

        if not values:
            return 0.0
        return fsum(values) / len(values)

    @staticmethod
    def _calculate_learning_velocity(mastery_timeline: list[float]) -> float:
        """Compute recent learning velocity from mastery timeline."""

        if len(mastery_timeline) < 2:
            return 0.0

        window = mastery_timeline[-_LEARNING_VELOCITY_WINDOW:]
        delta = window[-1] - window[0]
        denominator = len(window) - 1
        velocity = delta / denominator
        return min(max(velocity, -1.0), 1.0)

    @staticmethod
    def _normalize_topic_key(topic: str) -> str:
        """Normalize topic names for deterministic dictionary indexing.

        Args:
            topic: Raw topic name.

        Returns:
            Lowercased and stripped topic key.
        """

        return topic.strip().lower()

    @staticmethod
    def _normalize_user_id(user_id: str) -> str:
        """Normalize and validate user identifier.

        Args:
            user_id: Raw user identifier.

        Returns:
            Normalized user identifier.

        Raises:
            ValueError: If user identifier is empty.
        """

        normalized = user_id.strip()
        if not normalized:
            raise ValueError("user_id must not be empty.")
        return normalized
