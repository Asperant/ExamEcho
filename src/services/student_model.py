"""Student performance modeling service for adaptive exam generation."""

from __future__ import annotations

import math

from src.services.analytics_service import AnalyticsService
from src.services.feedback_service import FeedbackService

_PERFORMANCE_WEIGHT = 0.60
_CONFIDENCE_WEIGHT = 0.40
_MASTERY_WEIGHT = 0.65
_HISTORY_WEIGHT = 0.35
_FORGETTING_LAMBDA = 0.05
_REVISIT_MASTERY_THRESHOLD = 0.60
_REVISIT_STALE_DAYS = 10
_TREND_DIRECTION_WEIGHT = 0.70
_VELOCITY_WEIGHT = 0.30
_MAX_TREND_ADJUSTMENT = 0.25


class StudentModel:
    """Model that estimates topic mastery and difficulty readiness from feedback."""

    def __init__(
        self,
        feedback_service: FeedbackService,
        analytics_service: AnalyticsService,
    ) -> None:
        """Initialize student model dependencies.

        Args:
            feedback_service: Feedback memory service used for historical metrics.
            analytics_service: Analytics service for trend and velocity signals.
        """

        self._feedback_service = feedback_service
        self._analytics_service = analytics_service

    def get_topic_mastery(self, topic: str, user_id: str) -> float:
        """Return estimated mastery score for a user's topic.

        Args:
            topic: Topic name.
            user_id: User identifier.

        Returns:
            Mastery score in range [0, 1].
        """

        topic_performance = self._feedback_service.get_topic_performance(topic=topic, user_id=user_id)
        topic_confidence = self._feedback_service.get_topic_confidence(topic=topic, user_id=user_id)
        return self._blend_scores(topic_performance, topic_confidence)

    def get_difficulty_readiness(self, level: int, user_id: str) -> float:
        """Return estimated readiness score for a user's difficulty level.

        Args:
            level: Difficulty level.
            user_id: User identifier.

        Returns:
            Readiness score in range [0, 1].
        """

        difficulty_performance = self._feedback_service.get_difficulty_performance(level=level, user_id=user_id)
        difficulty_confidence = self._feedback_service.get_difficulty_confidence(level=level, user_id=user_id)
        return self._blend_scores(difficulty_performance, difficulty_confidence)

    def apply_time_decay(self, topic: str, user_id: str) -> float:
        """Return forgetting-curve decay factor for topic mastery recency.

        Args:
            topic: Topic name.
            user_id: User identifier.

        Returns:
            Exponential decay factor in range [0, 1]:
            `exp(-lambda * days_since_last_seen)`.
        """

        days_since_last_seen = self._feedback_service.get_topic_days_since_last_seen(
            topic=topic,
            user_id=user_id,
        )
        if days_since_last_seen is None:
            return 1.0
        days = max(days_since_last_seen, 0)
        decay_factor = math.exp(-_FORGETTING_LAMBDA * days)
        return min(max(decay_factor, 0.0), 1.0)

    def get_effective_mastery(self, topic: str, user_id: str) -> float:
        """Return effective mastery with historical trend and time decay.

        Args:
            topic: Topic name.
            user_id: User identifier.

        Returns:
            Effective mastery score in range [0, 1].
        """

        base_mastery = self.get_topic_mastery(topic=topic, user_id=user_id)
        history = self._analytics_service.get_topic_mastery_trend(topic=topic, user_id=user_id)
        history_tail = history[-5:]
        history_mastery = sum(history_tail) / len(history_tail) if history_tail else base_mastery
        recency_factor = self.apply_time_decay(topic=topic, user_id=user_id)
        blended_mastery = (_MASTERY_WEIGHT * base_mastery) + (_HISTORY_WEIGHT * history_mastery)
        trend_direction = self._trend_direction(history)
        learning_velocity = self._analytics_service.get_learning_velocity(topic=topic, user_id=user_id)
        trend_signal = (
            _TREND_DIRECTION_WEIGHT * trend_direction
            + _VELOCITY_WEIGHT * learning_velocity
        )
        trend_adjustment = 1.0 + min(max(trend_signal, -_MAX_TREND_ADJUSTMENT), _MAX_TREND_ADJUSTMENT)
        effective_mastery = blended_mastery * recency_factor * trend_adjustment
        return min(max(effective_mastery, 0.0), 1.0)

    def should_revisit_topic(self, topic: str, user_id: str) -> bool:
        """Return whether a topic should be revisited for one user.

        Rule:
        - Revisit when mastery is low and topic has not been seen recently.
        - Also revisit very low mastery topics even if recently seen.

        Args:
            topic: Topic name.
            user_id: User identifier.

        Returns:
            `True` if topic should be prioritized for revisit, else `False`.
        """

        attempt_count = self._feedback_service.get_topic_attempt_count(topic=topic, user_id=user_id)
        if attempt_count <= 0:
            return False

        effective_mastery = self.get_effective_mastery(topic=topic, user_id=user_id)
        days_since_last_seen = self._feedback_service.get_topic_days_since_last_seen(
            topic=topic,
            user_id=user_id,
        )
        if days_since_last_seen is None:
            return effective_mastery < _REVISIT_MASTERY_THRESHOLD

        is_low_and_stale = (
            effective_mastery < _REVISIT_MASTERY_THRESHOLD
            and days_since_last_seen >= _REVISIT_STALE_DAYS
        )
        is_critical_low = effective_mastery < 0.40
        return is_low_and_stale or is_critical_low

    def get_weak_topics(self, top_k: int, user_id: str) -> list[str]:
        """Return weakest topics ordered by ascending mastery for one user.

        Args:
            top_k: Maximum number of topics to return.
            user_id: User identifier.

        Returns:
            Topic names sorted from weakest to strongest.

        Raises:
            ValueError: If `top_k` is not greater than zero.
        """

        self._validate_top_k(top_k=top_k)
        topics = self._feedback_service.list_topics(user_id=user_id)
        scored_topics = [(topic, self.get_effective_mastery(topic=topic, user_id=user_id)) for topic in topics]
        scored_topics.sort(key=lambda item: (item[1], item[0].lower()))
        return [topic for topic, _ in scored_topics[:top_k]]

    def get_strong_topics(self, top_k: int, user_id: str) -> list[str]:
        """Return strongest topics ordered by descending mastery for one user.

        Args:
            top_k: Maximum number of topics to return.
            user_id: User identifier.

        Returns:
            Topic names sorted from strongest to weakest.

        Raises:
            ValueError: If `top_k` is not greater than zero.
        """

        self._validate_top_k(top_k=top_k)
        topics = self._feedback_service.list_topics(user_id=user_id)
        scored_topics = [(topic, self.get_effective_mastery(topic=topic, user_id=user_id)) for topic in topics]
        scored_topics.sort(key=lambda item: (item[1], item[0].lower()), reverse=True)
        return [topic for topic, _ in scored_topics[:top_k]]

    @staticmethod
    def _blend_scores(performance_score: float, confidence_score: float) -> float:
        """Blend performance and confidence into a deterministic composite score.

        Args:
            performance_score: Success rate score in [0, 1].
            confidence_score: Confidence score in [0, 1].

        Returns:
            Blended score in [0, 1].
        """

        blended = (_PERFORMANCE_WEIGHT * performance_score) + (_CONFIDENCE_WEIGHT * confidence_score)
        return min(max(blended, 0.0), 1.0)

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        """Validate `top_k` argument.

        Args:
            top_k: Requested number of topics.

        Raises:
            ValueError: If `top_k` is not greater than zero.
        """

        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")

    @staticmethod
    def _trend_direction(trend: list[float]) -> float:
        """Return normalized trend direction from mastery history.

        Args:
            trend: Mastery trend values.

        Returns:
            Direction value in [-1, 1].
        """

        if len(trend) < 2:
            return 0.0
        direction = trend[-1] - trend[0]
        return min(max(direction, -1.0), 1.0)
