"""Analytics engine for user learning behavior and adaptive decisions."""

from __future__ import annotations

from src.services.feedback_service import FeedbackService

_VELOCITY_WINDOW = 5
_WEAK_MASTERY_THRESHOLD = 0.55
_WEAK_CONFIDENCE_THRESHOLD = 0.55
_STRONG_MASTERY_THRESHOLD = 0.75
_STRONG_CONFIDENCE_THRESHOLD = 0.70


class AnalyticsService:
    """Service that analyzes user learning patterns from feedback history."""

    def __init__(self, feedback_service: FeedbackService) -> None:
        """Initialize analytics dependencies.

        Args:
            feedback_service: User-aware feedback service.
        """

        self._feedback_service = feedback_service

    def get_topic_mastery_trend(self, topic: str, user_id: str) -> list[float]:
        """Return mastery trend values over time for one topic and user.

        Args:
            topic: Topic name.
            user_id: User identifier.

        Returns:
            Ordered mastery trend values in [0, 1].
        """

        return self._feedback_service.get_topic_mastery_history(topic=topic, user_id=user_id)

    def get_learning_velocity(self, topic: str, user_id: str) -> float:
        """Return recent learning velocity for one topic and user.

        Velocity is computed from the last N mastery points as average change per
        attempt.

        Args:
            topic: Topic name.
            user_id: User identifier.

        Returns:
            Learning velocity in range [-1, 1].
        """

        trend = self.get_topic_mastery_trend(topic=topic, user_id=user_id)
        if len(trend) < 2:
            return 0.0

        window = trend[-_VELOCITY_WINDOW:]
        delta = window[-1] - window[0]
        denominator = len(window) - 1
        velocity = delta / denominator
        return min(max(velocity, -1.0), 1.0)

    def get_weak_topic_clusters(self, user_id: str) -> list[str]:
        """Return weak topic cluster list for one user.

        Weak cluster criteria:
        - low mastery
        - low confidence

        Args:
            user_id: User identifier.

        Returns:
            Topic list sorted alphabetically.
        """

        topics = self._feedback_service.list_topics(user_id=user_id)
        weak_topics: list[str] = []
        for topic in topics:
            mastery = self._feedback_service.get_topic_performance(topic=topic, user_id=user_id)
            confidence = self._feedback_service.get_topic_confidence(topic=topic, user_id=user_id)
            if mastery < _WEAK_MASTERY_THRESHOLD and confidence < _WEAK_CONFIDENCE_THRESHOLD:
                weak_topics.append(topic)
        return sorted(weak_topics)

    def get_strong_topic_clusters(self, user_id: str) -> list[str]:
        """Return strong topic cluster list for one user.

        Strong cluster criteria:
        - high mastery
        - high confidence

        Args:
            user_id: User identifier.

        Returns:
            Topic list sorted alphabetically.
        """

        topics = self._feedback_service.list_topics(user_id=user_id)
        strong_topics: list[str] = []
        for topic in topics:
            mastery = self._feedback_service.get_topic_performance(topic=topic, user_id=user_id)
            confidence = self._feedback_service.get_topic_confidence(topic=topic, user_id=user_id)
            if mastery >= _STRONG_MASTERY_THRESHOLD and confidence >= _STRONG_CONFIDENCE_THRESHOLD:
                strong_topics.append(topic)
        return sorted(strong_topics)

    def recommend_next_difficulty(self, user_id: str) -> int:
        """Recommend next difficulty level from readiness and confidence.

        Args:
            user_id: User identifier.

        Returns:
            Recommended difficulty level in [1, 10].
        """

        observed_levels = self._feedback_service.list_difficulty_levels(user_id=user_id)
        average_confidence = self._feedback_service.get_average_confidence(user_id=user_id)

        if not observed_levels:
            if average_confidence < 0.40:
                return 4
            if average_confidence > 0.75:
                return 7
            return 5

        scored_levels: list[tuple[int, float]] = []
        for level in observed_levels:
            readiness = self._feedback_service.get_difficulty_performance(level=level, user_id=user_id)
            confidence = self._feedback_service.get_difficulty_confidence(level=level, user_id=user_id)
            score = (0.65 * readiness) + (0.35 * confidence)
            scored_levels.append((level, score))

        best_level, best_score = max(scored_levels, key=lambda item: (item[1], item[0]))
        if best_score < 0.50:
            return max(1, best_level - 1)
        if best_score > 0.80 and average_confidence >= 0.70:
            return min(10, best_level + 1)
        return best_level
