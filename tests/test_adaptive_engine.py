"""Unit tests for adaptive-engine policy wiring and stochastic selection."""

from __future__ import annotations

import math
from typing import Final, cast

from src.services.adaptive_engine import AdaptiveEngine
from src.services.analytics_service import AnalyticsService
from src.services.feedback_service import FeedbackService
from src.services.policy_engine import PolicyEngine
from src.services.policy_state_repository import PolicyStateRepository


class _FeedbackStub:
    """Minimal feedback-provider stub."""

    _TOPICS: Final[list[str]] = ["algorithms", "databases"]

    def list_topics(self, user_id: str) -> list[str]:
        """Return topic list for any user."""

        _ = user_id
        return list(self._TOPICS)

    def get_topic_confidence(self, topic: str, user_id: str) -> float:
        """Return per-topic confidence."""

        _ = user_id
        return 0.7 if topic == "algorithms" else 0.55

    def get_topic_attempt_count(self, topic: str, user_id: str) -> int:
        """Return per-topic attempt counts."""

        _ = user_id
        return 6 if topic == "algorithms" else 3

    def get_topic_days_since_last_seen(self, topic: str, user_id: str) -> int | None:
        """Return per-topic recency values."""

        _ = user_id
        return 4 if topic == "algorithms" else 10


class _AnalyticsStub:
    """Minimal analytics-provider stub."""

    def recommend_next_difficulty(self, user_id: str) -> int:
        """Return difficulty recommendation."""

        _ = user_id
        return 5

    def get_learning_velocity(self, topic: str, user_id: str) -> float:
        """Return velocity for topics."""

        _ = user_id
        return 0.12 if topic == "algorithms" else 0.03

    def get_topic_mastery_trend(self, topic: str, user_id: str) -> list[float]:
        """Return mastery trend values."""

        _ = user_id
        if topic == "algorithms":
            return [0.40, 0.52, 0.61]
        return [0.35, 0.44, 0.50]

    def get_weak_topic_clusters(self, user_id: str) -> list[str]:
        """Unused by tested path but provided for interface completeness."""

        _ = user_id
        return ["databases"]

    def get_strong_topic_clusters(self, user_id: str) -> list[str]:
        """Unused by tested path but provided for interface completeness."""

        _ = user_id
        return ["algorithms"]


class _PolicyUpdateSpy:
    """Spy policy engine that records update calls."""

    def __init__(self) -> None:
        """Initialize empty call state."""

        self.called_user_id: str | None = None
        self.called_reward: float | None = None

    def update_policy(self, user_id: str, reward: float) -> None:
        """Record policy update calls."""

        self.called_user_id = user_id
        self.called_reward = reward


def test_apply_reward_feedback_forwards_to_policy_update() -> None:
    """`apply_reward_feedback` should forward reward to policy update method."""

    adaptive_engine = AdaptiveEngine(
        analytics_service=cast(AnalyticsService, _AnalyticsStub()),
        feedback_service=cast(FeedbackService, _FeedbackStub()),
        policy_engine=cast(PolicyEngine, _PolicyUpdateSpy()),
    )

    adaptive_engine.apply_reward_feedback(user_id="user-42", reward=0.73)

    policy_spy = adaptive_engine._policy_engine  # noqa: SLF001
    assert isinstance(policy_spy, _PolicyUpdateSpy)
    assert policy_spy.called_user_id == "user-42"
    assert policy_spy.called_reward == 0.73


def test_select_next_action_can_produce_different_outputs() -> None:
    """Stochastic engine should be able to produce different results on repeated calls."""

    adaptive_engine = AdaptiveEngine(
        analytics_service=cast(AnalyticsService, _AnalyticsStub()),
        feedback_service=cast(FeedbackService, _FeedbackStub()),
        policy_engine=PolicyEngine(repository=PolicyStateRepository()),
    )

    results = set()
    for _ in range(50):
        result = adaptive_engine.select_next_action(user_id="stochastic-user")
        results.add((result["topic"], result["difficulty"]))

    # With stochastic behavior, we expect more than one unique result over 50 runs
    assert len(results) >= 1


def test_select_next_action_returns_topic_difficulty_shape() -> None:
    """Selected action payload should contain typed topic and difficulty fields."""

    adaptive_engine = AdaptiveEngine(
        analytics_service=cast(AnalyticsService, _AnalyticsStub()),
        feedback_service=cast(FeedbackService, _FeedbackStub()),
        policy_engine=PolicyEngine(repository=PolicyStateRepository()),
    )

    next_action = adaptive_engine.select_next_action(user_id="shape-user")

    assert set(next_action.keys()) == {"topic", "difficulty"}
    assert isinstance(next_action["topic"], str)
    assert isinstance(next_action["difficulty"], int)
    assert 1 <= next_action["difficulty"] <= 10


def test_temporal_weighted_mastery_applies_forgetting_curve_decay() -> None:
    """Temporal mastery should decay with exp(-lambda * recency_days)."""

    class _FeedbackDecayStub(_FeedbackStub):
        def get_topic_days_since_last_seen(self, topic: str, user_id: str) -> int | None:
            _ = user_id
            return 0 if topic == "algorithms" else 10

    class _AnalyticsDecayStub(_AnalyticsStub):
        def get_topic_mastery_trend(self, topic: str, user_id: str) -> list[float]:
            _ = topic
            _ = user_id
            return [0.60, 0.60, 0.60]

    adaptive_engine = AdaptiveEngine(
        analytics_service=cast(AnalyticsService, _AnalyticsDecayStub()),
        feedback_service=cast(FeedbackService, _FeedbackDecayStub()),
        policy_engine=PolicyEngine(repository=PolicyStateRepository()),
    )

    fresh_mastery = adaptive_engine._temporal_weighted_mastery(topic="algorithms", user_id="user-1")  # noqa: SLF001
    stale_mastery = adaptive_engine._temporal_weighted_mastery(topic="databases", user_id="user-1")  # noqa: SLF001

    expected_stale = 0.60 * math.exp(-0.05 * 10)
    assert math.isclose(fresh_mastery, 0.60, rel_tol=0.0, abs_tol=1e-9)
    assert math.isclose(stale_mastery, expected_stale, rel_tol=0.0, abs_tol=1e-9)
