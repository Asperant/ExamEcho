"""Adaptive decision engine with stochastic topic and difficulty planning."""

from __future__ import annotations

import logging
import os
import random
import threading
from typing import TypedDict

from src.domain.mastery_model import MasteryModel
from src.services.analytics_service import AnalyticsService
from src.services.feedback_service import FeedbackService
from src.services.policy_engine import PolicyEngine

LOGGER = logging.getLogger(__name__)

_rng_lock = threading.Lock()
_seed_env = os.getenv("RANDOM_SEED")
_RNG = random.Random(int(_seed_env) if _seed_env and _seed_env.strip().isdigit() else None)
_FORGETTING_LAMBDA = 0.05


class _TopicSignals(TypedDict):
    """Typed signal bundle used for candidate pair scoring."""

    topic_mastery: float
    velocity: float
    confidence: float
    recency: int
    attempt_count: int


class AdaptiveEngine:
    """Decision engine that combines analytics with epsilon-greedy exploration."""

    def __init__(
        self,
        analytics_service: AnalyticsService,
        feedback_service: FeedbackService,
        policy_engine: PolicyEngine,
    ) -> None:
        """Initialize adaptive decision dependencies.

        Args:
            analytics_service: Analytics engine dependency.
            feedback_service: User-aware feedback memory service.
            policy_engine: Deterministic policy engine.
        """

        self._analytics_service = analytics_service
        self._feedback_service = feedback_service
        self._policy_engine = policy_engine

    def update_policy(self, user_id: str, reward: float) -> None:
        """Forward reward feedback to policy engine for heuristic learning.

        Args:
            user_id: User identifier.
            reward: Normalized reward value in [0, 1].
        """

        self._policy_engine.update_policy(user_id=user_id, reward=reward)
        LOGGER.info(
            "AdaptiveEngine forwarded policy feedback: user_id='%s' reward=%.4f",
            user_id,
            reward,
        )

    def apply_reward_feedback(self, user_id: str, reward: float) -> None:
        """Compatibility wrapper for reward-to-policy wiring.

        Args:
            user_id: User identifier.
            reward: Normalized reward value in [0, 1].
        """

        self.update_policy(user_id=user_id, reward=reward)

    def select_topic(self, user_id: str) -> str:
        """Select the next topic using weighted decision and epsilon exploration.

        Policy:
        - weak topics: 60%
        - strong topics: 20%
        - random exploration pool: 20%

        Args:
            user_id: User identifier.

        Returns:
            Selected topic string.
        """

        topics = self._feedback_service.list_topics(user_id=user_id)
        if not topics:
            LOGGER.info("Adaptive topic decision: fallback to 'general_concepts' (no history).")
            return "general_concepts"

        weak_topics = self._analytics_service.get_weak_topic_clusters(user_id=user_id)
        strong_topics = self._analytics_service.get_strong_topic_clusters(user_id=user_id)
        fallback_topic = self._random_choice(topics)
        policy_topic = self._policy_reference_topic(
            weak_topics=weak_topics,
            strong_topics=strong_topics,
            fallback_topic=fallback_topic,
            user_id=user_id,
        )
        policy_action, action_probabilities, _ = self._policy_engine.select_action(
            user_id=user_id,
            namespace=f"topic:{policy_topic}",
            topic=policy_topic,
            difficulty=self._analytics_service.recommend_next_difficulty(user_id=user_id),
            topic_mastery=self._temporal_weighted_mastery(topic=policy_topic, user_id=user_id),
            velocity=self._analytics_service.get_learning_velocity(topic=policy_topic, user_id=user_id),
            confidence=self._feedback_service.get_topic_confidence(topic=policy_topic, user_id=user_id),
            recency=self._topic_recency_days(topic=policy_topic, user_id=user_id),
            attempt_count=self._feedback_service.get_topic_attempt_count(topic=policy_topic, user_id=user_id),
        )

        if self._is_exploration(user_id=user_id, namespace="topic"):
            selected_topic = self._random_choice(topics)
            LOGGER.info(
                "Adaptive topic decision: exploration selected topic='%s' user_id='%s'.",
                selected_topic,
                user_id,
            )
            return selected_topic

        decision_reason = f"policy_action={policy_action}"
        if policy_action == "decrease_difficulty" and weak_topics:
            selected_topic = self._select_weighted_topic(
                candidates=weak_topics,
                user_id=user_id,
                prefer_weak=True,
            )
        elif policy_action == "increase_difficulty" and strong_topics:
            selected_topic = self._select_weighted_topic(
                candidates=strong_topics,
                user_id=user_id,
                prefer_weak=False,
            )
        elif policy_action == "repeat_topic":
            selected_topic = policy_topic
        elif policy_action == "change_topic":
            selected_topic = self._random_choice(topics)
        else:
            bucket_value = self._random_score()
            if bucket_value < 0.60 and weak_topics:
                selected_topic = self._select_weighted_topic(
                    candidates=weak_topics,
                    user_id=user_id,
                    prefer_weak=True,
                )
                decision_reason = "fallback_exploit_weak_60"
            elif bucket_value < 0.80 and strong_topics:
                selected_topic = self._select_weighted_topic(
                    candidates=strong_topics,
                    user_id=user_id,
                    prefer_weak=False,
                )
                decision_reason = "fallback_exploit_strong_20"
            else:
                selected_topic = self._random_choice(topics)
                decision_reason = "fallback_mixed_random_20"

        LOGGER.info(
            "Adaptive topic decision: exploitation selected topic='%s' reason='%s' "
            "user_id='%s' action_probabilities=%s selected_action='%s'.",
            selected_topic,
            decision_reason,
            user_id,
            action_probabilities,
            policy_action,
        )
        return selected_topic

    def select_difficulty(self, topic: str, user_id: str) -> int:
        """Select difficulty using topic velocity, recommendation, and exploration.

        Args:
            topic: Selected topic.
            user_id: User identifier.

        Returns:
            Difficulty level in [1, 10].
        """

        if self._is_exploration(user_id=user_id, namespace=f"difficulty:{topic}"):
            explored_level = self._random_int(
                minimum=1,
                maximum=10,
            )
            LOGGER.info(
                "Adaptive difficulty decision: exploration selected level=%s topic='%s' user_id='%s'.",
                explored_level,
                topic,
                user_id,
            )
            return explored_level

        recommended_level = self._analytics_service.recommend_next_difficulty(user_id=user_id)
        velocity = self._analytics_service.get_learning_velocity(topic=topic, user_id=user_id)
        temporal_mastery = self._temporal_weighted_mastery(topic=topic, user_id=user_id)
        confidence = self._feedback_service.get_topic_confidence(topic=topic, user_id=user_id)
        recency_days = self._topic_recency_days(topic=topic, user_id=user_id)
        attempts = self._feedback_service.get_topic_attempt_count(topic=topic, user_id=user_id)
        policy_action, action_probabilities, _ = self._policy_engine.select_action(
            user_id=user_id,
            namespace=f"difficulty:{topic}",
            topic=topic,
            difficulty=recommended_level,
            topic_mastery=temporal_mastery,
            velocity=velocity,
            confidence=confidence,
            recency=recency_days,
            attempt_count=attempts,
        )

        adjusted_level = recommended_level
        reason = f"policy_action={policy_action}"
        if policy_action == "increase_difficulty":
            adjusted_level += 1
        elif policy_action == "decrease_difficulty":
            adjusted_level -= 1
        elif policy_action == "change_topic":
            if velocity > 0.08:
                adjusted_level += 1
            elif velocity < -0.02:
                adjusted_level -= 1
        elif policy_action == "repeat_topic":
            if temporal_mastery < 0.45:
                adjusted_level -= 1

        selected_level = min(max(adjusted_level, 1), 10)
        LOGGER.info(
            "Adaptive difficulty decision: exploitation selected level=%s reason='%s' topic='%s' "
            "user_id='%s' action_probabilities=%s selected_action='%s'.",
            selected_level,
            reason,
            topic,
            user_id,
            action_probabilities,
            policy_action,
        )
        return selected_level

    def get_next_question_plan(self, user_id: str) -> dict[str, str | int | bool]:
        """Return next-question plan containing topic and difficulty.

        Args:
            user_id: User identifier.

        Returns:
            Dictionary with selected topic, difficulty, and decision metadata.
        """

        next_action = self.select_next_action(user_id=user_id)
        topic_value = next_action.get("topic")
        difficulty_value = next_action.get("difficulty")
        topic = topic_value if isinstance(topic_value, str) and topic_value.strip() else "general_concepts"
        difficulty = (
            difficulty_value
            if isinstance(difficulty_value, int)
            else self._analytics_service.recommend_next_difficulty(user_id=user_id)
        )
        exploration_topic = bool(next_action.get("topic_exploration", False))
        exploration_difficulty = bool(next_action.get("difficulty_exploration", False))
        return {
            "topic": topic,
            "difficulty": difficulty,
            "topic_exploration": exploration_topic,
            "difficulty_exploration": exploration_difficulty,
        }

    def select_next_action(self, user_id: str) -> dict[str, str | int | bool]:
        """Select topic and difficulty together via candidate-pair scoring.

        Candidate space:
        - topics from user feedback memory (fallback: `general_concepts`)
        - difficulty levels in [1, 10]

        Each `(topic, difficulty)` pair is scored through `PolicyEngine`.
        The pair with the highest score is selected.

        Args:
            user_id: User identifier.

        Returns:
            Dictionary with `topic`, `difficulty`, and exploration metadata.
        """

        topics = self._feedback_service.list_topics(user_id=user_id)
        candidate_topics = topics if topics else ["general_concepts"]
        recommended_difficulty = self._analytics_service.recommend_next_difficulty(user_id=user_id)

        topic_signals = {
            topic: self._topic_policy_signals(topic=topic, user_id=user_id)
            for topic in candidate_topics
        }

        best_topic = candidate_topics[0]
        best_difficulty = recommended_difficulty
        best_score = float("-inf")

        for topic in sorted(candidate_topics):
            signals = topic_signals[topic]
            for difficulty in range(1, 11):
                pair_score = self._score_candidate_pair(
                    user_id=user_id,
                    topic=topic,
                    difficulty=difficulty,
                    recommended_difficulty=recommended_difficulty,
                    topic_mastery=signals["topic_mastery"],
                    velocity=signals["velocity"],
                    confidence=signals["confidence"],
                    recency=signals["recency"],
                    attempt_count=signals["attempt_count"],
                )
                if pair_score > best_score:
                    best_score = pair_score
                    best_topic = topic
                    best_difficulty = difficulty

        selected_action, action_probabilities, _ = self._policy_engine.select_action(
            user_id=user_id,
            namespace=f"pair:{best_topic}:{best_difficulty}",
            topic=best_topic,
            difficulty=best_difficulty,
            topic_mastery=topic_signals[best_topic]["topic_mastery"],
            velocity=topic_signals[best_topic]["velocity"],
            confidence=topic_signals[best_topic]["confidence"],
            recency=topic_signals[best_topic]["recency"],
            attempt_count=topic_signals[best_topic]["attempt_count"],
        )
        topic_exploration = self._is_exploration(user_id=user_id, namespace="pair_topic")
        difficulty_exploration = self._is_exploration(
            user_id=user_id,
            namespace=f"pair_difficulty:{best_topic}",
        )
        selected_topic = self._random_choice(candidate_topics) if topic_exploration else best_topic
        selected_difficulty = (
            self._random_int(minimum=1, maximum=10)
            if difficulty_exploration
            else best_difficulty
        )
        LOGGER.info(
            "Adaptive joint decision selected pair: user_id='%s' topic='%s' difficulty=%s "
            "pair_score=%.4f selected_action='%s' action_probabilities=%s "
            "topic_exploration=%s difficulty_exploration=%s",
            user_id,
            selected_topic,
            selected_difficulty,
            best_score,
            selected_action,
            action_probabilities,
            topic_exploration,
            difficulty_exploration,
        )
        return {
            "topic": selected_topic,
            "difficulty": selected_difficulty,
            "topic_exploration": topic_exploration,
            "difficulty_exploration": difficulty_exploration,
        }

    def _score_candidate_pair(
        self,
        *,
        user_id: str,
        topic: str,
        difficulty: int,
        recommended_difficulty: int,
        topic_mastery: float,
        velocity: float,
        confidence: float,
        recency: int,
        attempt_count: int,
    ) -> float:
        """Score one `(topic, difficulty)` pair using policy and difficulty fit.

        Args:
            user_id: User identifier.
            topic: Topic candidate.
            difficulty: Difficulty candidate in [1, 10].
            recommended_difficulty: Analytics recommendation for user.
            topic_mastery: Topic mastery in [0, 1].
            velocity: Learning velocity in [-1, 1].
            confidence: Topic confidence in [0, 1].
            recency: Days since topic was seen.
            attempt_count: Topic attempt count.

        Returns:
            Pair score where higher is better.
        """

        policy_score, _, _, _ = self._policy_engine.score_candidate(
            user_id=user_id,
            topic_mastery=topic_mastery,
            velocity=velocity,
            confidence=confidence,
            recency=recency,
            attempt_count=attempt_count,
        )
        distance = abs(difficulty - recommended_difficulty)
        difficulty_fit = 1.0 - (distance / 9.0)
        difficulty_fit = min(max(difficulty_fit, 0.0), 1.0)
        recency_weight = 1.0 / (1.0 + (max(recency, 0) / 30.0))
        stochastic_tie_breaker = self._random_score() * 0.0001
        combined_score = (
            0.70 * policy_score
            + 0.20 * difficulty_fit
            + 0.10 * recency_weight
            + stochastic_tie_breaker
        )
        LOGGER.debug(
            (
                "Pair scoring: user_id='%s' topic='%s' difficulty=%s "
                "policy_score=%.4f difficulty_fit=%.4f recency_weight=%.4f combined=%.4f"
            ),
            user_id,
            topic,
            difficulty,
            policy_score,
            difficulty_fit,
            recency_weight,
            combined_score,
        )
        return combined_score

    def _topic_policy_signals(self, topic: str, user_id: str) -> _TopicSignals:
        """Collect topic signals used in policy scoring for candidate ranking.

        Args:
            topic: Topic candidate.
            user_id: User identifier.

        Returns:
            Signal dictionary with mastery, velocity, confidence, recency, attempts.
        """

        return {
            "topic_mastery": self._temporal_weighted_mastery(topic=topic, user_id=user_id),
            "velocity": self._analytics_service.get_learning_velocity(topic=topic, user_id=user_id),
            "confidence": self._feedback_service.get_topic_confidence(topic=topic, user_id=user_id),
            "recency": self._topic_recency_days(topic=topic, user_id=user_id),
            "attempt_count": self._feedback_service.get_topic_attempt_count(topic=topic, user_id=user_id),
        }

    def _policy_reference_topic(
        self,
        weak_topics: list[str],
        strong_topics: list[str],
        fallback_topic: str,
        user_id: str,
    ) -> str:
        """Resolve reference topic used for policy-state scoring.

        Args:
            weak_topics: Weak topic candidates.
            strong_topics: Strong topic candidates.
            fallback_topic: Fallback topic candidate.
            user_id: User identifier.

        Returns:
            Chosen policy-reference topic.
        """

        if weak_topics:
            return self._select_weighted_topic(candidates=weak_topics, user_id=user_id, prefer_weak=True)
        if strong_topics:
            return self._select_weighted_topic(candidates=strong_topics, user_id=user_id, prefer_weak=False)
        return fallback_topic

    def _select_weighted_topic(self, candidates: list[str], user_id: str, prefer_weak: bool) -> str:
        """Select one topic from candidates using temporal weighting.

        Args:
            candidates: Candidate topic list.
            user_id: User identifier.
            prefer_weak: Whether lower temporal mastery should be preferred.

        Returns:
            Selected topic.
        """

        normalized_candidates = [candidate.strip() for candidate in candidates if candidate.strip()]
        if not normalized_candidates:
            all_topics = self._feedback_service.list_topics(user_id=user_id)
            return self._random_choice(all_topics)

        scored_candidates = [
            (
                topic,
                self._temporal_weighted_mastery(topic=topic, user_id=user_id),
            )
            for topic in normalized_candidates
        ]
        scored_candidates.sort(
            key=lambda item: (item[1], item[0].lower()),
            reverse=not prefer_weak,
        )
        return scored_candidates[0][0]

    def _temporal_weighted_mastery(self, topic: str, user_id: str) -> float:
        """Compute temporal mastery with forgetting-curve recency decay.

        Args:
            topic: Topic name.
            user_id: User identifier.

        Returns:
            Temporal-weighted mastery in [0, 1].
        """

        trend = self._analytics_service.get_topic_mastery_trend(topic=topic, user_id=user_id)
        if not trend:
            return 0.5

        weighted_sum = 0.0
        weight_total = 0.0
        for index, value in enumerate(trend, start=1):
            weight = float(index)
            weighted_sum += value * weight
            weight_total += weight
        if weight_total <= 0.0:
            return 0.5
        mastery = weighted_sum / weight_total
        recency_days = self._topic_recency_days(topic=topic, user_id=user_id)
        return MasteryModel.temporal_mastery(
            latest_mastery=mastery,
            recency_days=recency_days,
            decay_lambda=_FORGETTING_LAMBDA,
        )

    def _topic_recency_days(self, topic: str, user_id: str) -> int:
        """Return safe recency day value for one topic and user.

        Args:
            topic: Topic name.
            user_id: User identifier.

        Returns:
            Non-negative recency day count.
        """

        days = self._feedback_service.get_topic_days_since_last_seen(topic=topic, user_id=user_id)
        if days is None:
            return 365
        return max(days, 0)

    def _is_exploration(self, user_id: str, namespace: str) -> bool:
        """Return stochastic epsilon-greedy exploration decision.

        Uses the per-user decaying epsilon from PolicyEngine.
        Exploration probability decreases as the user accumulates steps.

        Args:
            user_id: User identifier.
            namespace: Decision namespace.

        Returns:
            `True` when exploration branch is selected.
        """

        _ = namespace  # kept for signature compatibility
        user_epsilon = self._policy_engine.get_user_epsilon(user_id=user_id)
        score = self._random_score()
        LOGGER.debug(
            "Exploration check: user_id='%s' epsilon=%.4f score=%.4f explore=%s",
            user_id,
            user_epsilon,
            score,
            score < user_epsilon,
        )
        return score < user_epsilon

    @staticmethod
    def _random_choice(values: list[str]) -> str:
        """Select one value randomly from a string list.

        Thread-safe via module-level RNG lock.

        Args:
            values: Candidate value list.

        Returns:
            Randomly selected candidate value.
        """

        if not values:
            return "general_concepts"
        with _rng_lock:
            return _RNG.choice(values)

    @staticmethod
    def _random_int(minimum: int, maximum: int) -> int:
        """Return random integer in inclusive range.

        Thread-safe via module-level RNG lock.

        Args:
            minimum: Minimum value.
            maximum: Maximum value.

        Returns:
            Random integer in [minimum, maximum].
        """

        if minimum > maximum:
            raise ValueError("minimum must be less than or equal to maximum.")
        with _rng_lock:
            return _RNG.randint(minimum, maximum)

    @staticmethod
    def _random_score() -> float:
        """Return random score in [0, 1).

        Thread-safe via module-level RNG lock.

        Returns:
            Random float in [0, 1).
        """

        with _rng_lock:
            return _RNG.random()
