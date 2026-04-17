"""Policy engine for adaptive action selection with stochastic sampling."""

from __future__ import annotations

import logging
import os
import random
import threading
from math import exp
from typing import Literal, TypeAlias

from src.services.policy_state import PolicyState
from src.services.policy_state_repository import (
    PolicyStateRepository,
    get_policy_state_repository,
)

LOGGER = logging.getLogger(__name__)

ActionName: TypeAlias = Literal[
    "increase_difficulty",
    "decrease_difficulty",
    "change_topic",
    "repeat_topic",
]

_ACTIONS: tuple[ActionName, ...] = (
    "increase_difficulty",
    "decrease_difficulty",
    "change_topic",
    "repeat_topic",
)

_POLICY_SEED_NAMESPACE = "EXAMECHO_POLICY_ENGINE_V1"

_Q_LEARNING_RATE: float = 0.10
_Q_INITIAL_VALUE: float = 0.50
_Q_HEURISTIC_BLEND: float = 0.70

_pe_rng_lock = threading.Lock()
_pe_seed_env = os.getenv("RANDOM_SEED")
_PE_RNG = random.Random(int(_pe_seed_env) if _pe_seed_env and _pe_seed_env.strip().isdigit() else None)


class PolicyEngine:
    """Policy engine that converts state signals into action probabilities."""

    def __init__(self, repository: PolicyStateRepository | None = None) -> None:
        """Initialize policy engine dependencies.

        Args:
            repository: Optional policy-state repository dependency.
        """

        self._repository = repository or get_policy_state_repository()
        self._q_values: dict[str, dict[ActionName, float]] = {}

    def compute_action_scores(
        self,
        topic_mastery: float,
        velocity: float,
        confidence: float,
        recency: int,
        attempt_count: int,
    ) -> dict[ActionName, float]:
        """Compute action scores from learner-state signals.

        Args:
            topic_mastery: Topic mastery score in [0, 1].
            velocity: Learning velocity in [-1, 1].
            confidence: Confidence score in [0, 1].
            recency: Days since topic was seen.
            attempt_count: Number of attempts on the topic.

        Returns:
            Action-score dictionary.
        """

        mastery = self._clamp(topic_mastery, minimum=0.0, maximum=1.0)
        conf = self._clamp(confidence, minimum=0.0, maximum=1.0)
        vel = self._clamp(velocity, minimum=-1.0, maximum=1.0)
        recency_days = max(recency, 0)
        attempts = max(attempt_count, 0)

        recency_signal = self._recency_signal(recency_days)
        experience_signal = self._experience_signal(attempts)
        momentum_positive = max(vel, 0.0)
        momentum_negative = max(-vel, 0.0)
        low_mastery_pressure = (1.0 - mastery) * (1.0 - conf)

        scores: dict[ActionName, float] = {
            "increase_difficulty": (
                0.45 * mastery
                + 0.35 * conf
                + 0.25 * momentum_positive
                + 0.15 * recency_signal
                + 0.10 * experience_signal
            ),
            "decrease_difficulty": (
                0.55 * low_mastery_pressure
                + 0.30 * momentum_negative
                + 0.15 * (1.0 - recency_signal)
            ),
            "change_topic": (
                0.45 * (1.0 - recency_signal)
                + 0.30 * momentum_negative
                + 0.25 * (1.0 - conf)
            ),
            "repeat_topic": (
                0.40 * (1.0 - mastery)
                + 0.25 * (1.0 - conf)
                + 0.20 * recency_signal
                + 0.15 * experience_signal
            ),
        }
        return scores

    def softmax_probabilities(
        self,
        action_scores: dict[ActionName, float],
    ) -> dict[ActionName, float]:
        """Convert action scores into softmax probabilities.

        Args:
            action_scores: Action-score dictionary.

        Returns:
            Action-probability dictionary.
        """

        logits = [action_scores[action] for action in _ACTIONS]
        max_logit = max(logits)
        exponentials = [exp(logit - max_logit) for logit in logits]
        denominator = sum(exponentials)
        if denominator <= 0.0:
            uniform_probability = 1.0 / len(_ACTIONS)
            return {action: uniform_probability for action in _ACTIONS}

        probabilities = {
            action: exponentials[index] / denominator
            for index, action in enumerate(_ACTIONS)
        }
        return probabilities

    def select_action(
        self,
        *,
        user_id: str,
        namespace: str,
        topic: str,
        difficulty: int,
        topic_mastery: float,
        velocity: float,
        confidence: float,
        recency: int,
        attempt_count: int,
    ) -> tuple[ActionName, dict[ActionName, float], dict[ActionName, float]]:
        """Select one action using stochastic sampling over softmax probabilities.

        Args:
            user_id: User identifier.
            namespace: Decision namespace.
            topic: Current topic.
            difficulty: Current difficulty suggestion.
            topic_mastery: Topic mastery score in [0, 1].
            velocity: Learning velocity in [-1, 1].
            confidence: Confidence score in [0, 1].
            recency: Days since topic was seen.
            attempt_count: Number of attempts on the topic.

        Returns:
            Tuple of selected action, probabilities, and action scores.
        """

        state = self._repository.get_or_create(user_id=user_id)
        LOGGER.info(
            "PolicyEngine state before decision: user_id='%s' last_action='%s' "
            "last_reward=%s step_count=%s",
            user_id,
            state.last_action,
            state.last_reward,
            state.step_count,
        )

        scores = self.compute_action_scores(
            topic_mastery=topic_mastery,
            velocity=velocity,
            confidence=confidence,
            recency=recency,
            attempt_count=attempt_count,
        )
        scores = self._apply_q_values(user_id=user_id, scores=scores)
        scores = self._apply_state_awareness(scores=scores, state=state)
        probabilities = self.softmax_probabilities(scores)
        sample = self._random_score()
        selected_action = self._sample_from_probabilities(probabilities=probabilities, sample=sample)

        state.update_action(action=selected_action, topic=topic, difficulty=difficulty)
        state.increment_step()
        current_epsilon = state.decay_epsilon()
        self._repository.update(state)

        LOGGER.info(
            "PolicyEngine decision: user_id='%s' namespace='%s' probabilities=%s "
            "selected_action='%s' epsilon=%.4f step_count=%s",
            user_id,
            namespace,
            probabilities,
            selected_action,
            current_epsilon,
            state.step_count,
        )

        return selected_action, probabilities, scores

    def get_user_epsilon(self, user_id: str) -> float:
        """Return the current per-user epsilon value for exploration decisions.

        Args:
            user_id: User identifier.

        Returns:
            Decayed epsilon value in [MIN_EPSILON, INITIAL_EPSILON].
        """

        state = self._repository.get_or_create(user_id=user_id)
        return state.epsilon

    def update_policy(self, user_id: str, reward: float) -> None:
        """Apply incremental Q-value update for the last selected action.

        Uses the update rule: Q_new = Q_old + alpha * (reward - Q_old)
        where alpha = 0.1. This provides a lightweight reinforcement-like
        learning signal without requiring deep RL frameworks.

        Args:
            user_id: User identifier.
            reward: Normalized reward score in [0, 1].
        """

        normalized_user_id = user_id.strip()
        if not normalized_user_id:
            raise ValueError("user_id must not be empty.")

        state = self._repository.get_or_create(user_id=normalized_user_id)
        clamped_reward = min(max(reward, 0.0), 1.0)
        state.last_reward = clamped_reward

        if state.last_action is None:
            self._repository.update(state)
            LOGGER.info(
                "Q-value update skipped: no last_action for user_id='%s'.",
                normalized_user_id,
            )
            return

        if state.last_action not in _ACTIONS:
            self._repository.update(state)
            LOGGER.warning(
                "Q-value update skipped: unknown last_action='%s' for user_id='%s'.",
                state.last_action,
                normalized_user_id,
            )
            return

        action = state.last_action
        q_table = self._get_or_create_q_values(user_id=normalized_user_id)
        old_q = q_table[action]

        new_q = old_q + _Q_LEARNING_RATE * (clamped_reward - old_q)
        q_table[action] = new_q

        self._repository.update(state)
        LOGGER.info(
            "Q-value updated: user_id='%s' action='%s' reward=%.4f "
            "old_q=%.4f new_q=%.4f alpha=%.2f",
            normalized_user_id,
            action,
            clamped_reward,
            old_q,
            new_q,
            _Q_LEARNING_RATE,
        )

    def score_candidate(
        self,
        *,
        user_id: str,
        topic_mastery: float,
        velocity: float,
        confidence: float,
        recency: int,
        attempt_count: int,
    ) -> tuple[float, ActionName, dict[ActionName, float], dict[ActionName, float]]:
        """Score one topic/difficulty candidate using policy action dynamics.

        This method does not mutate policy state. It can be used to rank many
        candidates and then call `select_action` only for the winning pair.

        Args:
            user_id: User identifier.
            topic_mastery: Topic mastery score in [0, 1].
            velocity: Learning velocity in [-1, 1].
            confidence: Confidence score in [0, 1].
            recency: Days since topic was seen.
            attempt_count: Number of attempts on the topic.

        Returns:
            Tuple of:
            - best action score
            - best action name
            - action scores
            - softmax probabilities
        """

        state = self._repository.get_or_create(user_id=user_id)
        scores = self.compute_action_scores(
            topic_mastery=topic_mastery,
            velocity=velocity,
            confidence=confidence,
            recency=recency,
            attempt_count=attempt_count,
        )
        scores = self._apply_q_values(user_id=user_id, scores=scores)
        scores = self._apply_state_awareness(scores=scores, state=state)
        probabilities = self.softmax_probabilities(scores)
        best_action = self._best_action_by_score(scores=scores)
        best_score = scores[best_action]
        return best_score, best_action, scores, probabilities

    @staticmethod
    def _apply_state_awareness(
        scores: dict[ActionName, float],
        state: PolicyState,
    ) -> dict[ActionName, float]:
        """Apply light state-aware bias to action scores.

        Args:
            scores: Base action scores.
            state: Current user policy state.

        Returns:
            State-aware adjusted scores.
        """

        adjusted_scores = dict(scores)
        if state.last_action is None:
            return adjusted_scores

        step_factor = min(state.step_count / 100.0, 1.0)
        reward_signal = (state.last_reward if state.last_reward is not None else 0.5) - 0.5
        action_bias = step_factor * reward_signal * 0.10

        if state.last_action in adjusted_scores:
            selected_action = state.last_action
            if selected_action in adjusted_scores:
                adjusted_scores[selected_action] += action_bias

        return adjusted_scores

    def _apply_q_values(
        self,
        user_id: str,
        scores: dict[ActionName, float],
    ) -> dict[ActionName, float]:
        """Blend heuristic action scores with learned Q-values.

        Combined score = (1 - Q_HEURISTIC_BLEND) * Q(a) + Q_HEURISTIC_BLEND * heuristic(a)

        When no Q-values exist yet, heuristic scores are returned unchanged.

        Args:
            user_id: User identifier.
            scores: Base heuristic action scores.

        Returns:
            Blended scores combining Q-value estimates with heuristic signals.
        """

        normalized_user_id = user_id.strip()
        if not normalized_user_id:
            return dict(scores)

        q_table = self._q_values.get(normalized_user_id)
        if q_table is None:
            return dict(scores)

        q_blend = 1.0 - _Q_HEURISTIC_BLEND
        blended_scores: dict[ActionName, float] = {}
        for action in _ACTIONS:
            q_val = q_table.get(action, _Q_INITIAL_VALUE)
            heuristic_val = scores.get(action, 0.0)
            blended_scores[action] = q_blend * q_val + _Q_HEURISTIC_BLEND * heuristic_val
        return blended_scores

    def _get_or_create_q_values(self, user_id: str) -> dict[ActionName, float]:
        """Return per-user Q-value table, initializing defaults when needed.

        Args:
            user_id: User identifier.

        Returns:
            Mutable per-action Q-value dictionary.
        """

        existing = self._q_values.get(user_id)
        if existing is not None:
            return existing

        initialized = {action: _Q_INITIAL_VALUE for action in _ACTIONS}
        self._q_values[user_id] = initialized
        return initialized

    def get_q_values(self, user_id: str) -> dict[ActionName, float]:
        """Return a copy of the current Q-value table for a user.

        Args:
            user_id: User identifier.

        Returns:
            Copy of per-action Q-value dictionary.
        """

        return dict(self._get_or_create_q_values(user_id=user_id.strip()))

    @staticmethod
    def _best_action_by_score(scores: dict[ActionName, float]) -> ActionName:
        """Select highest-scoring action with tie-breaking.

        Args:
            scores: Action-score dictionary.

        Returns:
            Highest-scoring action. Ties are resolved by `_ACTIONS` order.
        """

        best_action = _ACTIONS[0]
        best_score = scores.get(best_action, float("-inf"))
        for action in _ACTIONS[1:]:
            action_score = scores.get(action, float("-inf"))
            if action_score > best_score:
                best_score = action_score
                best_action = action
        return best_action

    @staticmethod
    def _sample_from_probabilities(
        probabilities: dict[ActionName, float],
        sample: float,
    ) -> ActionName:
        """Sample one action from probabilities using random sample value.

        Args:
            probabilities: Action-probability dictionary.
            sample: Random sample in [0, 1).

        Returns:
            Selected action.
        """

        cumulative = 0.0
        for action in _ACTIONS:
            cumulative += probabilities[action]
            if sample <= cumulative:
                return action
        return _ACTIONS[-1]

    @staticmethod
    def _recency_signal(recency_days: int) -> float:
        """Return normalized recency signal where recent data has higher weight.

        Args:
            recency_days: Number of days since last seen.

        Returns:
            Recency signal in [0, 1].
        """

        return 1.0 / (1.0 + (recency_days / 30.0))

    @staticmethod
    def _experience_signal(attempt_count: int) -> float:
        """Return normalized experience signal from attempt count.

        Args:
            attempt_count: Topic attempt count.

        Returns:
            Experience signal in [0, 1].
        """

        return min(attempt_count / 20.0, 1.0)

    @staticmethod
    def _random_score() -> float:
        """Return random score in [0, 1).

        Thread-safe via module-level RNG lock.

        Returns:
            Random float in [0, 1).
        """

        with _pe_rng_lock:
            return _PE_RNG.random()

    @staticmethod
    def _clamp(value: float, minimum: float, maximum: float) -> float:
        """Clamp value into inclusive numeric bounds.

        Args:
            value: Raw value.
            minimum: Minimum accepted bound.
            maximum: Maximum accepted bound.

        Returns:
            Clamped numeric value.
        """

        return min(max(value, minimum), maximum)
