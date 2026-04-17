"""Unit tests for Q-value policy update and stochastic action behavior."""

from __future__ import annotations

import pytest

from src.services.policy_engine import PolicyEngine, _Q_INITIAL_VALUE, _Q_LEARNING_RATE
from src.services.policy_state_repository import PolicyStateRepository


def _prime_last_action(repository: PolicyStateRepository, user_id: str, action: str) -> None:
    """Prime repository state with a last action."""

    state = repository.get_or_create(user_id=user_id)
    state.update_action(action=action, topic="algorithms", difficulty=5)
    repository.update(state)


def test_update_policy_applies_q_value_incremental_update() -> None:
    """Q-value should move toward the reward signal using Q_new = Q_old + alpha*(reward - Q_old)."""

    repository = PolicyStateRepository()
    engine = PolicyEngine(repository=repository)
    user_id = "user-q-update"
    _prime_last_action(repository=repository, user_id=user_id, action="repeat_topic")

    # High reward should increase Q-value toward 0.90
    engine.update_policy(user_id=user_id, reward=0.90)
    q_values = engine.get_q_values(user_id=user_id)
    expected_after_high = _Q_INITIAL_VALUE + _Q_LEARNING_RATE * (0.90 - _Q_INITIAL_VALUE)
    assert q_values["repeat_topic"] == pytest.approx(expected_after_high)

    # Low reward should decrease Q-value toward 0.10
    engine.update_policy(user_id=user_id, reward=0.10)
    q_values_after = engine.get_q_values(user_id=user_id)
    expected_after_low = expected_after_high + _Q_LEARNING_RATE * (0.10 - expected_after_high)
    assert q_values_after["repeat_topic"] == pytest.approx(expected_after_low)


def test_q_values_converge_toward_reward() -> None:
    """Repeated same-reward updates should converge Q-value toward that reward."""

    repository = PolicyStateRepository()
    engine = PolicyEngine(repository=repository)
    user_id = "user-converge"
    _prime_last_action(repository=repository, user_id=user_id, action="increase_difficulty")

    target_reward = 0.80
    for _ in range(200):
        engine.update_policy(user_id=user_id, reward=target_reward)

    q_values = engine.get_q_values(user_id=user_id)
    assert q_values["increase_difficulty"] == pytest.approx(target_reward, abs=0.01)


def test_q_values_stay_bounded() -> None:
    """Q-values should never leave [0, 1] range under extreme reward sequences."""

    repository = PolicyStateRepository()
    engine = PolicyEngine(repository=repository)
    user_id = "user-bounded"
    _prime_last_action(repository=repository, user_id=user_id, action="change_topic")

    for _ in range(500):
        engine.update_policy(user_id=user_id, reward=1.0)

    q_values = engine.get_q_values(user_id=user_id)
    assert 0.0 <= q_values["change_topic"] <= 1.0

    for _ in range(500):
        engine.update_policy(user_id=user_id, reward=0.0)

    q_values_after = engine.get_q_values(user_id=user_id)
    assert 0.0 <= q_values_after["change_topic"] <= 1.0


def test_untouched_actions_keep_initial_q_value() -> None:
    """Actions that haven't been selected should retain Q_INITIAL_VALUE."""

    repository = PolicyStateRepository()
    engine = PolicyEngine(repository=repository)
    user_id = "user-initial"
    _prime_last_action(repository=repository, user_id=user_id, action="repeat_topic")

    engine.update_policy(user_id=user_id, reward=0.90)

    q_values = engine.get_q_values(user_id=user_id)
    assert q_values["increase_difficulty"] == pytest.approx(_Q_INITIAL_VALUE)
    assert q_values["decrease_difficulty"] == pytest.approx(_Q_INITIAL_VALUE)
    assert q_values["change_topic"] == pytest.approx(_Q_INITIAL_VALUE)
    assert q_values["repeat_topic"] != pytest.approx(_Q_INITIAL_VALUE)


def test_score_candidate_returns_valid_structure() -> None:
    """score_candidate should return a valid 4-tuple with expected types."""

    repository = PolicyStateRepository()
    engine = PolicyEngine(repository=repository)

    result = engine.score_candidate(
        user_id="det-user",
        topic_mastery=0.4,
        velocity=0.1,
        confidence=0.5,
        recency=12,
        attempt_count=4,
    )

    assert isinstance(result, tuple)
    assert len(result) == 4
    assert isinstance(result[0], float)
    assert isinstance(result[1], str)
    assert isinstance(result[2], dict)
    assert isinstance(result[3], dict)
    assert result[0] > 0.0
