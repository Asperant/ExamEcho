"""Unit tests for deterministic reward computation behavior."""

from __future__ import annotations

import pytest

from src.services.reward_service import RewardService


def test_compute_reward_uses_weighted_formula() -> None:
    """Reward should match the documented weighted formula."""

    reward = RewardService.compute_reward(
        validation_score=0.80,
        confidence_score=0.50,
        mastery_delta=0.25,
    )
    assert reward == pytest.approx(0.60)


def test_compute_reward_clamps_to_unit_interval() -> None:
    """Reward should be clamped into [0.0, 1.0]."""

    high_reward = RewardService.compute_reward(
        validation_score=3.0,
        confidence_score=2.0,
        mastery_delta=1.0,
    )
    low_reward = RewardService.compute_reward(
        validation_score=-2.0,
        confidence_score=-1.5,
        mastery_delta=-3.0,
    )

    assert high_reward == 1.0
    assert low_reward == 0.0


def test_compute_reward_invalid_like_inputs_stay_low() -> None:
    """Low validation/confidence inputs should produce low reward."""

    reward = RewardService.compute_reward(
        validation_score=0.10,
        confidence_score=0.10,
        mastery_delta=0.0,
    )
    assert reward == pytest.approx(0.08)
    assert reward < 0.20
