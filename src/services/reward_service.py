"""Reward computation service for policy learning feedback."""

from __future__ import annotations


class RewardService:
    """Stateless service that computes normalized policy reward scores."""

    @staticmethod
    def compute_reward(
        validation_score: float,
        confidence_score: float,
        mastery_delta: float,
    ) -> float:
        """Compute reward from normalized validation, confidence, and mastery delta.

        Args:
            validation_score: Normalized validation score in [0, 1].
            confidence_score: Normalized confidence score in [0, 1].
            mastery_delta: Normalized mastery delta in [0, 1].

        Returns:
            Clamped reward score in [0, 1].
        """

        reward = (
            (0.5 * validation_score)
            + (0.3 * confidence_score)
            + (0.2 * mastery_delta)
        )
        return min(max(reward, 0.0), 1.0)
