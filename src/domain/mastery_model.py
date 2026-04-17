"""Domain-level mastery calculations isolated from orchestration services."""

from __future__ import annotations

import math


class MasteryModel:
    """Pure mastery-model calculations."""

    @staticmethod
    def temporal_mastery(
        latest_mastery: float,
        recency_days: int,
        decay_lambda: float = 0.05,
    ) -> float:
        """Apply forgetting-curve decay to latest mastery signal."""

        recency = max(0, recency_days)
        mastery = latest_mastery * math.exp(-decay_lambda * recency)
        return min(max(mastery, 0.0), 1.0)

