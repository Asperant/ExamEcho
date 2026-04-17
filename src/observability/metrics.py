"""In-memory observability metrics for request and LLM runtime monitoring."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock


@dataclass(frozen=True, slots=True)
class MetricsSnapshot:
    """Immutable snapshot of in-memory observability counters."""

    request_count: int
    success_rate: float
    llm_failure_rate: float
    average_reward: float


class ObservabilityMetrics:
    """Thread-safe in-memory metrics accumulator."""

    def __init__(self) -> None:
        """Initialize zeroed counters."""

        self._request_count = 0
        self._request_success_count = 0
        self._llm_call_count = 0
        self._llm_failure_count = 0
        self._reward_count = 0
        self._reward_total = 0.0
        self._lock = Lock()

    def record_request(self, success: bool) -> None:
        """Record one handled request with success/failure status."""

        with self._lock:
            self._request_count += 1
            if success:
                self._request_success_count += 1

    def record_llm_call(self, success: bool) -> None:
        """Record one LLM orchestration call and whether it failed."""

        with self._lock:
            self._llm_call_count += 1
            if not success:
                self._llm_failure_count += 1

    def record_reward(self, reward: float) -> None:
        """Record one reward value for average-reward computation."""

        with self._lock:
            self._reward_count += 1
            self._reward_total += float(reward)

    def snapshot(self) -> MetricsSnapshot:
        """Return immutable point-in-time metric values."""

        with self._lock:
            success_rate = (
                self._request_success_count / self._request_count
                if self._request_count > 0
                else 0.0
            )
            llm_failure_rate = (
                self._llm_failure_count / self._llm_call_count
                if self._llm_call_count > 0
                else 0.0
            )
            average_reward = (
                self._reward_total / self._reward_count
                if self._reward_count > 0
                else 0.0
            )
            return MetricsSnapshot(
                request_count=self._request_count,
                success_rate=success_rate,
                llm_failure_rate=llm_failure_rate,
                average_reward=average_reward,
            )

    def reset(self) -> None:
        """Reset all in-memory counters (useful for tests)."""

        with self._lock:
            self._request_count = 0
            self._request_success_count = 0
            self._llm_call_count = 0
            self._llm_failure_count = 0
            self._reward_count = 0
            self._reward_total = 0.0


_METRICS = ObservabilityMetrics()


def get_observability_metrics() -> ObservabilityMetrics:
    """Return shared in-memory observability metrics singleton."""

    return _METRICS
