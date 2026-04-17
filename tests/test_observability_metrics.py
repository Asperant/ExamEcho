"""Unit tests for in-memory observability metrics."""

from __future__ import annotations

import asyncio

from pydantic import BaseModel

from src.core.llm_interface import BaseLLMProvider, ProviderCapabilities
from src.observability import get_observability_metrics
from src.orchestration.llm_orchestrator import LLMOrchestrator


class _SimpleResponse(BaseModel):
    value: int


class _SuccessfulProvider(BaseLLMProvider):
    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(structured_json=True, streaming=False)

    async def generate_structured_output(  # type: ignore[override]
        self,
        prompt: str,
        system_instruction: str | None,
        response_model: type[_SimpleResponse],
    ) -> _SimpleResponse:
        _ = prompt
        _ = system_instruction
        return response_model(value=1)


class _FailingProvider(BaseLLMProvider):
    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(structured_json=True, streaming=False)

    async def generate_structured_output(  # type: ignore[override]
        self,
        prompt: str,
        system_instruction: str | None,
        response_model: type[_SimpleResponse],
    ) -> _SimpleResponse:
        _ = prompt
        _ = system_instruction
        _ = response_model
        raise RuntimeError("provider failure")


def test_observability_metrics_snapshot_rates() -> None:
    """Snapshot should compute requested rates from in-memory counters."""

    metrics = get_observability_metrics()
    metrics.reset()

    metrics.record_request(success=True)
    metrics.record_request(success=False)
    metrics.record_llm_call(success=True)
    metrics.record_llm_call(success=False)
    metrics.record_reward(0.8)
    metrics.record_reward(0.2)
    snapshot = metrics.snapshot()

    assert snapshot.request_count == 2
    assert snapshot.success_rate == 0.5
    assert snapshot.llm_failure_rate == 0.5
    assert snapshot.average_reward == 0.5


def test_llm_orchestrator_updates_llm_failure_rate_metrics() -> None:
    """LLM orchestrator should push success/failure call metrics."""

    metrics = get_observability_metrics()
    metrics.reset()

    success_orchestrator = LLMOrchestrator(llm_provider=_SuccessfulProvider())
    success_result = asyncio.run(
        success_orchestrator.call(
            prompt="ok",
            system_instruction=None,
            response_model=_SimpleResponse,
        )
    )
    assert success_result.value == 1

    failing_orchestrator = LLMOrchestrator(llm_provider=_FailingProvider(), max_retries=0)
    try:
        asyncio.run(
            failing_orchestrator.call(
                prompt="fail",
                system_instruction=None,
                response_model=_SimpleResponse,
            )
        )
    except RuntimeError:
        pass
    else:
        raise AssertionError("Expected RuntimeError for failing provider.")

    snapshot = metrics.snapshot()
    assert snapshot.llm_failure_rate == 0.5
