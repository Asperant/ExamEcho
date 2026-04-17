"""Unit tests for production-safe local LLM provider behavior."""

from __future__ import annotations

import asyncio

import pytest
from pydantic import BaseModel

import src.services.local_llm_provider as local_provider_module
from src.services.local_llm_provider import LocalLLMProvider


class _SimpleResponse(BaseModel):
    """Minimal response schema for provider tests."""

    value: int


class _LocalLLMProviderStub(LocalLLMProvider):
    """Stub provider that serves scripted endpoint outcomes."""

    def __init__(self, scripted_outcomes: list[dict[str, object] | Exception]) -> None:
        super().__init__(base_url="http://localhost:11434", model="stub-model")
        self._scripted_outcomes = list(scripted_outcomes)
        self.calls = 0
        self.captured_payloads: list[dict[str, object]] = []

    def _post_json(self, endpoint: str, payload: dict[str, object]) -> dict[str, object]:
        _ = endpoint
        self.calls += 1
        self.captured_payloads.append(payload)
        if not self._scripted_outcomes:
            raise RuntimeError("No scripted outcomes left.")
        outcome = self._scripted_outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture(autouse=True)
def _patch_to_thread(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Run provider thread-dispatch path deterministically in-process."""

    async def _direct_to_thread(func, /, *args, **kwargs):  # type: ignore[no-untyped-def]
        return func(*args, **kwargs)

    monkeypatch.setattr(local_provider_module.asyncio, "to_thread", _direct_to_thread)


def test_generate_structured_output_retries_and_succeeds() -> None:
    """Provider should retry transient failures and return validated output."""

    provider = _LocalLLMProviderStub(
        scripted_outcomes=[
            RuntimeError("temporary endpoint failure"),
            {"response": '{"value": 42}'},
        ]
    )

    result = asyncio.run(
        provider.generate_structured_output(
            prompt="Return value.",
            system_instruction=None,
            response_model=_SimpleResponse,
        )
    )

    assert result.value == 42
    assert provider.calls == 2


def test_generate_structured_output_auto_repairs_json() -> None:
    """Provider should repair JSON by removing trailing text and parsing object."""

    provider = _LocalLLMProviderStub(
        scripted_outcomes=[
            {"response": '```json\n{"value": 7}\n```\nextra trailing text'},
        ]
    )

    result = asyncio.run(
        provider.generate_structured_output(
            prompt="Return JSON.",
            system_instruction=None,
            response_model=_SimpleResponse,
        )
    )

    assert result.value == 7
    assert provider.calls == 1


def test_generate_structured_output_switches_to_fallback_prompt_after_parse_failure() -> None:
    """Provider should switch to simplified prompt when parse fails persistently."""

    provider = _LocalLLMProviderStub(
        scripted_outcomes=[
            {"response": "this is not json"},
            {"response": '{"value": 9}'},
        ]
    )

    result = asyncio.run(
        provider.generate_structured_output(
            prompt="Original complex prompt.",
            system_instruction="System policy.",
            response_model=_SimpleResponse,
        )
    )

    assert result.value == 9
    assert provider.calls == 2
    second_payload = provider.captured_payloads[1]
    second_prompt = second_payload.get("prompt")
    second_system = second_payload.get("system")
    assert isinstance(second_prompt, str)
    assert second_prompt.startswith("Return ONLY one valid JSON object.")
    assert isinstance(second_system, str)
    assert "strict JSON only" in second_system


def test_generate_structured_output_stops_after_three_attempts() -> None:
    """Provider should cap retries at three attempts and then fail."""

    provider = _LocalLLMProviderStub(
        scripted_outcomes=[
            RuntimeError("failure-1"),
            RuntimeError("failure-2"),
            RuntimeError("failure-3"),
            {"response": '{"value": 99}'},
        ]
    )

    with pytest.raises(RuntimeError):
        asyncio.run(
            provider.generate_structured_output(
                prompt="Return value.",
                system_instruction=None,
                response_model=_SimpleResponse,
            )
        )

    assert provider.calls == 3
