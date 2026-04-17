"""Execution orchestrator for LLM calls with retry and backoff handling."""

from __future__ import annotations

import asyncio
import logging
import os
import re
from typing import TypeVar

from pydantic import BaseModel

from src.core.exceptions import SemanticValidationError
from src.core.llm_interface import BaseLLMProvider
from src.observability import get_observability_metrics

LOGGER = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)
_RETRY_AFTER_SECONDS_RE = re.compile(r"retry_after_seconds\s*=\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_TRY_AGAIN_IN_SECONDS_RE = re.compile(r"try again in\s*([0-9]+(?:\.[0-9]+)?)\s*s", re.IGNORECASE)


class LLMOrchestrator:
    """Resilient orchestrator for structured LLM calls.

    This class centralizes retry policies, exponential backoff behavior, and
    normalized failure reporting for service-level LLM interactions.
    """

    def __init__(self, llm_provider: BaseLLMProvider, max_retries: int = 0) -> None:
        """Initialize orchestrator configuration.

        Args:
            llm_provider: Concrete provider implementing structured generation.
            max_retries: Maximum retry count after the initial attempt.
        """

        self._llm_provider = llm_provider
        self._max_retries = max(0, int(max_retries))

    def get_provider_timeout_diagnostics(self) -> dict[str, float | int | None]:
        """Return best-effort timeout/retry diagnostics from provider settings."""

        timeout_seconds = self._coerce_positive_float(
            getattr(self._llm_provider, "timeout_seconds", None)
        )
        max_attempts = self._coerce_positive_int(
            getattr(self._llm_provider, "max_generation_attempts", None)
        )
        provider_budget_seconds: float | None = None
        if timeout_seconds is not None and max_attempts is not None:
            provider_budget_seconds = (
                timeout_seconds * max_attempts
                + self._provider_backoff_budget_seconds(max_attempts=max_attempts)
            )
        return {
            "provider_timeout_seconds": timeout_seconds,
            "provider_max_attempts": max_attempts,
            "provider_budget_seconds": provider_budget_seconds,
        }

    def get_last_raw_response_text(self) -> str | None:
        """Return last raw provider response text when available.

        Returns:
            Raw provider response text if exposed by provider, else `None`.
        """

        raw_value = getattr(self._llm_provider, "last_raw_response_text", None)
        if isinstance(raw_value, str):
            return raw_value
        return None

    async def call(
        self,
        prompt: str,
        system_instruction: str | None,
        response_model: type[T],
        fallback_model: str | None = None,
        timeout_seconds: float | None = None,
        call_purpose: str | None = None,
    ) -> T:
        """Execute a structured LLM call with retry and backoff.

        Retry policy:
        - Retries only for `RuntimeError` and `ValueError`.
        - Uses exponential backoff delays: 1s, 2s, 4s.
        - Stops after initial attempt + `max_retries`.

        Args:
            prompt: User-level prompt string.
            system_instruction: Optional system-level instruction.
            response_model: Target Pydantic model expected from the provider.
            fallback_model: Reserved fallback model identifier for future use.

        Returns:
            Parsed response model instance.

        Raises:
            RuntimeError: If retryable failures persist beyond retry budget.
            ValueError: If provider repeatedly returns invalid structured data.
        """

        total_attempts = self._max_retries + 1
        last_error: RuntimeError | ValueError | SemanticValidationError | None = None
        observability_metrics = get_observability_metrics()
        call_purpose_label = self._resolve_call_purpose_label(
            call_purpose=call_purpose,
            response_model=response_model,
        )
        provider_timeout_diagnostics = self.get_provider_timeout_diagnostics()
        effective_timeout = self._resolve_effective_timeout_seconds(
            requested_timeout_seconds=timeout_seconds,
            provider_timeout_diagnostics=provider_timeout_diagnostics,
            call_purpose_label=call_purpose_label,
        )

        if fallback_model is not None:
            LOGGER.debug("Fallback model parameter is reserved for future use: %s", fallback_model)

        for attempt in range(1, total_attempts + 1):
            LOGGER.info(
                (
                    "LLM call dispatch. call_purpose='%s' response_model='%s' "
                    "attempt=%s/%s effective_timeout_seconds=%s provider_timeout_seconds=%s "
                    "provider_max_attempts=%s provider_budget_seconds=%s"
                ),
                call_purpose_label,
                response_model.__name__,
                attempt,
                total_attempts,
                (
                    f"{effective_timeout:.1f}"
                    if effective_timeout is not None
                    else "disabled"
                ),
                provider_timeout_diagnostics["provider_timeout_seconds"],
                provider_timeout_diagnostics["provider_max_attempts"],
                provider_timeout_diagnostics["provider_budget_seconds"],
            )
            try:
                provider_call = self._llm_provider.generate_structured_output(
                    prompt=prompt,
                    system_instruction=system_instruction,
                    response_model=response_model,
                )
                if effective_timeout is not None and effective_timeout > 0:
                    result = await asyncio.wait_for(provider_call, timeout=effective_timeout)
                else:
                    result = await provider_call
                observability_metrics.record_llm_call(success=True)
                return result
            except asyncio.TimeoutError as exc:
                last_error = RuntimeError(
                    f"LLM orchestrator call timed out after {effective_timeout:.1f}s."
                )
                LOGGER.warning(
                    (
                        "LLM call attempt %s/%s timed out at orchestrator layer. "
                        "call_purpose='%s' timeout_seconds=%.1f retry_decision='stop_timeout'"
                    ),
                    attempt,
                    total_attempts,
                    call_purpose_label,
                    effective_timeout,
                )
                break
            except SemanticValidationError as exc:
                last_error = exc
                LOGGER.warning(
                    (
                        "LLM call attempt %s/%s failed with SemanticValidationError. "
                        "call_purpose='%s' retry_decision='stop_semantic_validation'"
                    ),
                    attempt,
                    total_attempts,
                    call_purpose_label,
                )
                break
            except (RuntimeError, ValueError) as exc:
                last_error = exc
                if isinstance(exc, RuntimeError) and self._is_timeout_runtime_error(exc):
                    LOGGER.warning(
                        (
                            "LLM call attempt %s/%s failed with timeout-like RuntimeError. "
                            "call_purpose='%s' retry_decision='stop_timeout_runtime_error'"
                        ),
                        attempt,
                        total_attempts,
                        call_purpose_label,
                    )
                    break
                if attempt >= total_attempts:
                    LOGGER.warning(
                        (
                            "LLM call attempt %s/%s failed with %s. "
                            "call_purpose='%s' retry_decision='stop_max_attempts'"
                        ),
                        attempt,
                        total_attempts,
                        type(exc).__name__,
                        call_purpose_label,
                    )
                    break

                backoff_seconds = self._resolve_backoff_seconds(exc=exc, attempt=attempt)
                LOGGER.warning(
                    (
                        "LLM call attempt %s/%s failed with %s. "
                        "call_purpose='%s' retry_decision='retry' backoff_seconds=%s"
                    ),
                    attempt,
                    total_attempts,
                    type(exc).__name__,
                    call_purpose_label,
                    backoff_seconds,
                )
                await asyncio.sleep(backoff_seconds)

        if last_error is None:
            raise RuntimeError("LLM orchestration failed without a captured exception.")

        error_name = type(last_error).__name__
        message = (
            "LLM orchestration failed after "
            f"{total_attempts} attempts. Last error type: {error_name}. "
            f"Last error: {last_error}"
        )
        observability_metrics.record_llm_call(success=False)
        if isinstance(last_error, SemanticValidationError):
            raise SemanticValidationError(message) from last_error
        if isinstance(last_error, ValueError):
            raise ValueError(message) from last_error
        raise RuntimeError(message) from last_error

    @staticmethod
    def _resolve_default_timeout_seconds() -> float | None:
        """Resolve optional per-call orchestrator timeout budget.

        `0` or negative values disable orchestrator-layer timeout.
        """

        raw_value = os.getenv("LLM_ORCHESTRATOR_CALL_TIMEOUT_SECONDS", "540").strip()
        try:
            parsed = float(raw_value)
        except ValueError:
            LOGGER.warning(
                "Invalid LLM_ORCHESTRATOR_CALL_TIMEOUT_SECONDS='%s'. Falling back to 540.0s.",
                raw_value,
            )
            return 540.0
        if parsed <= 0:
            return None
        return parsed

    def _resolve_effective_timeout_seconds(
        self,
        requested_timeout_seconds: float | None,
        provider_timeout_diagnostics: dict[str, float | int | None],
        call_purpose_label: str,
    ) -> float | None:
        """Resolve effective orchestrator timeout with provider-aware defaults."""

        if requested_timeout_seconds is not None:
            return requested_timeout_seconds

        default_timeout = self._resolve_default_timeout_seconds()
        provider_budget_seconds = self._coerce_positive_float(
            provider_timeout_diagnostics.get("provider_budget_seconds")
        )
        if (
            default_timeout is not None
            and provider_budget_seconds is not None
            and default_timeout < provider_budget_seconds
        ):
            LOGGER.warning(
                (
                    "Orchestrator default timeout is lower than provider retry budget. "
                    "call_purpose='%s' default_timeout_seconds=%.1f "
                    "provider_budget_seconds=%.1f. Elevating effective timeout."
                ),
                call_purpose_label,
                default_timeout,
                provider_budget_seconds,
            )
            return provider_budget_seconds
        return default_timeout

    @staticmethod
    def _resolve_call_purpose_label(
        call_purpose: str | None,
        response_model: type[T],
    ) -> str:
        """Resolve stable call-purpose label for diagnostics."""

        if call_purpose is not None and call_purpose.strip():
            return " ".join(call_purpose.strip().split())

        normalized_model_name = response_model.__name__.strip().lower()
        if "validation" in normalized_model_name:
            return "validation"
        if "blueprint" in normalized_model_name:
            return "blueprint_generation"
        if "question" in normalized_model_name:
            return "generation"
        return "unspecified"

    @staticmethod
    def _provider_backoff_budget_seconds(max_attempts: int) -> float:
        """Estimate provider-layer exponential backoff budget."""

        if max_attempts <= 1:
            return 0.0
        return float((2 ** (max_attempts - 1)) - 1)

    @staticmethod
    def _coerce_positive_float(value: object) -> float | None:
        """Coerce value to positive float when possible."""

        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            parsed = float(value)
            if parsed > 0:
                return parsed
        return None

    @staticmethod
    def _coerce_positive_int(value: object) -> int | None:
        """Coerce value to positive int when possible."""

        if isinstance(value, bool):
            return None
        if isinstance(value, int) and value > 0:
            return value
        if isinstance(value, float) and value.is_integer() and int(value) > 0:
            return int(value)
        return None

    @staticmethod
    def _is_timeout_runtime_error(exc: RuntimeError) -> bool:
        """Return whether runtime error message indicates request timeout."""

        normalized = str(exc).lower()
        return "timed out" in normalized or "timeout" in normalized

    @classmethod
    def _is_rate_limit_runtime_error(cls, exc: RuntimeError) -> bool:
        """Return whether runtime error message indicates provider-side rate limit."""

        normalized = str(exc).lower()
        return "status=429" in normalized or "rate limit" in normalized

    @classmethod
    def _extract_retry_after_seconds(cls, exc: RuntimeError) -> float | None:
        """Extract retry-after duration from provider/runtime error text."""

        message = str(exc)
        for pattern in (_RETRY_AFTER_SECONDS_RE, _TRY_AGAIN_IN_SECONDS_RE):
            match = pattern.search(message)
            if match is None:
                continue
            try:
                parsed = float(match.group(1))
            except (TypeError, ValueError):
                continue
            if parsed > 0:
                return parsed
        return None

    @classmethod
    def _resolve_backoff_seconds(cls, exc: RuntimeError | ValueError, attempt: int) -> float:
        """Resolve retry backoff with adaptive handling for 429-style errors."""

        base_backoff_seconds = float(2 ** (attempt - 1))
        if isinstance(exc, RuntimeError):
            if cls._is_rate_limit_runtime_error(exc):
                retry_after_seconds = cls._extract_retry_after_seconds(exc)
                if retry_after_seconds is not None:
                    return max(base_backoff_seconds, retry_after_seconds)
                return max(base_backoff_seconds, 5.0)
        return base_backoff_seconds
