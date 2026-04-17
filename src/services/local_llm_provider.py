"""Local-first LLM provider implementation using Ollama-compatible HTTP APIs."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from typing import cast

import httpx

from pydantic import ValidationError

from src.core.llm_interface import BaseLLMProvider, ProviderCapabilities, T
from src.utils import parse_json_object_defensive

LOGGER = logging.getLogger(__name__)
_RAW_RESPONSE_PREVIEW_LIMIT = 2000
_MAX_GENERATION_ATTEMPTS = 3
_FALLBACK_PROMPT_HEADER = (
    "Return ONLY one valid JSON object. "
    "Do not include markdown, explanations, or trailing text."
)
_FALLBACK_SYSTEM_SUFFIX = (
    "You must answer with strict JSON only and nothing else."
)


class LocalLLMProvider(BaseLLMProvider):
    """Local HTTP-backed implementation of `BaseLLMProvider`.

    This provider targets Ollama-compatible endpoints and enforces structured
    output by parsing model text as JSON and validating against the requested
    Pydantic model.
    """

    @property
    def capabilities(self) -> ProviderCapabilities:
        """Return local-provider capability metadata."""

        return ProviderCapabilities(structured_json=True, streaming=False)

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float = 600.0,
        max_attempts: int = _MAX_GENERATION_ATTEMPTS,
    ) -> None:
        """Initialize provider configuration.

        Args:
            base_url: Base URL of the local LLM server.
            model: Local model identifier.
            timeout_seconds: HTTP timeout in seconds.
            max_attempts: Maximum per-call retry attempts at provider layer.
        """

        normalized_base_url = base_url.strip().rstrip("/")
        normalized_model = model.strip()
        if not normalized_base_url:
            raise ValueError("base_url must not be empty.")
        if not normalized_model:
            raise ValueError("model must not be empty.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than 0.")
        if max_attempts <= 0:
            raise ValueError("max_attempts must be greater than 0.")

        self._base_url = normalized_base_url
        self._model = normalized_model
        self._timeout_seconds = timeout_seconds
        self._max_generation_attempts = max_attempts
        self._last_raw_response_text: str | None = None
        self._client = httpx.AsyncClient(timeout=self._timeout_seconds)

    async def aclose(self) -> None:
        """Close underlying async HTTP client resources."""

        await self._client.aclose()

    async def generate_structured_output(
        self,
        prompt: str,
        system_instruction: str | None,
        response_model: type[T],
    ) -> T:
        """Generate validated structured output from local model response.

        Args:
            prompt: User prompt text.
            system_instruction: Optional system instruction.
            response_model: Target Pydantic model class.

        Returns:
            Validated structured output instance.

        Raises:
            RuntimeError: If the local endpoint cannot be reached.
            ValueError: If response text cannot be parsed or validated.
        """

        endpoint = self._build_endpoint("/api/generate")
        fallback_mode = False
        last_error: RuntimeError | ValueError | None = None

        for attempt in range(1, self._max_generation_attempts + 1):
            retry_reason = "unknown"
            effective_prompt = self._build_effective_prompt(
                prompt=prompt,
                fallback_mode=fallback_mode,
            )
            effective_system_instruction = self._build_effective_system_instruction(
                system_instruction=system_instruction,
                fallback_mode=fallback_mode,
            )
            payload = self._build_payload(
                prompt=effective_prompt,
                system_instruction=effective_system_instruction,
            )

            try:
                LOGGER.info(
                    (
                        "Sending local LLM request. model='%s' endpoint='%s' "
                        "attempt=%s/%s fallback_mode=%s timeout_seconds=%.1f"
                    ),
                    self._model,
                    endpoint,
                    attempt,
                    self._max_generation_attempts,
                    fallback_mode,
                    self._timeout_seconds,
                )
                post_result = self._post_json(
                    endpoint=endpoint,
                    payload=payload,
                )
                if inspect.isawaitable(post_result):
                    response_payload = await post_result
                else:
                    response_payload = post_result
                parsed_json, parse_was_repaired = self._parse_response_payload(
                    response_payload=response_payload,
                    response_model_name=response_model.__name__,
                )
                if parse_was_repaired:
                    LOGGER.warning(
                        (
                            "Local LLM JSON auto-repair applied. model='%s' "
                            "response_model='%s' attempt=%s/%s fallback_mode=%s"
                        ),
                        self._model,
                        response_model.__name__,
                        attempt,
                        self._max_generation_attempts,
                        fallback_mode,
                    )

                model_instance = response_model.model_validate(parsed_json)
                return cast(T, model_instance)
            except ValidationError as exc:
                retry_reason = "structured_validation_error"
                last_error = ValueError(
                    f"Local LLM response could not be validated as '{response_model.__name__}'."
                )
                LOGGER.exception(
                    (
                        "Local LLM structured validation failed. model='%s' base_url='%s' "
                        "response_model='%s' attempt=%s/%s fallback_mode=%s validation_error='%s'"
                    ),
                    self._model,
                    self._base_url,
                    response_model.__name__,
                    attempt,
                    self._max_generation_attempts,
                    fallback_mode,
                    str(exc),
                )
            except TimeoutError as exc:
                retry_reason = "provider_timeout"
                last_error = RuntimeError(
                    f"Local LLM request timed out after {self._timeout_seconds:.1f}s."
                )
                LOGGER.exception(
                    (
                        "Local LLM call timed out. model='%s' base_url='%s' response_model='%s' "
                        "attempt=%s/%s fallback_mode=%s timeout_seconds=%.1f"
                    ),
                    self._model,
                    self._base_url,
                    response_model.__name__,
                    attempt,
                    self._max_generation_attempts,
                    fallback_mode,
                    self._timeout_seconds,
                )
            except (RuntimeError, ValueError) as exc:
                last_error = exc
                retry_reason = type(exc).__name__
                LOGGER.exception(
                    (
                        "Local LLM call failed. model='%s' base_url='%s' response_model='%s' "
                        "attempt=%s/%s fallback_mode=%s error_type='%s' error='%s'"
                    ),
                    self._model,
                    self._base_url,
                    response_model.__name__,
                    attempt,
                    self._max_generation_attempts,
                    fallback_mode,
                    type(exc).__name__,
                    str(exc),
                )
                if self._is_json_parse_error(exc) and not fallback_mode:
                    fallback_mode = True
                    LOGGER.warning(
                        (
                            "Switching to fallback simplified prompt after JSON parse failure. "
                            "model='%s' response_model='%s' attempt=%s/%s"
                        ),
                        self._model,
                        response_model.__name__,
                        attempt,
                        self._max_generation_attempts,
                    )
            if attempt < self._max_generation_attempts:
                backoff_seconds = float(2 ** (attempt - 1))
                LOGGER.warning(
                    (
                        "Local LLM retry decision: decision='retry' reason='%s' "
                        "model='%s' attempt=%s/%s backoff_seconds=%.1f timeout_seconds=%.1f"
                    ),
                    retry_reason,
                    self._model,
                    attempt,
                    self._max_generation_attempts,
                    backoff_seconds,
                    self._timeout_seconds,
                )
                await asyncio.sleep(backoff_seconds)
            else:
                LOGGER.warning(
                    (
                        "Local LLM retry decision: decision='stop' reason='%s' "
                        "model='%s' attempt=%s/%s timeout_seconds=%.1f"
                    ),
                    retry_reason,
                    self._model,
                    attempt,
                    self._max_generation_attempts,
                    self._timeout_seconds,
                )

        if last_error is None:
            raise RuntimeError("Local LLM call failed without a captured exception.")
        raise type(last_error)(str(last_error)) from last_error

    def _parse_response_payload(
        self,
        response_payload: dict[str, object],
        response_model_name: str,
    ) -> tuple[dict[str, object], bool]:
        """Extract, sanitize, and parse JSON response payload with auto-repair.

        Args:
            response_payload: Raw decoded endpoint payload.
            response_model_name: Response model name for diagnostics.

        Returns:
            Tuple of parsed JSON object and repair flag.
        """

        response_text = self._extract_response_text(response_payload)
        self._last_raw_response_text = response_text
        LOGGER.debug(
            (
                "Local LLM raw response captured. model='%s' base_url='%s' "
                "response_model='%s' raw_response_preview='%s'"
            ),
            self._model,
            self._base_url,
            response_model_name,
            self._preview_text(response_text),
        )

        try:
            parsed_json, parse_was_repaired = parse_json_object_defensive(response_text)
            return parsed_json, parse_was_repaired
        except ValueError as exc:
            LOGGER.warning(
                (
                    "Initial JSON parse failed. model='%s' response_model='%s' "
                    "raw_response_preview='%s' parse_error='%s'"
                ),
                self._model,
                response_model_name,
                self._preview_text(response_text),
                str(exc),
            )
            raise

    def _build_payload(
        self,
        prompt: str,
        system_instruction: str | None,
    ) -> dict[str, object]:
        """Build local generation request payload."""

        payload: dict[str, object] = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
        }
        if system_instruction is not None and system_instruction.strip():
            payload["system"] = system_instruction
        return payload

    @staticmethod
    def _build_effective_prompt(prompt: str, fallback_mode: bool) -> str:
        """Build standard or simplified fallback prompt."""

        if not fallback_mode:
            return prompt
        return f"{_FALLBACK_PROMPT_HEADER}\n\n{prompt.strip()}"

    @staticmethod
    def _build_effective_system_instruction(
        system_instruction: str | None,
        fallback_mode: bool,
    ) -> str | None:
        """Build effective system instruction, appending strict fallback rule."""

        normalized_system = (system_instruction or "").strip()
        if not fallback_mode:
            return normalized_system if normalized_system else None
        if not normalized_system:
            return _FALLBACK_SYSTEM_SUFFIX
        return f"{normalized_system}\n\n{_FALLBACK_SYSTEM_SUFFIX}"

    @staticmethod
    def _is_json_parse_error(exc: RuntimeError | ValueError) -> bool:
        """Return whether an exception corresponds to JSON parse failures."""

        if not isinstance(exc, ValueError):
            return False
        return "json" in str(exc).lower()

    def _build_endpoint(self, path: str) -> str:
        """Build a full endpoint URL.

        Args:
            path: Relative API path.

        Returns:
            Full endpoint URL.
        """

        return f"{self._base_url}{path}"

    async def _post_json(self, endpoint: str, payload: dict[str, object]) -> dict[str, object]:
        """Post JSON payload to local endpoint and decode JSON response.

        Args:
            endpoint: Full endpoint URL.
            payload: Request payload.

        Returns:
            Parsed response dictionary.

        Raises:
            RuntimeError: If HTTP request fails or response body is invalid.
        """

        try:
            response = await self._client.post(endpoint, json=payload)
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            LOGGER.warning(
                "Local LLM request timed out. endpoint='%s' timeout_seconds=%.1f",
                endpoint,
                self._timeout_seconds,
            )
            raise RuntimeError(
                f"Local LLM request timed out after {self._timeout_seconds:.1f}s at '{endpoint}'."
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = self._safe_http_error_detail(exc.response)
            LOGGER.exception(
                "Local LLM endpoint returned HTTP error %s.",
                exc.response.status_code,
            )
            raise RuntimeError(
                (
                    "Local LLM endpoint error "
                    f"(status={exc.response.status_code}). {detail}"
                ).strip()
            ) from exc
        except httpx.RequestError as exc:
            LOGGER.exception("Failed to connect to local LLM endpoint '%s'.", endpoint)
            raise RuntimeError(
                f"Failed to connect to local LLM endpoint '{endpoint}'."
            ) from exc

        try:
            decoded = response.json()
        except ValueError as exc:
            LOGGER.exception("Local LLM endpoint returned non-JSON payload.")
            raise RuntimeError("Local LLM endpoint returned non-JSON response body.") from exc

        if not isinstance(decoded, dict):
            raise RuntimeError("Local LLM endpoint returned unexpected response shape.")

        return decoded

    @staticmethod
    def _safe_http_error_detail(response: httpx.Response) -> str:
        """Extract a safe textual HTTP error detail.

        Args:
            response: HTTP response instance.

        Returns:
            Decoded response body when available, otherwise empty string.
        """

        try:
            payload = response.text.strip()
        except Exception:  # noqa: BLE001
            return ""
        return payload

    @staticmethod
    def _extract_response_text(response_payload: dict[str, object]) -> str:
        """Extract model response text from Ollama-compatible payload.

        Args:
            response_payload: Parsed JSON payload from local endpoint.

        Returns:
            Raw response text that should contain JSON.

        Raises:
            ValueError: If text payload cannot be found.
        """

        response_text = response_payload.get("response")
        if isinstance(response_text, str) and response_text.strip():
            return response_text.strip()

        message_block = response_payload.get("message")
        if isinstance(message_block, dict):
            message_text = message_block.get("content")
            if isinstance(message_text, str) and message_text.strip():
                return message_text.strip()

        raise ValueError("Local LLM response does not include a usable text payload.")

    @staticmethod
    def _preview_text(text: str) -> str:
        """Return safe preview text for logs.

        Args:
            text: Raw text value.

        Returns:
            Log-safe preview with maximum length constraint.
        """

        normalized = text.strip()
        if len(normalized) <= _RAW_RESPONSE_PREVIEW_LIMIT:
            return normalized
        return normalized[:_RAW_RESPONSE_PREVIEW_LIMIT]

    @property
    def last_raw_response_text(self) -> str | None:
        """Return the last raw response text produced by the local model.

        Returns:
            Last raw response text, or `None` if no call has been made yet.
        """

        return self._last_raw_response_text

    @property
    def timeout_seconds(self) -> float:
        """Return configured HTTP timeout for provider calls."""

        return self._timeout_seconds

    @property
    def max_generation_attempts(self) -> int:
        """Return configured provider-level max attempts for one LLM call."""

        return self._max_generation_attempts
