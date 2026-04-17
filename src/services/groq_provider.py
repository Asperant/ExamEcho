"""Groq-backed LLM provider using the OpenAI-compatible chat completions API."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import cast

import httpx
from pydantic import ValidationError

from src.core.llm_interface import BaseLLMProvider, ProviderCapabilities, T
from src.utils import parse_json_object_defensive

LOGGER = logging.getLogger(__name__)
_RAW_RESPONSE_PREVIEW_LIMIT = 2000
_DEFAULT_TIMEOUT_SECONDS = 120.0
_DEFAULT_MODEL_NAME = "llama3-8b-8192"
_GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
_TRY_AGAIN_SECONDS_RE = re.compile(r"try again in\s*([0-9]+(?:\.[0-9]+)?)\s*s", re.IGNORECASE)


class GroqProvider(BaseLLMProvider):
    """Groq API provider implementing the `BaseLLMProvider` contract."""

    @property
    def capabilities(self) -> ProviderCapabilities:
        """Return Groq provider capability metadata."""

        return ProviderCapabilities(structured_json=True, streaming=False)

    def __init__(self) -> None:
        """Initialize Groq provider from environment configuration."""

        api_key = os.getenv("GROQ_API_KEY", "").strip()
        model = os.getenv("GROQ_MODEL_NAME", _DEFAULT_MODEL_NAME).strip()
        timeout_value = os.getenv("GROQ_TIMEOUT_SECONDS", str(_DEFAULT_TIMEOUT_SECONDS)).strip()

        if not api_key:
            raise ValueError("GROQ_API_KEY is not set.")
        if not model:
            raise ValueError("GROQ_MODEL_NAME must not be empty.")

        try:
            timeout_seconds = float(timeout_value)
        except ValueError as exc:
            raise ValueError("GROQ_TIMEOUT_SECONDS must be a valid number.") from exc
        if timeout_seconds <= 0:
            raise ValueError("GROQ_TIMEOUT_SECONDS must be greater than zero.")

        self._api_key = api_key
        self._model = model
        self._timeout_seconds = timeout_seconds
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
        """Generate validated structured output from Groq response text."""

        messages: list[dict[str, str]] = []
        if system_instruction is not None and system_instruction.strip():
            messages.append({"role": "system", "content": system_instruction.strip()})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, object] = {
            "model": self._model,
            "messages": messages,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        try:
            response = await self._client.post(
                _GROQ_CHAT_COMPLETIONS_URL,
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            LOGGER.exception(
                "Groq request timed out. model='%s' timeout_seconds=%.1f",
                self._model,
                self._timeout_seconds,
            )
            raise RuntimeError(
                f"Groq request timed out after {self._timeout_seconds:.1f}s."
            ) from exc
        except httpx.HTTPStatusError as exc:
            body_preview = exc.response.text[:1000] if exc.response is not None else ""
            status_code = exc.response.status_code if exc.response is not None else "unknown"
            LOGGER.exception(
                "Groq endpoint returned HTTP %s. body_preview='%s'",
                status_code,
                body_preview,
            )
            retry_after_seconds = self._extract_retry_after_seconds_from_http_error(exc)
            retry_after_fragment = (
                f" retry_after_seconds={retry_after_seconds:.2f}"
                if retry_after_seconds is not None
                else ""
            )
            raise RuntimeError(
                (
                    f"Groq endpoint error (status={status_code}{retry_after_fragment}). "
                    f"{body_preview}"
                ).strip()
            ) from exc
        except httpx.HTTPError as exc:
            LOGGER.exception("Groq HTTP client error for model '%s'.", self._model)
            raise RuntimeError("Cannot reach Groq API endpoint.") from exc

        try:
            decoded = response.json()
        except json.JSONDecodeError as exc:
            LOGGER.exception("Groq returned a non-JSON response body.")
            raise RuntimeError("Groq returned non-JSON response body.") from exc

        response_text = self._extract_assistant_content(decoded)
        self._last_raw_response_text = response_text
        LOGGER.debug(
            "Groq raw response preview: '%s'",
            response_text[:_RAW_RESPONSE_PREVIEW_LIMIT],
        )

        try:
            parsed_json, parse_was_repaired = parse_json_object_defensive(response_text)
            if parse_was_repaired:
                LOGGER.warning(
                    "Groq JSON auto-repair applied. model='%s' response_model='%s'",
                    self._model,
                    response_model.__name__,
                )
            model_instance = response_model.model_validate(parsed_json)
        except ValidationError as exc:
            LOGGER.exception(
                "Pydantic validation failed for Groq response. model='%s' response_model='%s'",
                self._model,
                response_model.__name__,
            )
            raise ValueError(
                f"Groq response could not be validated as '{response_model.__name__}'."
            ) from exc
        except (TypeError, ValueError) as exc:
            LOGGER.exception(
                "Groq response parsing failed. model='%s' response_model='%s' error='%s'",
                self._model,
                response_model.__name__,
                str(exc),
            )
            raise ValueError(
                f"Groq response could not be parsed as valid JSON for '{response_model.__name__}'."
            ) from exc

        return cast(T, model_instance)

    @staticmethod
    def _extract_assistant_content(payload: object) -> str:
        """Extract assistant text content from OpenAI-compatible payload."""

        if not isinstance(payload, dict):
            raise ValueError("Groq returned unexpected response shape.")
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("Groq response does not include choices.")
        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise ValueError("Groq response choice payload is invalid.")
        message = first_choice.get("message")
        if not isinstance(message, dict):
            raise ValueError("Groq response message payload is invalid.")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Groq response does not include usable assistant content.")
        return content.strip()

    @property
    def last_raw_response_text(self) -> str | None:
        """Return last raw assistant content for diagnostics."""

        return self._last_raw_response_text

    @classmethod
    def _extract_retry_after_seconds_from_http_error(
        cls,
        exc: httpx.HTTPStatusError,
    ) -> float | None:
        """Extract provider-suggested retry duration from 429 response."""

        response = exc.response
        if response is None or response.status_code != 429:
            return None

        retry_after_header = response.headers.get("Retry-After")
        if retry_after_header is not None:
            try:
                retry_after_seconds = float(retry_after_header.strip())
            except ValueError:
                retry_after_seconds = None
            if retry_after_seconds is not None and retry_after_seconds > 0:
                return retry_after_seconds

        body_text = response.text
        match = _TRY_AGAIN_SECONDS_RE.search(body_text)
        if match is None:
            return None
        try:
            parsed_seconds = float(match.group(1))
        except (TypeError, ValueError):
            return None
        if parsed_seconds <= 0:
            return None
        return parsed_seconds
