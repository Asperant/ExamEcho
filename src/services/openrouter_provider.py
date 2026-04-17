"""OpenRouter-backed LLM provider using the OpenAI-compatible chat API."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from json import JSONDecodeError
from typing import cast
from urllib import error, request

from pydantic import ValidationError

from src.core.llm_interface import BaseLLMProvider, ProviderCapabilities, T
from src.utils import parse_json_object_defensive

LOGGER = logging.getLogger(__name__)
_RAW_RESPONSE_PREVIEW_LIMIT = 2000
_MAX_GENERATION_ATTEMPTS = 3
_STRICT_JSON_SYSTEM_SUFFIX = (
    "\n\nYou MUST return valid JSON only. "
    "Do not include explanations. "
    "Do not include markdown. "
    "Do not include text outside JSON."
)


class OpenRouterProvider(BaseLLMProvider):
    """OpenRouter API provider implementing ``BaseLLMProvider``.

    Uses the OpenAI-compatible ``/api/v1/chat/completions`` endpoint
    exposed by OpenRouter.
    """

    @property
    def capabilities(self) -> ProviderCapabilities:
        """Return OpenRouter provider capability metadata."""

        return ProviderCapabilities(structured_json=True, streaming=False)

    def __init__(
        self,
        api_key: str,
        model: str = "google/gemma-4-26b-a4b-it:free",
        timeout_seconds: float = 120.0,
        max_attempts: int = _MAX_GENERATION_ATTEMPTS,
        base_url: str = "https://openrouter.ai/api/v1",
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("OpenRouter API key must not be empty.")
        if not model or not model.strip():
            raise ValueError("model must not be empty.")

        self._api_key = api_key.strip()
        self._model = model.strip()
        self._timeout_seconds = max(timeout_seconds, 10.0)
        self._max_generation_attempts = max(max_attempts, 1)
        self._base_url = base_url.strip().rstrip("/")
        self._last_raw_response_text: str | None = None

    # ------------------------------------------------------------------
    # BaseLLMProvider contract
    # ------------------------------------------------------------------

    async def generate_structured_output(
        self,
        prompt: str,
        system_instruction: str | None,
        response_model: type[T],
    ) -> T:
        last_error: RuntimeError | ValueError | None = None

        for attempt in range(1, self._max_generation_attempts + 1):
            retry_reason = "unknown"

            system_text = (system_instruction or "").strip()
            system_text += _STRICT_JSON_SYSTEM_SUFFIX

            messages: list[dict[str, str]] = []
            if system_text:
                messages.append({"role": "system", "content": system_text})
            messages.append({"role": "user", "content": prompt})

            payload = {
                "model": self._model,
                "messages": messages,
                "temperature": 0.4,
                "max_tokens": 4096,
            }

            try:
                LOGGER.info(
                    "OpenRouter request: model='%s' attempt=%s/%s timeout=%.1fs response_model='%s'",
                    self._model,
                    attempt,
                    self._max_generation_attempts,
                    self._timeout_seconds,
                    response_model.__name__,
                )

                response_payload = await asyncio.to_thread(
                    self._post_chat_completion, payload
                )

                response_text = self._extract_assistant_content(response_payload)
                self._last_raw_response_text = response_text

                LOGGER.debug(
                    "OpenRouter raw response preview: '%s'",
                    response_text[:_RAW_RESPONSE_PREVIEW_LIMIT],
                )

                parsed_json, was_repaired = parse_json_object_defensive(response_text)
                if was_repaired:
                    LOGGER.warning(
                        "OpenRouter JSON auto-repair applied. model='%s' attempt=%s/%s",
                        self._model,
                        attempt,
                        self._max_generation_attempts,
                    )

                model_instance = response_model.model_validate(parsed_json)
                return cast(T, model_instance)

            except ValidationError as exc:
                retry_reason = "structured_validation_error"
                last_error = ValueError(
                    f"OpenRouter response could not be validated as '{response_model.__name__}'."
                )
                LOGGER.warning(
                    "OpenRouter validation failed: model='%s' attempt=%s/%s error='%s'",
                    self._model,
                    attempt,
                    self._max_generation_attempts,
                    str(exc)[:500],
                )
            except TimeoutError as exc:
                retry_reason = "timeout"
                last_error = RuntimeError(
                    f"OpenRouter request timed out after {self._timeout_seconds:.1f}s."
                )
                LOGGER.warning(
                    "OpenRouter timeout: model='%s' attempt=%s/%s",
                    self._model,
                    attempt,
                    self._max_generation_attempts,
                )
            except (RuntimeError, ValueError) as exc:
                last_error = exc
                retry_reason = type(exc).__name__
                LOGGER.warning(
                    "OpenRouter call failed: model='%s' attempt=%s/%s error='%s'",
                    self._model,
                    attempt,
                    self._max_generation_attempts,
                    str(exc)[:500],
                )

            if attempt < self._max_generation_attempts:
                backoff = float(2 ** (attempt - 1))
                LOGGER.info(
                    "OpenRouter retry: reason='%s' backoff=%.1fs attempt=%s/%s",
                    retry_reason,
                    backoff,
                    attempt,
                    self._max_generation_attempts,
                )
                await asyncio.sleep(backoff)

        if last_error is None:
            raise RuntimeError("OpenRouter call failed without a captured exception.")
        raise type(last_error)(str(last_error)) from last_error

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    def _post_chat_completion(self, payload: dict) -> dict:
        endpoint = f"{self._base_url}/chat/completions"
        encoded = json.dumps(payload).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "ExamEcho",
        }

        http_req = request.Request(
            url=endpoint,
            data=encoded,
            headers=headers,
            method="POST",
        )

        try:
            with request.urlopen(http_req, timeout=self._timeout_seconds) as resp:
                raw_body = resp.read().decode("utf-8")
        except error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8")[:1000]
            except Exception:
                pass
            LOGGER.error("OpenRouter HTTP %s: %s", exc.code, body)
            raise RuntimeError(
                f"OpenRouter endpoint error (status={exc.code}). {body}".strip()
            ) from exc
        except error.URLError as exc:
            raise RuntimeError(
                f"Cannot reach OpenRouter: {exc.reason}"
            ) from exc

        try:
            decoded = json.loads(raw_body)
        except JSONDecodeError as exc:
            raise RuntimeError("OpenRouter returned non-JSON body.") from exc

        if not isinstance(decoded, dict):
            raise RuntimeError("OpenRouter returned unexpected response shape.")

        return decoded

    @staticmethod
    def _extract_assistant_content(payload: dict) -> str:
        choices = payload.get("choices")
        if isinstance(choices, list) and choices:
            message = choices[0].get("message", {})
            content = message.get("content", "")
            if isinstance(content, str) and content.strip():
                return content.strip()

        raise ValueError("OpenRouter response does not include usable assistant content.")

    # ------------------------------------------------------------------
    # Properties (used by LLMOrchestrator diagnostics)
    # ------------------------------------------------------------------

    @property
    def last_raw_response_text(self) -> str | None:
        return self._last_raw_response_text

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds

    @property
    def max_generation_attempts(self) -> int:
        return self._max_generation_attempts
