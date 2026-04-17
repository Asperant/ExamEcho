"""OpenAI-backed implementation of the provider-agnostic LLM interface."""

from __future__ import annotations

import logging
from typing import cast

from pydantic import ValidationError

from src.core.llm_interface import BaseLLMProvider, ProviderCapabilities, T

LOGGER = logging.getLogger(__name__)

try:
    from openai import APIConnectionError, AsyncOpenAI, RateLimitError
except ImportError as exc:  # pragma: no cover - optional dependency branch
    APIConnectionError = Exception  # type: ignore[assignment]
    AsyncOpenAI = object  # type: ignore[assignment]
    RateLimitError = Exception  # type: ignore[assignment]
    _OPENAI_IMPORT_ERROR: ImportError | None = exc
else:
    _OPENAI_IMPORT_ERROR = None


class OpenAIProvider(BaseLLMProvider):
    """Concrete `BaseLLMProvider` implementation for OpenAI APIs.

    This provider uses OpenAI's native Structured Outputs parsing endpoint to
    force responses into the supplied Pydantic model schema.
    """

    @property
    def capabilities(self) -> ProviderCapabilities:
        """Return OpenAI provider capability metadata."""

        return ProviderCapabilities(structured_json=True, streaming=False)

    def __init__(self) -> None:
        """Initialize provider dependencies."""

        if _OPENAI_IMPORT_ERROR is not None:
            raise RuntimeError(
                "openai package is not installed. Install optional dependency to use OpenAIProvider."
            ) from _OPENAI_IMPORT_ERROR

        import os
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        model = os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini").strip()

        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set.")

        self._client = AsyncOpenAI(api_key=api_key)
        self._model = model

    async def generate_structured_output(
        self,
        prompt: str,
        system_instruction: str | None,
        response_model: type[T],
    ) -> T:
        """Generate a validated structured output from OpenAI.

        Args:
            prompt: Task prompt provided to the model.
            system_instruction: Optional system-level instruction that controls
                model behavior.
            response_model: Target Pydantic model class expected in the result.

        Returns:
            A validated instance of the provided `response_model` type.

        Raises:
            RuntimeError: If OpenAI rate limit is exceeded, model refuses, or no
                parseable response is returned.
            ConnectionError: If OpenAI API connection fails.
            ValueError: If Pydantic schema validation fails.
            TypeError: If parsed response is not an instance of `response_model`.
        """

        messages: list[dict[str, str]] = []
        if system_instruction is not None:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        try:
            completion = await self._client.beta.chat.completions.parse(
                model=self._model,
                messages=messages,
                response_format=response_model,
            )
        except RateLimitError as exc:
            LOGGER.exception("OpenAI rate limit exceeded for model '%s'.", self._model)
            raise RuntimeError(
                f"OpenAI rate limit exceeded while generating structured output with model '{self._model}'."
            ) from exc
        except APIConnectionError as exc:
            LOGGER.exception("OpenAI connection failed for model '%s'.", self._model)
            raise ConnectionError(
                f"OpenAI API connection failed while generating structured output with model '{self._model}'."
            ) from exc
        except ValidationError as exc:
            LOGGER.exception(
                "Pydantic validation failed while parsing OpenAI response for model '%s'.",
                self._model,
            )
            raise ValueError(
                f"Structured output validation failed for response model '{response_model.__name__}'."
            ) from exc

        if not completion.choices:
            LOGGER.error("OpenAI returned no choices for model '%s'.", self._model)
            raise RuntimeError("OpenAI returned an empty completion response.")

        message = completion.choices[0].message
        if message.refusal is not None:
            LOGGER.error("OpenAI model '%s' refused the request: %s", self._model, message.refusal)
            raise RuntimeError(f"OpenAI request refused: {message.refusal}")

        parsed_output = message.parsed
        if parsed_output is None:
            LOGGER.error("OpenAI model '%s' returned no parsed structured output.", self._model)
            raise RuntimeError("OpenAI returned no parsed structured output.")

        if not isinstance(parsed_output, response_model):
            LOGGER.error(
                "Parsed output type mismatch. Expected '%s', got '%s'.",
                response_model.__name__,
                type(parsed_output).__name__,
            )
            raise TypeError(
                f"Parsed output type mismatch. Expected '{response_model.__name__}', got '{type(parsed_output).__name__}'."
            )

        return cast(T, parsed_output)
