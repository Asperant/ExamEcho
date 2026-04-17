"""LLM provider interface for typed structured outputs.

This module defines a provider-agnostic contract for generating validated
Pydantic model instances from large language model responses.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class ProviderCapabilities:
    """Capability flags exposed by each LLM provider implementation."""

    structured_json: bool
    streaming: bool


class BaseLLMProvider(ABC):
    """Abstract interface for LLM providers.

    Implementations must produce strongly typed, validated Pydantic model
    instances instead of free-form text outputs.
    """

    @property
    @abstractmethod
    def capabilities(self) -> ProviderCapabilities:
        """Return provider capability metadata."""

        ...

    @abstractmethod
    async def generate_structured_output(
        self,
        prompt: str,
        system_instruction: str | None,
        response_model: type[T],
    ) -> T:
        """Generate a structured output instance from an LLM prompt.

        Args:
            prompt: Task prompt provided to the model.
            system_instruction: Optional system-level instruction that controls
                model behavior.
            response_model: Target Pydantic model class expected in the result.

        Returns:
            A validated instance of the provided `response_model` type.
        """

        ...
