"""Reusable prompt primitives for service-level prompt builders."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PromptPayload:
    """Container for structured prompt inputs passed to LLM providers.

    Attributes:
        system_instruction: System-level behavioral instruction.
        prompt: User-level task prompt.
    """

    system_instruction: str
    prompt: str


def build_rule_block(rules: list[str]) -> str:
    """Build a deterministic numbered rule block.

    Args:
        rules: Rule statements in execution order.

    Returns:
        A numbered multiline rule block.
    """

    numbered_lines = [f"{index}. {rule}" for index, rule in enumerate(rules, start=1)]
    return "\n".join(numbered_lines)
