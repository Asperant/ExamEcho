"""Utility helpers for repairing and defensively parsing JSON object text."""

from __future__ import annotations

import json
from json import JSONDecodeError


def parse_json_object_defensive(raw_text: str) -> tuple[dict[str, object], bool]:
    """Parse JSON object text with heuristic repair fallbacks.

    Repair flow:
    1. Strip markdown code fences.
    2. Extract probable JSON object and drop trailing text.
    3. Fix trailing commas before `}` or `]`.
    4. Balance missing closing braces/brackets.

    Args:
        raw_text: Raw candidate text that should contain a JSON object.

    Returns:
        Tuple of `(parsed_object, was_repaired)`.

    Raises:
        ValueError: If parsing fails or parsed value is not a JSON object.
    """

    candidates = _repair_json_candidates(raw_text)
    last_error: JSONDecodeError | ValueError | None = None
    for candidate, was_repaired in candidates:
        try:
            decoded = json.loads(candidate)
        except JSONDecodeError as exc:
            last_error = exc
            continue

        if not isinstance(decoded, dict):
            last_error = ValueError("JSON value must be an object.")
            continue
        return decoded, was_repaired

    if last_error is None:
        raise ValueError("JSON parsing failed with no candidate errors.")
    raise ValueError("Text is not a valid JSON object after defensive repair.") from last_error


def repair_json_text(raw_text: str) -> str:
    """Repair JSON text and return best-effort candidate string.

    This utility is useful when callers want the repaired text without parsing.

    Args:
        raw_text: Raw text that should contain JSON.

    Returns:
        Best-effort repaired JSON text candidate.
    """

    candidates = _repair_json_candidates(raw_text)
    if not candidates:
        return raw_text.strip()
    return candidates[-1][0]


def _repair_json_candidates(raw_text: str) -> list[tuple[str, bool]]:
    """Create ordered unique repair candidates with repair flags."""

    normalized = _strip_markdown_fences(raw_text)
    candidates: list[tuple[str, bool]] = []

    def _add(candidate: str, was_repaired: bool) -> None:
        compact = candidate.strip()
        if not compact:
            return
        for existing, _ in candidates:
            if existing == compact:
                return
        candidates.append((compact, was_repaired))

    _add(normalized, False)

    extracted = _extract_json_object_text(normalized)
    if extracted is not None:
        _add(extracted, extracted != normalized)
        extracted_no_trailing_commas = _remove_trailing_commas(extracted)
        _add(
            extracted_no_trailing_commas,
            extracted_no_trailing_commas != extracted or extracted != normalized,
        )
        _add(
            _balance_json_brackets(extracted_no_trailing_commas),
            True,
        )

    without_trailing_commas = _remove_trailing_commas(normalized)
    _add(without_trailing_commas, without_trailing_commas != normalized)
    _add(_balance_json_brackets(without_trailing_commas), True)
    return candidates


def _strip_markdown_fences(text: str) -> str:
    """Strip optional markdown code fences from text."""

    normalized = text.strip()
    if normalized.startswith("```json"):
        normalized = normalized[len("```json") :].strip()
    elif normalized.startswith("```"):
        normalized = normalized[len("```") :].strip()
    if normalized.endswith("```"):
        normalized = normalized[: -len("```")].strip()
    return normalized


def _extract_json_object_text(text: str) -> str | None:
    """Extract probable top-level JSON object and discard trailing text."""

    normalized = text.strip()
    start = normalized.find("{")
    if start < 0:
        return None

    in_string = False
    escape_next = False
    depth = 0
    for index in range(start, len(normalized)):
        char = normalized[index]
        if escape_next:
            escape_next = False
            continue
        if char == "\\":
            escape_next = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue

        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return normalized[start : index + 1]

    if depth > 0:
        return normalized[start:] + ("}" * depth)
    return normalized[start:]


def _remove_trailing_commas(text: str) -> str:
    """Remove trailing commas before object/array closers."""

    result: list[str] = []
    in_string = False
    escape_next = False
    length = len(text)
    index = 0

    while index < length:
        char = text[index]
        if escape_next:
            result.append(char)
            escape_next = False
            index += 1
            continue
        if char == "\\":
            result.append(char)
            escape_next = True
            index += 1
            continue
        if char == '"':
            result.append(char)
            in_string = not in_string
            index += 1
            continue
        if in_string:
            result.append(char)
            index += 1
            continue

        if char == ",":
            lookahead = index + 1
            while lookahead < length and text[lookahead].isspace():
                lookahead += 1
            if lookahead < length and text[lookahead] in "}]":
                index += 1
                continue

        result.append(char)
        index += 1

    return "".join(result)


def _balance_json_brackets(text: str) -> str:
    """Balance missing closing brackets and braces."""

    normalized = text.strip()
    in_string = False
    escape_next = False
    brace_open = 0
    bracket_open = 0

    for char in normalized:
        if escape_next:
            escape_next = False
            continue
        if char == "\\":
            escape_next = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            brace_open += 1
        elif char == "}":
            brace_open = max(brace_open - 1, 0)
        elif char == "[":
            bracket_open += 1
        elif char == "]":
            bracket_open = max(bracket_open - 1, 0)

    return normalized + ("]" * bracket_open) + ("}" * brace_open)
