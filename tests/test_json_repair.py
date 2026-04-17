"""Unit tests for defensive JSON repair utilities."""

from __future__ import annotations

import pytest

from src.utils import parse_json_object_defensive, repair_json_text


def test_parse_json_object_defensive_strips_markdown_and_trailing_text() -> None:
    """Utility should extract JSON object from fenced response with extra text."""

    payload = "```json\n{\"a\":1}\n```\nextra"
    parsed, repaired = parse_json_object_defensive(payload)

    assert parsed == {"a": 1}
    assert repaired is True


def test_parse_json_object_defensive_fixes_trailing_commas() -> None:
    """Utility should remove trailing commas before object and array closers."""

    payload = "{\"a\": 1, \"b\": [1,2,],}"
    parsed, repaired = parse_json_object_defensive(payload)

    assert parsed == {"a": 1, "b": [1, 2]}
    assert repaired is True


def test_parse_json_object_defensive_rejects_non_object_json() -> None:
    """Utility should enforce object-shaped JSON output."""

    with pytest.raises(ValueError):
        parse_json_object_defensive("[1,2,3]")


def test_repair_json_text_returns_best_effort_candidate() -> None:
    """Utility should return repaired candidate text for caller-side diagnostics."""

    repaired = repair_json_text("```json\n{\"a\": 1,}\n``` trailing")
    assert repaired.startswith("{")
