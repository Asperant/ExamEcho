"""Guardrail tests for blueprint mapping and generation."""

from __future__ import annotations

import pytest

from src.core.llm_interface import BaseLLMProvider, ProviderCapabilities
from src.dto import BlueprintDTO
from src.mappers import map_blueprint
from src.models.domain import ExamFormat, SubjectType
from src.services.blueprint_generator import BlueprintGenerator


class _SequenceBlueprintProvider(BaseLLMProvider):
    """Return deterministic blueprint DTOs in sequence for retry tests."""

    def __init__(self, payloads: list[BlueprintDTO]) -> None:
        self._payloads = payloads
        self.call_count = 0

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(structured_json=True, streaming=False)

    async def generate_structured_output(
        self,
        prompt: str,
        system_instruction: str | None,
        response_model: type[BlueprintDTO],
    ) -> BlueprintDTO:
        _ = prompt
        _ = system_instruction
        _ = response_model
        current_index = min(self.call_count, len(self._payloads) - 1)
        self.call_count += 1
        return self._payloads[current_index]


def test_map_blueprint_rejects_non_positive_difficulty_values() -> None:
    """Mapper should fail early when any difficulty bucket count is non-positive."""

    dto = BlueprintDTO(
        format="classic",
        subject="SOFTWARE",
        difficulty_distribution={"3": 0, "6": 10},
        topic_weights=[
            {
                "topic_name": "software_engineering_fundamentals",
                "weight_percentage": 100.0,
                "last_asked_year": None,
            }
        ],
        total_question_count=10,
        must_include_topics=[],
    )

    with pytest.raises(ValueError, match="difficulty_distribution values must be greater than 0"):
        map_blueprint(dto=dto)


def test_map_blueprint_rejects_total_count_mismatch_without_silent_reconcile() -> None:
    """Mapper should fail when distribution total and total_question_count differ."""

    dto = BlueprintDTO(
        format="classic",
        subject="SOFTWARE",
        difficulty_distribution={"3": 4, "6": 6},
        topic_weights=[
            {
                "topic_name": "software_engineering_fundamentals",
                "weight_percentage": 100.0,
                "last_asked_year": None,
            }
        ],
        total_question_count=9,
        must_include_topics=[],
    )

    with pytest.raises(ValueError, match="difficulty_distribution total must equal total_question_count"):
        map_blueprint(dto=dto)


@pytest.mark.anyio
async def test_blueprint_generator_retries_after_invalid_candidate_and_succeeds() -> None:
    """Blueprint generator should repair-retry after invalid DTO and return valid blueprint."""

    invalid_candidate = BlueprintDTO(
        format="classic",
        subject="SOFTWARE",
        difficulty_distribution={"3": 0, "6": 10},
        topic_weights=[
            {
                "topic_name": "software_engineering_fundamentals",
                "weight_percentage": 100.0,
                "last_asked_year": None,
            }
        ],
        total_question_count=10,
        must_include_topics=[],
    )
    valid_candidate = BlueprintDTO(
        format="classic",
        subject="SOFTWARE",
        difficulty_distribution={"3": 4, "6": 6},
        topic_weights=[
            {
                "topic_name": "software_engineering_fundamentals",
                "weight_percentage": 100.0,
                "last_asked_year": None,
            }
        ],
        total_question_count=10,
        must_include_topics=["software_engineering_fundamentals"],
    )
    provider = _SequenceBlueprintProvider([invalid_candidate, valid_candidate])
    generator = BlueprintGenerator(llm_provider=provider)

    blueprint = await generator.generate(
        syllabus_text="software engineering fundamentals",
        requested_format=ExamFormat.CLASSIC,
        requested_subject=SubjectType.SOFTWARE,
    )

    assert provider.call_count == 2
    assert blueprint.format is ExamFormat.CLASSIC
    assert blueprint.subject is SubjectType.SOFTWARE
    assert blueprint.total_question_count == 10


@pytest.mark.anyio
async def test_blueprint_generator_uses_deterministic_fallback_after_repeated_invalid_output() -> None:
    """Generator should return deterministic fallback after repeated invalid candidates."""

    wrong_candidate = BlueprintDTO(
        format="test",
        subject="MATHEMATICS",
        difficulty_distribution={"3": 5, "6": 5},
        topic_weights=[
            {
                "topic_name": "software_engineering_fundamentals",
                "weight_percentage": 100.0,
                "last_asked_year": None,
            }
        ],
        total_question_count=10,
        must_include_topics=[],
    )
    provider = _SequenceBlueprintProvider([wrong_candidate])
    generator = BlueprintGenerator(llm_provider=provider)

    blueprint = await generator.generate(
        syllabus_text="software engineering fundamentals",
        requested_format=ExamFormat.CLASSIC,
        requested_subject=SubjectType.SOFTWARE,
    )

    assert provider.call_count == 3
    assert blueprint.format is ExamFormat.CLASSIC
    assert blueprint.subject is SubjectType.SOFTWARE
    assert sum(blueprint.difficulty_distribution.values()) == blueprint.total_question_count
    assert all(value > 0 for value in blueprint.difficulty_distribution.values())
