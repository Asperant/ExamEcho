"""Unit tests for deterministic rule-based TEST sanity filter."""

from __future__ import annotations

import asyncio

from src.core.llm_interface import BaseLLMProvider, ProviderCapabilities
from src.dto import ValidationResultDTO
from src.models.domain import BloomTaxonomyLevel, Question, QuestionType, SubjectType
from src.services.question_validator import QuestionValidator


class _ValidationProviderStub(BaseLLMProvider):
    """Minimal validator-provider stub with call counter."""

    def __init__(self, result: ValidationResultDTO) -> None:
        self._result = result
        self.call_count = 0

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(structured_json=True, streaming=False)

    async def generate_structured_output(
        self,
        prompt: str,
        system_instruction: str | None,
        response_model: type[ValidationResultDTO],
    ) -> ValidationResultDTO:
        _ = prompt
        _ = system_instruction
        _ = response_model
        self.call_count += 1
        return self._result


def test_rule_based_filter_rejects_obviously_weak_mcq_without_llm_call() -> None:
    """Weak MCQ should be deterministically rejected before LLM validation."""

    provider = _ValidationProviderStub(
        result=ValidationResultDTO(
            is_valid=True,
            reasoning="LLM validation should not be called for this case.",
            suggested_fixes=[],
            confidence_score=0.9,
        )
    )
    validator = QuestionValidator(llm_provider=provider)
    weak_question = Question(
        question_text="Aşağıdakilerden hangisi doğrudur?",
        question_type=QuestionType.TEST,
        correct_answer="Observer Pattern",
        choices=["A", "B", "C", "D"],
        topic="UML",
        parameters={},
        solution_steps=["Doğru cevabı seç."],
        difficulty_level=5,
        bloom_taxonomy_level=BloomTaxonomyLevel.UNDERSTAND,
        red_herrings=[],
        constraints=[],
        target_topics=["UML"],
        has_red_herring=False,
    )

    result = asyncio.run(
        validator.evaluate_question(
            question=weak_question,
            subject=SubjectType.SOFTWARE,
            dynamic_rules={},
        )
    )

    assert result.is_valid is False
    assert result.confidence_score == 1.0
    assert provider.call_count == 0
    assert any("Correct answer must be one of the provided choices" in item for item in result.suggested_fixes)
    assert any("Question stem is too short or too generic" in item for item in result.suggested_fixes)
    assert any("Distractors are trivial/implausible" in item for item in result.suggested_fixes)


def test_rule_based_filter_allows_strong_mcq_and_calls_llm_validator() -> None:
    """Reasonable MCQ should pass deterministic filter and use LLM validator."""

    provider = _ValidationProviderStub(
        result=ValidationResultDTO(
            is_valid=True,
            reasoning="Soru açık ve teknik olarak tutarlı.",
            suggested_fixes=[],
            confidence_score=0.92,
        )
    )
    validator = QuestionValidator(llm_provider=provider)
    strong_question = Question(
        question_text=(
            "Bir UML sınıf diyagramında kalıtım ilişkisini göstermek için "
            "aşağıdaki gösterimlerden hangisi kullanılır?"
        ),
        question_type=QuestionType.TEST,
        correct_answer="Boş üçgen uçlu düz çizgi",
        choices=[
            "Boş üçgen uçlu düz çizgi",
            "Kesik çizgi ve ok",
            "Düz çizgi ve dolu elmas",
            "Çift yönlü bağımlılık oku",
        ],
        topic="UML",
        parameters={},
        solution_steps=[
            "Kalıtım ilişkisi UML sınıf diyagramında genelleme notasyonu ile gösterilir.",
            "Genelleme notasyonunun sembolü boş üçgen uçlu düz çizgidir.",
        ],
        difficulty_level=5,
        bloom_taxonomy_level=BloomTaxonomyLevel.APPLY,
        red_herrings=[],
        constraints=[],
        target_topics=["UML"],
        has_red_herring=False,
    )

    result = asyncio.run(
        validator.evaluate_question(
            question=strong_question,
            subject=SubjectType.SOFTWARE,
            dynamic_rules={},
        )
    )

    assert result.is_valid is True
    assert provider.call_count == 1
    assert result.confidence_score == 0.92
