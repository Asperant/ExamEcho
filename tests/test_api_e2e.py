"""End-to-end API tests for deterministic ExamEcho generation pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import main
from src.core.llm_interface import BaseLLMProvider, ProviderCapabilities
from src.dto import BlueprintDTO, QuestionListDTO, ValidationResultDTO
from src.models.domain import (
    BloomTaxonomyLevel,
    ExamBlueprint,
    ExamFormat,
    Question,
    QuestionType,
    SubjectType,
    TopicWeight,
)
from src.services.question_generator import QuestionGenerationResult
from src.services.question_validator import ValidationResult


class _DeterministicLLMProvider(BaseLLMProvider):
    """Deterministic in-memory LLM provider for endpoint-level tests."""

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(structured_json=True, streaming=False)

    async def generate_structured_output(
        self,
        prompt: str,
        system_instruction: str | None,
        response_model: type[BlueprintDTO] | type[QuestionListDTO] | type[ValidationResult] | type[ValidationResultDTO],
    ) -> BlueprintDTO | QuestionListDTO | ValidationResult | ValidationResultDTO:
        """Return deterministic structured payloads for requested models.

        Args:
            prompt: Prompt text.
            system_instruction: Optional system text.
            response_model: Target response model.

        Returns:
            Deterministic instance of requested response model.
        """

        _ = prompt
        _ = system_instruction

        if response_model is BlueprintDTO:
            return BlueprintDTO(
                format="test",
                subject="SOFTWARE",
                difficulty_distribution={5: 1},
                topic_weights=[
                    {
                        "topic_name": "algorithms",
                        "weight_percentage": 100.0,
                        "last_asked_year": 2024,
                    }
                ],
                total_question_count=1,
                must_include_topics=["algorithms"],
            )
        if response_model is QuestionListDTO:
            return QuestionListDTO(
                questions=[
                    {
                        "question_text": "Dijkstra algoritmasının zaman karmaşıklığını açıklayın.",
                        "question_type": "CLASSIC",
                        "correct_answer": "O((V+E) log V)",
                        "topic": "algorithms",
                        "parameters": {},
                        "solution_steps": [
                            "Öncelik kuyruğu ile minimum uzaklık düğümü seçilir.",
                            "Kenar gevşetmeleri yapılır ve kuyruk güncellenir.",
                        ],
                        "difficulty_level": 5,
                        "bloom_taxonomy_level": "analyze",
                        "red_herrings": [],
                        "constraints": ["Asimptotik analiz zorunlu"],
                        "target_topics": ["graphs", "shortest_path"],
                        "has_red_herring": False,
                    }
                ]
            )
        if response_model is ValidationResult:
            return ValidationResult(
                is_valid=True,
                reasoning="Soru teknik olarak doğru ve çözülebilir.",
                suggested_fixes=[],
                confidence_score=0.95,
            )
        if response_model is ValidationResultDTO:
            return ValidationResultDTO(
                is_valid=True,
                reasoning="Soru teknik olarak doğru ve çözülebilir.",
                suggested_fixes=[],
                confidence_score=0.95,
            )

        raise ValueError(f"Unsupported response model requested: {response_model!r}")


@dataclass
class _ContextRetrieverStub:
    """Deterministic context retriever stub for generator dependency chain."""

    def retrieve_ranked_context(
        self,
        query: str,
        top_k: int = 5,
        fallback_source_text: str | None = None,
    ) -> str:
        """Return deterministic static context text.

        Args:
            query: Retrieval query.
            top_k: Candidate count.
            fallback_source_text: Optional fallback source text.

        Returns:
            Deterministic context string.
        """

        _ = query
        _ = top_k
        _ = fallback_source_text
        return "Algoritmalar, graf teorisi ve karmaşıklık analizi üzerine notlar."


@dataclass
class _BlueprintGeneratorStub:
    """Static blueprint-generator stub for API contract tests."""

    blueprint: ExamBlueprint

    async def generate(
        self,
        syllabus_text: str,
        requested_format: ExamFormat,
        requested_subject: SubjectType,
    ) -> ExamBlueprint:
        _ = syllabus_text
        _ = requested_format
        _ = requested_subject
        return self.blueprint


@dataclass
class _QuestionGeneratorStub:
    """Static question-generator stub for API contract tests."""

    result: QuestionGenerationResult

    async def generate_questions_with_result(
        self,
        blueprint: ExamBlueprint,
        user_id: str,
        source_context_text: str | None = None,
        record_feedback: bool = False,
        skip_validation: bool = False,
    ) -> QuestionGenerationResult:
        _ = blueprint
        _ = user_id
        _ = source_context_text
        _ = record_feedback
        _ = skip_validation
        return self.result


@dataclass
class _VectorStoreManagerStub:
    """Minimal vector-store stub for endpoint header dependencies."""

    is_semantic_search_enabled: bool = True

    def get_last_search_status(self) -> dict[str, str | bool]:
        return {
            "rag_mode": "vector_search",
            "reason": "stub",
            "vector_search_executed": True,
            "vector_results_found": True,
        }


def _clear_singleton_caches() -> None:
    """Clear API-layer singleton dependency caches for test isolation."""

    main.get_feedback_repository.cache_clear()
    main.get_feedback_service.cache_clear()
    main.get_analytics_service.cache_clear()
    main.get_policy_engine.cache_clear()
    main.get_adaptive_engine.cache_clear()
    main.get_metrics_service.cache_clear()


def test_generate_exam_e2e_deterministic_pipeline(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Validate end-to-end generate-exam pipeline with mock LLM providers.

    This test validates:
    - HTTP 200 response
    - non-empty blueprint payload
    - at least one valid question
    - persisted feedback rows
    - adaptive policy state side-effects (step_count, epsilon decay)
    """

    feedback_db_path = tmp_path / "feedback_e2e.db"
    monkeypatch.setenv("FEEDBACK_DB_PATH", str(feedback_db_path))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "mock-model")
    _clear_singleton_caches()

    deterministic_provider = _DeterministicLLMProvider()
    main.app.dependency_overrides[main.get_llm_provider] = lambda: deterministic_provider
    main.app.dependency_overrides[main.get_context_retriever] = lambda: _ContextRetrieverStub()

    try:
        client = TestClient(main.app)
        payload = {
            "user_id": "e2e-user",
            "syllabus_text": "Graf algoritmaları ve en kısa yol problemleri.",
            "requested_format": "test",
            "subject": "SOFTWARE",
        }

        response = client.post("/api/v1/exams/generate", json=payload)
        assert response.status_code == 200
        body = response.json()
        assert isinstance(body.get("blueprint"), dict)
        assert body["blueprint"]["format"] == "test"
        assert isinstance(body.get("questions"), list)
        assert len(body["questions"]) >= 1
        assert isinstance(body.get("generation_metadata"), dict)
        assert body["generation_metadata"]["is_partial_output"] is False
        assert body["generation_metadata"]["expected_question_count"] == 1
        assert body["generation_metadata"]["generated_question_count"] == len(body["questions"])
        assert body["generation_metadata"]["difficulty_distribution_aligned"] is True
        assert isinstance(body["generation_metadata"]["coverage_gap_summary"], dict)

        repository = main.get_feedback_repository()
        persisted_rows = repository.get_feedback_by_user(user_id="e2e-user")
        assert len(persisted_rows) >= 1
        assert persisted_rows[0].reward is not None
        # Confidence must come from validator output via generator feedback flow,
        # not from API-layer fabricated constants.
        assert persisted_rows[0].confidence_score == pytest.approx(0.925)

        policy_engine = main.get_policy_engine()
        user_epsilon = policy_engine.get_user_epsilon(user_id="e2e-user")
        assert 0.0 < user_epsilon <= 0.30

        repeat_response = client.post("/api/v1/exams/generate", json=payload)
        assert repeat_response.status_code == 200
        repeat_body = repeat_response.json()
        assert isinstance(repeat_body.get("questions"), list)
        assert len(repeat_body["questions"]) >= 1
        assert isinstance(repeat_body.get("generation_metadata"), dict)
        assert repeat_body["generation_metadata"]["is_partial_output"] is False

        user_epsilon_after = policy_engine.get_user_epsilon(user_id="e2e-user")
        assert user_epsilon_after <= user_epsilon
    finally:
        main.app.dependency_overrides.clear()
        _clear_singleton_caches()


def test_generate_exam_rejects_partial_output_when_disabled(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """API must reject incomplete output when partial mode is disabled."""

    feedback_db_path = tmp_path / "feedback_partial_disabled.db"
    monkeypatch.setenv("FEEDBACK_DB_PATH", str(feedback_db_path))
    monkeypatch.delenv("EXAM_ALLOW_PARTIAL_OUTPUT", raising=False)
    _clear_singleton_caches()

    blueprint = ExamBlueprint(
        format=ExamFormat.TEST,
        subject=SubjectType.SOFTWARE,
        difficulty_distribution={5: 2},
        topic_weights=[
            TopicWeight(
                topic_name="algorithms",
                weight_percentage=100.0,
                last_asked_year=2024,
            )
        ],
        total_question_count=2,
        must_include_topics=["algorithms"],
    )
    partial_result = QuestionGenerationResult(
        questions=[
            Question(
                question_text="Bir graf problemi için uygun algoritmayı seçiniz.",
                question_type=QuestionType.TEST,
                correct_answer="Dijkstra",
                choices=["Dijkstra", "Bubble Sort"],
                topic="algorithms",
                parameters={},
                solution_steps=["Ağırlıklı en kısa yol için algoritma seçilir."],
                difficulty_level=5,
                bloom_taxonomy_level=BloomTaxonomyLevel.UNDERSTAND,
                red_herrings=[],
                constraints=[],
                target_topics=["algorithms"],
                has_red_herring=False,
            )
        ],
        validation_outcomes=[],
        fix_loop_attempted=False,
        regeneration_used=True,
        partial_output=True,
    )

    main.app.dependency_overrides[main.get_blueprint_generator] = lambda: _BlueprintGeneratorStub(
        blueprint=blueprint,
    )
    main.app.dependency_overrides[main.get_question_generator] = lambda: _QuestionGeneratorStub(
        result=partial_result,
    )
    main.app.dependency_overrides[main.get_context_retriever] = lambda: _ContextRetrieverStub()
    main.app.dependency_overrides[main.get_vector_store_manager] = lambda: _VectorStoreManagerStub()

    try:
        client = TestClient(main.app)
        payload = {
            "user_id": "partial-disabled-user",
            "syllabus_text": "Algoritmalar",
            "requested_format": "test",
            "subject": "SOFTWARE",
        }
        response = client.post("/api/v1/exams/generate", json=payload)
        assert response.status_code == 422
        assert "EXAM_ALLOW_PARTIAL_OUTPUT is disabled" in response.json()["detail"]
    finally:
        main.app.dependency_overrides.clear()
        _clear_singleton_caches()


def test_generate_exam_returns_explicit_partial_metadata_when_enabled(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """API may return explicit partial metadata only when partial mode is enabled."""

    feedback_db_path = tmp_path / "feedback_partial_enabled.db"
    monkeypatch.setenv("FEEDBACK_DB_PATH", str(feedback_db_path))
    monkeypatch.setenv("EXAM_ALLOW_PARTIAL_OUTPUT", "true")
    _clear_singleton_caches()

    blueprint = ExamBlueprint(
        format=ExamFormat.TEST,
        subject=SubjectType.SOFTWARE,
        difficulty_distribution={5: 2},
        topic_weights=[
            TopicWeight(
                topic_name="algorithms",
                weight_percentage=100.0,
                last_asked_year=2024,
            )
        ],
        total_question_count=2,
        must_include_topics=["algorithms"],
    )
    partial_result = QuestionGenerationResult(
        questions=[
            Question(
                question_text="Bir graf problemi için uygun algoritmayı seçiniz.",
                question_type=QuestionType.TEST,
                correct_answer="Dijkstra",
                choices=["Dijkstra", "Bubble Sort"],
                topic="algorithms",
                parameters={},
                solution_steps=["Ağırlıklı en kısa yol için algoritma seçilir."],
                difficulty_level=5,
                bloom_taxonomy_level=BloomTaxonomyLevel.UNDERSTAND,
                red_herrings=[],
                constraints=[],
                target_topics=["algorithms"],
                has_red_herring=False,
            )
        ],
        validation_outcomes=[],
        fix_loop_attempted=False,
        regeneration_used=True,
        partial_output=True,
    )

    main.app.dependency_overrides[main.get_blueprint_generator] = lambda: _BlueprintGeneratorStub(
        blueprint=blueprint,
    )
    main.app.dependency_overrides[main.get_question_generator] = lambda: _QuestionGeneratorStub(
        result=partial_result,
    )
    main.app.dependency_overrides[main.get_context_retriever] = lambda: _ContextRetrieverStub()
    main.app.dependency_overrides[main.get_vector_store_manager] = lambda: _VectorStoreManagerStub()

    try:
        client = TestClient(main.app)
        payload = {
            "user_id": "partial-enabled-user",
            "syllabus_text": "Algoritmalar",
            "requested_format": "test",
            "subject": "SOFTWARE",
        }
        response = client.post("/api/v1/exams/generate", json=payload)
        assert response.status_code == 200
        body = response.json()
        assert body["generation_metadata"]["is_partial_output"] is True
        assert body["generation_metadata"]["expected_question_count"] == 2
        assert body["generation_metadata"]["generated_question_count"] == 1
        assert body["generation_metadata"]["difficulty_distribution_aligned"] is False
        assert body["generation_metadata"]["coverage_gap_summary"]["missing_total_count"] == 1
    finally:
        main.app.dependency_overrides.clear()
        _clear_singleton_caches()
