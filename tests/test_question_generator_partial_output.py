"""Tests for strict non-partial behavior in fast skip-validation mode."""

from __future__ import annotations

import asyncio

import pytest

from src.core.llm_interface import BaseLLMProvider, ProviderCapabilities
from src.dto import BlueprintDTO, QuestionDTO, QuestionListDTO, ValidationResultDTO
from src.memory import GenerationFeedback
from src.models.domain import BloomTaxonomyLevel, ExamBlueprint, ExamFormat, Question, QuestionType, SubjectType, TopicWeight
from src.repositories import FeedbackRepositoryInterface
from src.services.adaptive_engine import AdaptiveEngine
from src.services.analytics_service import AnalyticsService
from src.services.feedback_service import FeedbackService
from src.services.policy_engine import PolicyEngine
from src.services.policy_state_repository import PolicyStateRepository
from src.services.question_generator import QuestionGenerationError, QuestionGenerator
from src.services.question_validator import ValidationResult


class _InMemoryFeedbackRepository(FeedbackRepositoryInterface):
    """Minimal in-memory feedback repository for generator unit tests."""

    def __init__(self) -> None:
        self._rows: list[GenerationFeedback] = []

    def insert_feedback(self, feedback: GenerationFeedback) -> None:
        self._rows.append(feedback)

    def get_all_feedback(self) -> list[GenerationFeedback]:
        return list(self._rows)

    def get_feedback_by_user(self, user_id: str) -> list[GenerationFeedback]:
        return [row for row in self._rows if row.user_id == user_id]


class _ContextRetrieverStub:
    """Context retriever test stub."""

    def retrieve_ranked_context(
        self,
        query: str,
        top_k: int = 5,
        fallback_source_text: str | None = None,
    ) -> str:
        _ = query
        _ = top_k
        return fallback_source_text or "software engineering context"


class _RepeatingQuestionProvider(BaseLLMProvider):
    """Provider stub that always returns the same six mapped questions."""

    def __init__(self) -> None:
        self.question_calls = 0

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(structured_json=True, streaming=False)

    async def generate_structured_output(
        self,
        prompt: str,
        system_instruction: str | None,
        response_model: type[QuestionListDTO] | type[ValidationResult] | type[ValidationResultDTO] | type[BlueprintDTO],
    ) -> QuestionListDTO | ValidationResult | ValidationResultDTO | BlueprintDTO:
        _ = prompt
        _ = system_instruction
        if response_model is QuestionListDTO:
            self.question_calls += 1
            return QuestionListDTO(
                questions=[
                    {
                        "question_text": f"Question {index}",
                        "question_type": "TEST",
                        "choices": ["A", "B", "C", "D"],
                        "correct_answer": "A",
                        "topic": "software design",
                        "parameters": {},
                        "solution_steps": ["Reason about design trade-offs."],
                        "constraints": [],
                        "red_herrings": [],
                        "target_topics": ["software design"],
                        "difficulty_level": 5,
                        "bloom_taxonomy_level": "understand",
                        "has_red_herring": False,
                    }
                    for index in range(6)
                ]
            )
        if response_model is ValidationResult:
            return ValidationResult(
                is_valid=True,
                reasoning="valid",
                suggested_fixes=[],
                confidence_score=0.95,
            )
        if response_model is ValidationResultDTO:
            return ValidationResultDTO(
                is_valid=True,
                reasoning="valid",
                suggested_fixes=[],
                confidence_score=0.95,
            )
        if response_model is BlueprintDTO:
            return BlueprintDTO()
        raise ValueError(f"Unsupported response model: {response_model!r}")


def _build_question_generator(provider: _RepeatingQuestionProvider) -> QuestionGenerator:
    repository = _InMemoryFeedbackRepository()
    feedback_service = FeedbackService(repository=repository)
    analytics_service = AnalyticsService(feedback_service=feedback_service)
    adaptive_engine = AdaptiveEngine(
        analytics_service=analytics_service,
        feedback_service=feedback_service,
        policy_engine=PolicyEngine(repository=PolicyStateRepository()),
    )
    return QuestionGenerator(
        llm_provider=provider,
        context_retriever=_ContextRetrieverStub(),
        feedback_service=feedback_service,
        analytics_service=analytics_service,
        adaptive_engine=adaptive_engine,
    )


def _build_blueprint() -> ExamBlueprint:
    return ExamBlueprint(
        format=ExamFormat.TEST,
        subject=SubjectType.SOFTWARE,
        difficulty_distribution={5: 25},
        topic_weights=[
            TopicWeight(
                topic_name="software design",
                weight_percentage=100.0,
                last_asked_year=None,
            )
        ],
        total_question_count=25,
        must_include_topics=["software design"],
    )


def _build_single_question_blueprint() -> ExamBlueprint:
    return ExamBlueprint(
        format=ExamFormat.TEST,
        subject=SubjectType.SOFTWARE,
        difficulty_distribution={5: 1},
        topic_weights=[
            TopicWeight(
                topic_name="software design",
                weight_percentage=100.0,
                last_asked_year=None,
            )
        ],
        total_question_count=1,
        must_include_topics=["software design"],
    )


def _build_question(topic: str, difficulty_level: int, index: int) -> Question:
    return Question(
        question_text=f"Question text {index}",
        question_type=QuestionType.TEST,
        correct_answer="A",
        choices=["A", "B", "C", "D"],
        topic=topic,
        parameters={},
        solution_steps=["Step 1"],
        difficulty_level=difficulty_level,
        bloom_taxonomy_level=BloomTaxonomyLevel.UNDERSTAND,
        red_herrings=[],
        constraints=[],
        target_topics=[topic],
        has_red_herring=False,
    )


def test_coverage_helper_reports_missing_topics_and_difficulty() -> None:
    """Coverage helper should deterministically expose unmet blueprint targets."""

    provider = _RepeatingQuestionProvider()
    generator = _build_question_generator(provider=provider)
    blueprint = ExamBlueprint(
        format=ExamFormat.TEST,
        subject=SubjectType.SOFTWARE,
        difficulty_distribution={3: 1, 5: 1},
        topic_weights=[
            TopicWeight(topic_name="UML", weight_percentage=50.0, last_asked_year=None),
            TopicWeight(topic_name="Design Patterns", weight_percentage=50.0, last_asked_year=None),
        ],
        total_question_count=2,
        must_include_topics=["UML", "Design Patterns"],
    )
    questions = [
        _build_question(topic="UML", difficulty_level=5, index=1),
        _build_question(topic="UML", difficulty_level=5, index=2),
    ]

    coverage = generator._evaluate_blueprint_coverage(  # noqa: SLF001
        blueprint=blueprint,
        questions=questions,
    )

    assert coverage.total_expected_count == 2
    assert coverage.total_actual_count == 2
    assert coverage.missing_topic_counts.get("design patterns", 0) == 1
    assert coverage.missing_difficulty_counts.get(3, 0) == 1


def test_coverage_helper_canonicalizes_topic_variants() -> None:
    """Coverage helper should match common topic-name variants deterministically."""

    provider = _RepeatingQuestionProvider()
    generator = _build_question_generator(provider=provider)
    blueprint = ExamBlueprint(
        format=ExamFormat.TEST,
        subject=SubjectType.SOFTWARE,
        difficulty_distribution={5: 2},
        topic_weights=[
            TopicWeight(
                topic_name="software_engineering_fundamentals",
                weight_percentage=50.0,
                last_asked_year=None,
            ),
            TopicWeight(
                topic_name="u_m_l_diagrams",
                weight_percentage=50.0,
                last_asked_year=None,
            ),
        ],
        total_question_count=2,
        must_include_topics=["software_engineering_fundamentals", "u_m_l_diagrams"],
    )
    questions = [
        _build_question(topic="Software Engineering Fundamentals", difficulty_level=5, index=1),
        _build_question(topic="UML", difficulty_level=5, index=2),
    ]

    coverage = generator._evaluate_blueprint_coverage(  # noqa: SLF001
        blueprint=blueprint,
        questions=questions,
    )

    assert coverage.missing_topic_counts == {}
    assert coverage.actual_topic_counts.get("software engineering fundamentals", 0) == 1
    assert coverage.actual_topic_counts.get("uml", 0) == 1
    assert coverage.topic_display_names.get("uml") == "UML Diagrams"
    humanized_missing = generator._humanize_topic_count_dict(  # noqa: SLF001
        topic_counts={"uml": 1},
        topic_display_names=coverage.topic_display_names,
    )
    assert humanized_missing.get("UML Diagrams", 0) == 1


def test_regeneration_target_batch_prioritizes_difficulty_then_must_topics() -> None:
    """Targeted regeneration should focus difficulty first, then must topics on stalls."""

    provider = _RepeatingQuestionProvider()
    generator = _build_question_generator(provider=provider)
    blueprint = ExamBlueprint(
        format=ExamFormat.TEST,
        subject=SubjectType.SOFTWARE,
        difficulty_distribution={3: 2, 5: 2, 8: 2},
        topic_weights=[
            TopicWeight(topic_name="UML", weight_percentage=34.0, last_asked_year=None),
            TopicWeight(topic_name="Design Patterns", weight_percentage=33.0, last_asked_year=None),
            TopicWeight(topic_name="Testing", weight_percentage=33.0, last_asked_year=None),
        ],
        total_question_count=6,
        must_include_topics=["Testing"],
    )
    questions = [
        _build_question(topic="UML", difficulty_level=5, index=1),
        _build_question(topic="UML", difficulty_level=5, index=2),
    ]

    coverage = generator._evaluate_blueprint_coverage(  # noqa: SLF001
        blueprint=blueprint,
        questions=questions,
    )
    target_batch = generator._build_regeneration_target_batch(  # noqa: SLF001
        blueprint=blueprint,
        coverage_snapshot=coverage,
        missing_count=4,
        stalled_attempts=0,
    )

    assert target_batch.target_count == 3
    assert target_batch.focus_label.startswith("missing_difficulty")
    assert target_batch.missing_topic_targets == {}
    assert target_batch.missing_difficulty_targets == {8: 2, 3: 1}

    stalled_target_batch = generator._build_regeneration_target_batch(  # noqa: SLF001
        blueprint=blueprint,
        coverage_snapshot=coverage,
        missing_count=4,
        stalled_attempts=2,
    )

    assert stalled_target_batch.target_count == 3
    assert sum(stalled_target_batch.missing_difficulty_targets.values()) == 2
    assert stalled_target_batch.missing_topic_targets.get("Testing", 0) == 1


def test_generator_topical_filter_rejects_off_syllabus_python_drift() -> None:
    """Topical filter should reject generic Python-syntax drift for software syllabus."""

    provider = _RepeatingQuestionProvider()
    generator = _build_question_generator(provider=provider)
    blueprint = ExamBlueprint(
        format=ExamFormat.TEST,
        subject=SubjectType.SOFTWARE,
        difficulty_distribution={5: 1},
        topic_weights=[
            TopicWeight(topic_name="Requirements Analysis", weight_percentage=50.0, last_asked_year=None),
            TopicWeight(topic_name="Testing", weight_percentage=50.0, last_asked_year=None),
        ],
        total_question_count=1,
        must_include_topics=["Requirements Analysis", "Testing"],
    )
    dto = QuestionDTO(
        question_text="What does list comprehension syntax do in Python?",
        question_type="TEST",
        correct_answer="It creates a new list using an expression.",
        choices=[
            "It creates a new list using an expression.",
            "It defines a class method.",
            "It configures a regex pattern.",
            "It performs JavaScript hoisting.",
        ],
        topic="Python Syntax",
        parameters={},
        solution_steps=["Identify Python-specific syntax feature."],
        constraints=[],
        red_herrings=[],
        target_topics=["Python Syntax"],
        difficulty_level=5,
        bloom_taxonomy_level="understand",
        has_red_herring=False,
    )

    mapped = generator._safe_map_questions(  # noqa: SLF001
        dto_list=[dto],
        fallback_topic="Requirements Analysis",
        fallback_difficulty_level=5,
        stage_label="unit_topical_filter",
        blueprint=blueprint,
    )

    assert mapped == []


def test_generator_topic_alias_bridge_maps_design_patterns_to_blueprint_topic() -> None:
    """Curated alias bridge should rewrite Design Patterns into blueprint-approved label."""

    provider = _RepeatingQuestionProvider()
    generator = _build_question_generator(provider=provider)
    blueprint = ExamBlueprint(
        format=ExamFormat.TEST,
        subject=SubjectType.SOFTWARE,
        difficulty_distribution={5: 1},
        topic_weights=[
            TopicWeight(topic_name="Software Design Principles", weight_percentage=100.0, last_asked_year=None),
        ],
        total_question_count=1,
        must_include_topics=["Software Design Principles"],
    )
    dto = QuestionDTO(
        question_text="Which design pattern ensures only one instance is created?",
        question_type="TEST",
        correct_answer="Singleton",
        choices=["Singleton", "Observer", "Factory", "Adapter"],
        topic="Design Patterns",
        parameters={},
        solution_steps=["Identify the creational pattern with a single global instance."],
        constraints=[],
        red_herrings=[],
        target_topics=["Design Patterns - Singleton"],
        difficulty_level=5,
        bloom_taxonomy_level="understand",
        has_red_herring=False,
    )

    mapped = generator._safe_map_questions(  # noqa: SLF001
        dto_list=[dto],
        fallback_topic="Software Design Principles",
        fallback_difficulty_level=5,
        stage_label="unit_alias_bridge_design_patterns",
        blueprint=blueprint,
    )

    assert len(mapped) == 1
    assert mapped[0].topic == "Software Design Principles"
    assert mapped[0].target_topics == ["Software Design Principles"]


def test_generator_topic_alias_bridge_maps_uml_diagram_variants() -> None:
    """Curated alias bridge should map UML diagram variants to UML Diagrams."""

    provider = _RepeatingQuestionProvider()
    generator = _build_question_generator(provider=provider)
    blueprint = ExamBlueprint(
        format=ExamFormat.TEST,
        subject=SubjectType.SOFTWARE,
        difficulty_distribution={5: 1},
        topic_weights=[
            TopicWeight(topic_name="UML Diagrams", weight_percentage=100.0, last_asked_year=None),
        ],
        total_question_count=1,
        must_include_topics=["UML Diagrams"],
    )
    dto = QuestionDTO(
        question_text="Which UML diagram models interactions over time?",
        question_type="TEST",
        correct_answer="Sequence Diagram",
        choices=["Sequence Diagram", "Class Diagram", "Use Case Diagram", "State Diagram"],
        topic="Class Diagram",
        parameters={},
        solution_steps=["Determine which diagram captures ordered object interactions."],
        constraints=[],
        red_herrings=[],
        target_topics=["Sequence Diagram"],
        difficulty_level=5,
        bloom_taxonomy_level="understand",
        has_red_herring=False,
    )

    mapped = generator._safe_map_questions(  # noqa: SLF001
        dto_list=[dto],
        fallback_topic="UML Diagrams",
        fallback_difficulty_level=5,
        stage_label="unit_alias_bridge_uml",
        blueprint=blueprint,
    )

    assert len(mapped) == 1
    assert mapped[0].topic == "UML Diagrams"
    assert mapped[0].target_topics == ["UML Diagrams"]


def test_generator_topical_filter_allows_explicit_python_syllabus() -> None:
    """Topical filter should allow Python questions when syllabus explicitly includes Python."""

    provider = _RepeatingQuestionProvider()
    generator = _build_question_generator(provider=provider)
    blueprint = ExamBlueprint(
        format=ExamFormat.TEST,
        subject=SubjectType.SOFTWARE,
        difficulty_distribution={5: 1},
        topic_weights=[
            TopicWeight(topic_name="Python Syntax", weight_percentage=100.0, last_asked_year=None),
        ],
        total_question_count=1,
        must_include_topics=["Python Syntax"],
    )
    dto = QuestionDTO(
        question_text="What does list comprehension syntax do in Python?",
        question_type="TEST",
        correct_answer="It creates a new list using an expression.",
        choices=[
            "It creates a new list using an expression.",
            "It defines a class method.",
            "It configures a regex pattern.",
            "It performs JavaScript hoisting.",
        ],
        topic="Python Syntax",
        parameters={},
        solution_steps=["Identify Python-specific syntax feature."],
        constraints=[],
        red_herrings=[],
        target_topics=["Python Syntax"],
        difficulty_level=5,
        bloom_taxonomy_level="understand",
        has_red_herring=False,
    )

    mapped = generator._safe_map_questions(  # noqa: SLF001
        dto_list=[dto],
        fallback_topic="Python Syntax",
        fallback_difficulty_level=5,
        stage_label="unit_topical_filter_allow",
        blueprint=blueprint,
    )

    assert len(mapped) == 1
    assert mapped[0].topic == "Python Syntax"


def test_safe_unwrap_single_item_correct_answer_list_before_dto_validation() -> None:
    """Single-item list correct_answer should be safely unwrapped before DTO parse."""

    provider = _RepeatingQuestionProvider()
    generator = _build_question_generator(provider=provider)
    blueprint = _build_single_question_blueprint()
    raw_payload = {
        "question_text": "Which principle reduces coupling in software design?",
        "question_type": "TEST",
        "correct_answer": ["Encapsulation"],
        "choices": ["Encapsulation", "Regex", "Quick Sort", "Hoisting"],
        "topic": "software design",
        "parameters": {},
        "solution_steps": ["Choose the software-design principle that hides internals."],
        "constraints": [],
        "red_herrings": [],
        "target_topics": ["software design"],
        "difficulty_level": 5,
        "bloom_taxonomy_level": "understand",
        "has_red_herring": False,
    }

    mapped = generator._safe_map_questions(  # noqa: SLF001
        dto_list=[raw_payload],
        fallback_topic="software design",
        fallback_difficulty_level=5,
        stage_label="unit_nested_mcq_unwrap_answer",
        blueprint=blueprint,
    )

    assert len(mapped) == 1
    assert mapped[0].correct_answer == "Encapsulation"


def test_safe_flatten_nested_choices_with_label_layer_before_dto_validation() -> None:
    """Nested choices should be flattened when second list is only label markers."""

    provider = _RepeatingQuestionProvider()
    generator = _build_question_generator(provider=provider)
    blueprint = _build_single_question_blueprint()
    raw_payload = {
        "question_text": "Which artifact best captures interactions over time?",
        "question_type": "TEST",
        "correct_answer": ["Sequence Diagram"],
        "choices": [
            ["Sequence Diagram", "Class Diagram", "Use Case Diagram", "Activity Diagram"],
            ["A", "B", "C", "D"],
        ],
        "topic": "software design",
        "parameters": {},
        "solution_steps": ["Pick the UML artifact that orders messages chronologically."],
        "constraints": [],
        "red_herrings": [],
        "target_topics": ["software design"],
        "difficulty_level": 5,
        "bloom_taxonomy_level": "understand",
        "has_red_herring": False,
    }

    mapped = generator._safe_map_questions(  # noqa: SLF001
        dto_list=[raw_payload],
        fallback_topic="software design",
        fallback_difficulty_level=5,
        stage_label="unit_nested_mcq_flatten_choices",
        blueprint=blueprint,
    )

    assert len(mapped) == 1
    assert mapped[0].choices == [
        "Sequence Diagram",
        "Class Diagram",
        "Use Case Diagram",
        "Activity Diagram",
    ]
    assert mapped[0].correct_answer == "Sequence Diagram"


def test_reject_ambiguous_nested_mcq_payload_before_dto_validation() -> None:
    """Ambiguous nested MCQ structures should be rejected before DTO validation."""

    provider = _RepeatingQuestionProvider()
    generator = _build_question_generator(provider=provider)
    blueprint = _build_single_question_blueprint()
    raw_payload = {
        "question_text": "Match each principle with its description.",
        "question_type": "TEST",
        "correct_answer": ["A", "C"],
        "choices": [
            ["Encapsulation", "Hides internal state"],
            ["Coupling", "Degree of dependency"],
        ],
        "topic": "software design",
        "parameters": {},
        "solution_steps": ["Match each left item to the right-side description."],
        "constraints": [],
        "red_herrings": [],
        "target_topics": ["software design"],
        "difficulty_level": 5,
        "bloom_taxonomy_level": "understand",
        "has_red_herring": False,
    }

    mapped = generator._safe_map_questions(  # noqa: SLF001
        dto_list=[raw_payload],
        fallback_topic="software design",
        fallback_difficulty_level=5,
        stage_label="unit_nested_mcq_ambiguous",
        blueprint=blueprint,
    )

    assert mapped == []
    assert any(
        "nested choices payload" in reason.lower()
        for reason in generator._recent_structural_reject_reasons  # noqa: SLF001
    )


def test_reject_multi_item_correct_answer_list_to_preserve_test_schema() -> None:
    """Multi-item correct_answer list should be rejected to preserve strict TEST schema."""

    provider = _RepeatingQuestionProvider()
    generator = _build_question_generator(provider=provider)
    blueprint = _build_single_question_blueprint()
    raw_payload = {
        "question_text": "Select all that apply: Which are UML diagrams?",
        "question_type": "TEST",
        "correct_answer": ["Sequence Diagram", "Class Diagram"],
        "choices": ["Sequence Diagram", "Class Diagram", "Regex", "Quick Sort"],
        "topic": "software design",
        "parameters": {},
        "solution_steps": ["Identify all valid UML artifacts."],
        "constraints": [],
        "red_herrings": [],
        "target_topics": ["software design"],
        "difficulty_level": 5,
        "bloom_taxonomy_level": "understand",
        "has_red_herring": False,
    }

    mapped = generator._safe_map_questions(  # noqa: SLF001
        dto_list=[raw_payload],
        fallback_topic="software design",
        fallback_difficulty_level=5,
        stage_label="unit_nested_mcq_multi_answer",
        blueprint=blueprint,
    )

    assert mapped == []
    assert any(
        "list-valued correct_answer" in reason.lower()
        for reason in generator._recent_structural_reject_reasons  # noqa: SLF001
    )


def test_generate_questions_with_result_returns_validation_truth(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Structured generation result should include real validation outcomes."""

    monkeypatch.setenv("LOCAL_LLM_FAST_MODE", "true")
    provider = _RepeatingQuestionProvider()
    generator = _build_question_generator(provider=provider)

    result = asyncio.run(
        generator.generate_questions_with_result(
            blueprint=_build_single_question_blueprint(),
            user_id="result-user",
            source_context_text="software syllabus",
            record_feedback=False,
            skip_validation=False,
        )
    )

    assert len(result.questions) == 1
    assert len(result.validation_outcomes) == 1
    assert result.validation_outcomes[0].validation_result.is_valid is True
    assert result.validation_outcomes[0].passed_quality_gate is True
    assert result.partial_output is False


def test_generator_structural_screen_rejects_invalid_test_and_code_dtos() -> None:
    """Generator pre-map structural screen should reject obvious invalid DTOs."""

    provider = _RepeatingQuestionProvider()
    generator = _build_question_generator(provider=provider)

    invalid_test_dto = QuestionDTO(
        question_text="Which UML diagram shows dynamic behavior?",
        question_type="TEST",
        correct_answer="Statechart Diagram",
        choices=["Class Diagram", "Use Case Diagram", "Sequence Diagram", "Activity Diagram"],
        topic="UML",
        parameters={},
        solution_steps=["Check the option list."],
        constraints=[],
        red_herrings=[],
        target_topics=["UML"],
        difficulty_level=5,
        bloom_taxonomy_level="understand",
        has_red_herring=False,
    )
    invalid_code_dto = QuestionDTO(
        question_text="Implement BFS traversal.",
        question_type="CODE",
        correct_answer="",
        choices=None,
        topic="Algorithms",
        parameters={},
        solution_steps=["Use queue-based traversal."],
        constraints=[],
        red_herrings=[],
        target_topics=["Algorithms"],
        difficulty_level=5,
        bloom_taxonomy_level="apply",
        has_red_herring=False,
    )

    test_ok, test_reasons = generator._screen_question_dto_structure(invalid_test_dto)  # noqa: SLF001
    code_ok, code_reasons = generator._screen_question_dto_structure(invalid_code_dto)  # noqa: SLF001

    assert test_ok is False
    assert any("correct_answer must exactly match one provided choice" in reason for reason in test_reasons)
    assert code_ok is False
    assert any("non-empty correct_answer" in reason for reason in code_reasons)


def test_generate_questions_skip_validation_under_production_fails(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Under-production should not be returned as successful full generation."""

    monkeypatch.setenv("LOCAL_LLM_FAST_MODE", "true")
    provider = _RepeatingQuestionProvider()
    generator = _build_question_generator(provider=provider)

    with pytest.raises(QuestionGenerationError):
        asyncio.run(
            generator.generate_questions(
                blueprint=_build_blueprint(),
                user_id="strict-user",
                source_context_text="software syllabus",
                record_feedback=False,
                skip_validation=True,
            )
        )

    assert provider.question_calls >= 2
