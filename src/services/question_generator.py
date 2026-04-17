"""Question generation service that produces schema-validated exam questions."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Mapping

from src.core.llm_interface import BaseLLMProvider
from src.dto import QuestionDTO, QuestionListDTO, QuestionSkeletonDTO, QuestionSkeletonListDTO
from src.mappers import map_question, map_skeleton
from src.memory import GenerationFeedback
from src.models.domain import ExamBlueprint, Question, QuestionSkeleton, QuestionType, SubjectType, TopicWeight
from src.orchestration import LLMOrchestrator
from src.prompts.question_prompt import (
    build_question_completion_prompt,
    build_question_fix_prompt,
    build_question_prompt,
    build_question_regeneration_prompt,
    build_skeleton_prompt,
)
from src.services.context_retriever import ContextRetriever
from src.services.adaptive_engine import AdaptiveEngine
from src.services.analytics_service import AnalyticsService
from src.services.feedback_service import FeedbackService
from src.services.student_model import StudentModel
from src.services.question_validator import QuestionValidator, ValidationResult
from src.services.reward_service import RewardService
from src.subjects import BaseSubjectStrategy, DynamicRules, get_subject_strategy

LOGGER = logging.getLogger(__name__)
_CONFIDENCE_THRESHOLD = 0.0
_FAST_MODE_CONTEXT_LIMIT = 1000
_MAX_RECOVERY_ATTEMPTS_CAP = 24
_RECOVERY_STALL_LIMIT = 4
_RECOVERY_BATCH_SIZE = 10
_TARGETED_RECOVERY_BATCH_SIZE = 5
_DEFAULT_GENERATION_DEADLINE_SECONDS = 600.0
_DEFAULT_VALIDATION_TIMEOUT_SECONDS = 60.0
_DEFAULT_VALIDATION_CONCURRENCY = 1
_DEFAULT_GENERATION_CALL_TIMEOUT_SECONDS = 540.0
_DEFAULT_QUESTION_ORCHESTRATOR_RETRIES = 3
_MISSING_RECOVERY_MAX_RETRIES = 2
CHUNK_SIZE = 5
_STRUCTURAL_SURROUNDING_QUOTE_CHARS: str = "\"'`“”‘’«»‹›"
_STRUCTURAL_TRAILING_PUNCTUATION_RE = re.compile(r"[.,;:!?]+$")
_STRUCTURAL_LEADING_CHOICE_LABEL_RE = re.compile(
    r"^\s*(?:option|choice|şık|secenek)?\s*(?:[A-D]|[1-9][0-9]*)[\).:\-]\s*",
    re.IGNORECASE,
)
_STRUCTURAL_ANSWER_PREFIX_RE = re.compile(
    r"^\s*(?:answer|correct answer|doğru cevap)\s*[:\-]\s*",
    re.IGNORECASE,
)
_MAX_REGEN_REJECTION_REASON_COUNT = 24
_CHOICE_TEXT_PREFERRED_KEYS: tuple[str, ...] = ("text", "label", "description", "value", "name")
_TOPIC_TOKEN_RE = re.compile(r"[a-z0-9çğıöşü]+")
_TOPIC_NON_ALNUM_RE = re.compile(r"[^a-z0-9çğıöşü\s]")
_TOPIC_MULTI_SPACE_RE = re.compile(r"\s+")
_TOPICAL_DRIFT_GENERIC_TOKENS: set[str] = {
    "software",
    "engineering",
    "system",
    "systems",
    "development",
    "design",
    "method",
    "methods",
}
_CANONICAL_TOPIC_ALIAS_MAP: dict[str, str] = {
    "uml diagram": "uml",
    "uml diagrams": "uml",
}
_ACRONYM_UPPER_TOKENS: set[str] = {"ai", "api", "cpu", "gpu", "html", "json", "ml", "nlp", "oop", "os", "sql", "ui", "uml", "ux", "xml"}
_TOPICAL_DRIFT_DOMAIN_PATTERNS: dict[str, re.Pattern[str]] = {
    "generic_programming": re.compile(r"\b(generic programming|programming basics|coding basics)\b", re.IGNORECASE),
    "data_structures": re.compile(
        r"\b(data structures?|linked list|stack|queue|binary tree|hash table|hashmap|heap)\b",
        re.IGNORECASE,
    ),
    "regex": re.compile(r"\b(regex|regular expression)\b", re.IGNORECASE),
    "python_syntax": re.compile(
        r"\b(python|list comprehension|indentation|pep ?8|__name__)\b",
        re.IGNORECASE,
    ),
    "javascript_syntax": re.compile(
        r"\b(javascript|js\b|this keyword|hoisting|event loop)\b",
        re.IGNORECASE,
    ),
    "sorting_searching": re.compile(
        r"\b(binary search|linear search|bubble sort|quick ?sort|merge sort|sorting|searching)\b",
        re.IGNORECASE,
    ),
}
_MCQ_LABEL_MARKER_RE = re.compile(
    r"^(?:[A-D]|[1-9]|option\s*[A-D]|choice\s*[A-D]|label\s*[A-D])[\).:\-]?$",
    re.IGNORECASE,
)
_MCQ_INLINE_SPLIT_RE = re.compile(r"(?:^|\s)(?:[A-D]|[1-9])[\).:\-]\s*")
_MULTI_SELECT_OR_MATCHING_TEXT_RE = re.compile(
    r"\b(select all|choose all|all that apply|multiple answers|multi-select|match the following|matching)\b",
    re.IGNORECASE,
)
_MCQ_STYLE_DISALLOWED_KEYS: set[str] = {
    "answer_key",
    "answer_keys",
    "correct_answers",
    "option_groups",
    "grouped_options",
    "matching_pairs",
    "pairs",
    "matches",
}
_SAFE_TOPIC_ALIAS_CANDIDATES: dict[str, tuple[str, ...]] = {
    "design patterns": ("software design principles",),
    "design pattern": ("software design principles",),
    "design patterns solid": ("software design principles",),
    "design_patterns": ("software design principles",),
    "singleton": ("software design principles",),
    "singleton pattern": ("software design principles",),
    "factory": ("software design principles",),
    "factory pattern": ("software design principles",),
    "factory method": ("software design principles",),
    "adapter pattern": ("software design principles",),
    "decorator pattern": ("software design principles",),
    "observer": ("software design principles",),
    "observer pattern": ("software design principles",),
    "strategy": ("software design principles",),
    "strategy pattern": ("software design principles",),
    "dependency inversion": ("software design principles", "software engineering fundamentals"),
    "dependency inversion principle": ("software design principles", "software engineering fundamentals"),
    "dip": ("software design principles",),
    "srp": ("software design principles",),
    "ocp": ("software design principles",),
    "lsp": ("software design principles",),
    "lsp principle": ("software design principles",),
    "lsp_principle": ("software design principles",),
    "liskov substitution principle": ("software design principles",),
    "liskov_substitution_principle": ("software design principles",),
    "isp": ("software design principles",),
    "isp principle": ("software design principles",),
    "isp_principle": ("software design principles",),
    "interface segregation principle": ("software design principles",),
    "interface_segregation_principle": ("software design principles",),
    "design patterns singleton": ("software design principles",),
    "factory method pattern": ("software design principles",),
    "object oriented programming": ("software design principles", "software engineering fundamentals"),
    "object oriented design": ("software design principles", "software engineering fundamentals"),
    "oop": ("software design principles", "software engineering fundamentals"),
    "solid": ("software design principles", "software engineering fundamentals"),
    "solid principles": ("software design principles", "software engineering fundamentals"),
    "requirements engineering": ("requirements analysis",),
    "requirement engineering": ("requirements analysis",),
    "requirement analysis": ("requirements analysis",),
    "requirements elicitation": ("requirements analysis",),
    "requirements specification": ("requirements analysis",),
    "srs": ("requirements analysis",),
    "use case modeling": ("requirements analysis", "uml"),
    "user stories": ("requirements analysis",),
    "acceptance criteria": ("requirements analysis",),
    "unit testing": ("testing",),
    "integration testing": ("testing",),
    "regression testing": ("testing",),
    "test automation": ("testing",),
    "software testing": ("testing",),
    "test coverage": ("testing",),
    "quality assurance": ("testing",),
    "sdlc": ("software engineering fundamentals",),
    "software lifecycle": ("software engineering fundamentals",),
    "software life cycle": ("software engineering fundamentals",),
    "software process": ("software engineering fundamentals",),
    "agile": ("agile methods", "software engineering fundamentals"),
    "scrum": ("agile methods", "software engineering fundamentals"),
    "kanban": ("agile methods", "software engineering fundamentals"),
    "sprint planning": ("agile methods",),
    "retrospective": ("agile methods",),
    "version control": ("version control",),
    "git": ("version control",),
    "git branching": ("version control",),
    "branching strategy": ("version control",),
    "merge conflicts": ("version control",),
    "pull request": ("version control",),
    "software maintenance": ("software maintenance",),
    "refactoring": ("software maintenance", "software design principles"),
    "technical debt": ("software maintenance",),
    "class diagram": ("uml",),
    "sequence diagram": ("uml",),
    "use case diagram": ("uml",),
    "activity diagram": ("uml",),
    "state diagram": ("uml",),
    "uml class diagram": ("uml",),
    "uml sequence diagram": ("uml",),
    "uml use case diagram": ("uml",),
}


@dataclass(slots=True)
class _AllowedTopicProfile:
    """Allowed topical scope profile for generator-side drift screening."""

    canonical_topics: set[str]
    allowed_tokens: set[str]
    display_topics: list[str]
    canonical_topic_display_map: dict[str, str]
    safe_alias_to_canonical_topic: dict[str, str]
    explicitly_allowed_domains: set[str]


class QuestionGenerationError(Exception):
    """Raised when question generation fails."""

    def __init__(self, message: str, context: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.context = context or {}


@dataclass(slots=True)
class _FixLoopResult:
    """Internal container for fix-loop execution outcomes.

    Attributes:
        questions: Revalidated and accepted fixed questions.
        validation_outcomes: Validation outcomes for all fixed-question
            candidates (accepted or rejected).
        llm_returned_question_count: Number of DTO questions returned by LLM.
        mapped_question_count: Number of DTO questions mapped to domain model.
        valid_question_count: Number of fixed questions that passed validation.
    """

    questions: list[Question]
    validation_outcomes: list["QuestionValidationOutcome"]
    llm_returned_question_count: int
    mapped_question_count: int
    valid_question_count: int


@dataclass(slots=True)
class QuestionValidationOutcome:
    """Validation outcome record for one generated question."""

    question: Question
    validation_result: ValidationResult
    was_fixed: bool
    origin: str
    passed_quality_gate: bool


@dataclass(slots=True)
class QuestionGenerationResult:
    """Structured output of question generation with validation diagnostics."""

    questions: list[Question]
    validation_outcomes: list[QuestionValidationOutcome]
    fix_loop_attempted: bool
    regeneration_used: bool
    partial_output: bool


@dataclass(slots=True)
class _CoverageSnapshot:
    """Deterministic blueprint-coverage snapshot for one question batch."""

    total_expected_count: int
    total_actual_count: int
    missing_total_count: int
    expected_topic_counts: dict[str, int]
    actual_topic_counts: dict[str, int]
    missing_topic_counts: dict[str, int]
    excess_topic_counts: dict[str, int]
    expected_difficulty_counts: dict[int, int]
    actual_difficulty_counts: dict[int, int]
    missing_difficulty_counts: dict[int, int]
    excess_difficulty_counts: dict[int, int]
    topic_display_names: dict[str, str]


@dataclass(slots=True)
class _RegenerationTargetBatch:
    """Targeted regeneration batch plan derived from current coverage gaps."""

    target_count: int
    focus_label: str
    missing_topic_targets: dict[str, int]
    missing_difficulty_targets: dict[int, int]


class QuestionGenerator:
    """Service that generates `Question` objects from an `ExamBlueprint`."""

    def __init__(
        self,
        llm_provider: BaseLLMProvider,
        context_retriever: ContextRetriever,
        feedback_service: FeedbackService,
        analytics_service: AnalyticsService,
        adaptive_engine: AdaptiveEngine,
    ) -> None:
        """Initialize service dependencies.

        Args:
            llm_provider: Provider implementing structured output generation.
            context_retriever: Retrieval service for RAG context injection.
            feedback_service: Feedback memory service for adaptive behavior.
            analytics_service: Deterministic analytics engine.
            adaptive_engine: Adaptive topic/difficulty decision engine.
        """

        self._orchestrator = LLMOrchestrator(
            llm_provider=llm_provider,
            max_retries=self._resolve_orchestrator_max_retries(),
        )
        self._question_validator = QuestionValidator(llm_provider=llm_provider)
        self._context_retriever = context_retriever
        self._feedback_service = feedback_service
        self._analytics_service = analytics_service
        self._adaptive_engine = adaptive_engine
        self._reward_service = RewardService()
        self._student_model = StudentModel(
            feedback_service=feedback_service,
            analytics_service=analytics_service,
        )
        self._recent_structural_reject_reasons: list[str] = []

    async def generate_questions_stream(
        self,
        blueprint: ExamBlueprint,
        user_id: str,
        source_context_text: str | None = None,
        record_feedback: bool = True,
        skip_validation: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        """Generate questions as SSE-ready payloads from deep streaming core."""

        async for event in self._generate_questions_core_stream(
            blueprint=blueprint,
            user_id=user_id,
            source_context_text=source_context_text,
            record_feedback=record_feedback,
            skip_validation=skip_validation,
        ):
            event_type = str(event.get("type", "")).strip().lower()
            if event_type == "question":
                question = event.get("question")
                if isinstance(question, Question):
                    yield {
                        "type": "question",
                        "chunk_index": int(event.get("chunk_index", 0)),
                        "data": question.model_dump(mode="json"),
                    }
                continue
            if event_type == "generation_metadata":
                metadata = event.get("data")
                if isinstance(metadata, dict):
                    yield {"type": "generation_metadata", "data": metadata}
                continue
            if event_type == "chunk_error":
                yield {
                    "type": "chunk_error",
                    "chunk_index": int(event.get("chunk_index", 0)),
                    "error": str(event.get("error", "")),
                }

    async def _generate_questions_core_stream(
        self,
        blueprint: ExamBlueprint,
        user_id: str,
        source_context_text: str | None = None,
        record_feedback: bool = True,
        skip_validation: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        """Deep streaming core that yields accepted questions immediately."""

        self._recent_structural_reject_reasons = []
        if skip_validation and record_feedback:
            LOGGER.warning(
                (
                    "record_feedback=True requested with skip_validation=True. "
                    "Disabling feedback persistence because no real validation outputs are available."
                )
            )
            record_feedback = False

        strategy = get_subject_strategy(blueprint.subject)
        fast_mode_enabled = self._is_local_llm_fast_mode_enabled()
        generation_deadline = time.monotonic() + self._resolve_generation_deadline_seconds()
        self._log_performance_snapshot(
            blueprint=blueprint,
            stage_label="pre_generation",
            user_id=user_id,
        )
        next_question_plan = self._adaptive_engine.get_next_question_plan(user_id=user_id)
        selected_topic = self._extract_plan_topic(next_question_plan=next_question_plan)
        selected_difficulty = self._extract_plan_difficulty(next_question_plan=next_question_plan)
        topic_exploration = self._extract_plan_bool(
            next_question_plan=next_question_plan,
            key="topic_exploration",
        )
        difficulty_exploration = self._extract_plan_bool(
            next_question_plan=next_question_plan,
            key="difficulty_exploration",
        )
        adaptive_topic_order, weak_topics, strong_topics, revisit_topics = self._build_adaptive_topic_order(
            blueprint=blueprint,
            user_id=user_id,
            prioritized_topic=selected_topic,
        )
        learning_velocity = self._analytics_service.get_learning_velocity(
            topic=selected_topic,
            user_id=user_id,
        )
        effective_blueprint = self._build_mastery_adapted_blueprint(
            blueprint=blueprint,
            weak_topics=weak_topics,
            strong_topics=strong_topics,
            user_id=user_id,
        )
        generation_blueprint = effective_blueprint
        effective_question_count = int(generation_blueprint.total_question_count)
        dynamic_rules = strategy.adapt_to_context(
            blueprint=effective_blueprint,
            performance_provider=self._feedback_service,
            user_id=user_id,
        )
        average_confidence = self._feedback_service.get_average_confidence(user_id=user_id)
        weighted_difficulty_readiness = self._weighted_difficulty_readiness(
            blueprint=blueprint,
            user_id=user_id,
        )
        self._augment_dynamic_rules_with_student_model(
            dynamic_rules=dynamic_rules,
            weak_topics=weak_topics,
            strong_topics=strong_topics,
            average_confidence=average_confidence,
            weighted_difficulty_readiness=weighted_difficulty_readiness,
            revisit_topics=revisit_topics,
            difficulty_recommendation=selected_difficulty,
            learning_velocity=learning_velocity,
            selected_topic=selected_topic,
            topic_exploration=topic_exploration,
            difficulty_exploration=difficulty_exploration,
        )
        subject_generation_rules = strategy.build_generation_rules()
        subject_prompt_style = strategy.build_prompt_style()
        context_materials = self._retrieve_context_for_blueprint(
            blueprint=generation_blueprint,
            strategy=strategy,
            dynamic_rules=dynamic_rules,
            adaptive_topic_order=adaptive_topic_order,
            weak_topics=weak_topics,
            strong_topics=strong_topics,
            source_context_text=source_context_text,
        )
        fallback_topic = self._top_topic_name(generation_blueprint.topic_weights)
        fallback_difficulty_level = self._dominant_difficulty_level(generation_blueprint)
        prompt_context = self._trim_context_for_fast_mode(
            context_materials=context_materials,
            fast_mode_enabled=fast_mode_enabled,
        )
        skeleton_topic_profile = self._build_allowed_topic_profile(blueprint=generation_blueprint)
        seen_question_keys: set[str] = set()
        generated_question_count = 0
        fix_loop_attempted = False
        regeneration_used = False
        selected_level = (
            selected_difficulty
            if selected_difficulty in generation_blueprint.difficulty_distribution
            else (
                self._dominant_difficulty_level(generation_blueprint)
                if self._dominant_difficulty_level(generation_blueprint) is not None
                else 5
            )
        )

        async def _process_candidate(
            candidate_question: Question,
            *,
            origin_label: str,
            enforced_topic: str | None = None,
            enforced_difficulty: int | None = None,
            enforced_question_type: QuestionType | None = None,
        ) -> tuple[Question | None, QuestionValidationOutcome | None, list[QuestionValidationOutcome], bool, bool]:
            local_fix_loop_attempted = False
            local_regeneration_used = False
            rejected_outcomes: list[QuestionValidationOutcome] = []

            if enforced_topic is not None:
                candidate_question.topic = enforced_topic
            if enforced_difficulty is not None:
                candidate_question.difficulty_level = int(enforced_difficulty)
            if enforced_question_type is not None:
                candidate_question.question_type = enforced_question_type

            if skip_validation:
                return candidate_question, None, rejected_outcomes, local_fix_loop_attempted, local_regeneration_used

            initial_validation = await self._evaluate_questions(
                questions=[candidate_question],
                subject=blueprint.subject,
                dynamic_rules=dynamic_rules,
                was_fixed=False,
                user_id=user_id,
                record_feedback=record_feedback,
            )
            initial_result = initial_validation[0]
            initial_outcome = self._build_validation_outcomes(
                questions=[candidate_question],
                validations=[initial_result],
                was_fixed=False,
                origin=origin_label,
            )[0]
            if initial_outcome.passed_quality_gate:
                return candidate_question, initial_outcome, rejected_outcomes, local_fix_loop_attempted, local_regeneration_used

            rejected_outcomes.append(initial_outcome)
            local_fix_loop_attempted = True
            local_regeneration_used = True

            repaired_question = await self.repair_question(
                broken_question_dict=self._question_to_repair_payload(candidate_question),
                validation_reasons=self._build_repair_reasons_from_validation(
                    validation_result=initial_result
                ),
                blueprint=generation_blueprint,
                fallback_topic=fallback_topic,
                fallback_difficulty_level=fallback_difficulty_level,
                generation_deadline=generation_deadline,
            )
            if repaired_question is None:
                return None, None, rejected_outcomes, local_fix_loop_attempted, local_regeneration_used

            if enforced_topic is not None:
                repaired_question.topic = enforced_topic
            if enforced_difficulty is not None:
                repaired_question.difficulty_level = int(enforced_difficulty)
            if enforced_question_type is not None:
                repaired_question.question_type = enforced_question_type

            repaired_validation = await self._evaluate_questions(
                questions=[repaired_question],
                subject=blueprint.subject,
                dynamic_rules=dynamic_rules,
                was_fixed=True,
                user_id=user_id,
                record_feedback=record_feedback,
            )
            repaired_result = repaired_validation[0]
            repaired_outcome = self._build_validation_outcomes(
                questions=[repaired_question],
                validations=[repaired_result],
                was_fixed=True,
                origin="repaired",
            )[0]
            if repaired_outcome.passed_quality_gate:
                return repaired_question, repaired_outcome, rejected_outcomes, local_fix_loop_attempted, local_regeneration_used

            rejected_outcomes.append(repaired_outcome)
            return None, None, rejected_outcomes, local_fix_loop_attempted, local_regeneration_used

        chunk_sizes = self._build_missing_count_chunks(
            missing_count=effective_question_count,
            chunk_size=CHUNK_SIZE,
        )
        for chunk_index, chunk_size in enumerate(chunk_sizes, start=1):
            if generated_question_count >= effective_question_count:
                break
            if time.monotonic() >= generation_deadline:
                break

            requested_count = min(chunk_size, effective_question_count - generated_question_count)
            chunk_blueprint = generation_blueprint.model_copy(
                update={
                    "total_question_count": int(requested_count),
                    "difficulty_distribution": {int(selected_level): int(requested_count)},
                }
            )
            skeleton_prompt_payload = build_skeleton_prompt(
                blueprint=chunk_blueprint,
                context_materials=prompt_context,
                subject_generation_rules=subject_generation_rules,
                prompt_style=subject_prompt_style,
                dynamic_rules=dynamic_rules,
                effective_question_count=requested_count,
            )

            try:
                initial_call_timeout_seconds = self._resolve_generation_call_timeout_seconds(
                    generation_deadline=generation_deadline,
                )
                skeleton_result_dto = await self._orchestrator.call(
                    prompt=skeleton_prompt_payload.prompt,
                    system_instruction=skeleton_prompt_payload.system_instruction,
                    response_model=QuestionSkeletonListDTO,
                    fallback_model=None,
                    timeout_seconds=initial_call_timeout_seconds,
                    call_purpose=f"skeleton_generation_chunk_{chunk_index}",
                )
            except (ValueError, RuntimeError) as exc:
                regeneration_used = True
                yield {
                    "type": "chunk_error",
                    "chunk_index": chunk_index,
                    "error": str(exc),
                }
                continue

            if skeleton_result_dto.skeletons is None:
                if not skeleton_result_dto.questions:
                    regeneration_used = True
                    yield {
                        "type": "chunk_error",
                        "chunk_index": chunk_index,
                        "error": "No valid generation payloads found.",
                    }
                    continue

                for legacy_item in skeleton_result_dto.questions:
                    if generated_question_count >= effective_question_count:
                        break
                    mapped_candidates = self._safe_map_questions(
                        dto_list=[legacy_item],
                        fallback_topic=fallback_topic,
                        fallback_difficulty_level=fallback_difficulty_level,
                        stage_label=f"legacy_chunk_{chunk_index}",
                        blueprint=generation_blueprint,
                    )
                    for mapped_candidate in mapped_candidates:
                        accepted_question, passed_outcome, rejected_outcomes, local_fix, local_regen = (
                            await _process_candidate(
                                mapped_candidate,
                                origin_label="legacy_initial",
                            )
                        )
                        if local_fix:
                            fix_loop_attempted = True
                        if local_regen:
                            regeneration_used = True
                        for rejected_outcome in rejected_outcomes:
                            yield {
                                "type": "validation_outcome",
                                "validation_outcome": rejected_outcome,
                            }
                        if accepted_question is None:
                            continue
                        question_key = " ".join(
                            accepted_question.question_text.strip().lower().split()
                        )
                        if question_key in seen_question_keys:
                            continue
                        seen_question_keys.add(question_key)
                        generated_question_count += 1
                        yield {
                            "type": "question",
                            "chunk_index": chunk_index,
                            "question": accepted_question,
                            "validation_outcome": passed_outcome,
                        }
                continue

            for slot_index, skeleton_item in enumerate(skeleton_result_dto.skeletons):
                if generated_question_count >= effective_question_count:
                    break
                try:
                    if isinstance(skeleton_item, QuestionSkeletonDTO):
                        skeleton_dto = skeleton_item
                    elif isinstance(skeleton_item, dict):
                        skeleton_dto = QuestionSkeletonDTO.model_validate(skeleton_item)
                    else:
                        continue
                    skeleton = map_skeleton(skeleton_dto)
                except ValueError:
                    continue

                if skeleton_topic_profile is not None:
                    self._normalize_skeleton_topics_with_alias_bridge(
                        skeletons=[skeleton],
                        allowed_topic_profile=skeleton_topic_profile,
                        force_test_question_type=(generation_blueprint.format.value == "test"),
                    )

                slot_attempts = 0
                max_slot_attempts = 5
                prior_rejection_reasons: list[str] = []
                while slot_attempts < max_slot_attempts and generated_question_count < effective_question_count:
                    slot_attempts += 1
                    slot_call_timeout_seconds = self._resolve_generation_call_timeout_seconds(
                        generation_deadline=generation_deadline,
                    )
                    completion_prompt = build_question_completion_prompt(
                        skeleton=skeleton,
                        blueprint=chunk_blueprint,
                        context_materials=prompt_context,
                        subject_generation_rules=subject_generation_rules,
                        prompt_style=subject_prompt_style,
                        dynamic_rules=dynamic_rules,
                        prior_rejection_reasons=prior_rejection_reasons,
                    )
                    try:
                        completion_dto = await self._orchestrator.call(
                            prompt=completion_prompt.prompt,
                            system_instruction=completion_prompt.system_instruction,
                            response_model=QuestionDTO,
                            fallback_model=None,
                            timeout_seconds=slot_call_timeout_seconds,
                            call_purpose=f"completion_chunk_{chunk_index}_slot_{slot_index}_attempt_{slot_attempts}",
                        )
                        mapped_question = map_question(
                            completion_dto,
                            fallback_topic=fallback_topic,
                            fallback_difficulty_level=fallback_difficulty_level,
                        )
                    except (ValueError, RuntimeError) as exc:
                        fix_loop_attempted = True
                        regeneration_used = True
                        prior_rejection_reasons.append(f"Structural error: {exc}")
                        continue

                    accepted_question, passed_outcome, rejected_outcomes, local_fix, local_regen = (
                        await _process_candidate(
                            mapped_question,
                            origin_label="initial",
                            enforced_topic=skeleton.topic,
                            enforced_difficulty=skeleton.difficulty_level,
                            enforced_question_type=skeleton.question_type,
                        )
                    )
                    if local_fix:
                        fix_loop_attempted = True
                    if local_regen:
                        regeneration_used = True
                    for rejected_outcome in rejected_outcomes:
                        yield {
                            "type": "validation_outcome",
                            "validation_outcome": rejected_outcome,
                        }
                        prior_rejection_reasons.append(rejected_outcome.validation_result.reasoning)
                    if accepted_question is None:
                        continue

                    question_key = " ".join(accepted_question.question_text.strip().lower().split())
                    if question_key in seen_question_keys:
                        break
                    seen_question_keys.add(question_key)
                    generated_question_count += 1
                    yield {
                        "type": "question",
                        "chunk_index": chunk_index,
                        "question": accepted_question,
                        "validation_outcome": passed_outcome,
                    }
                    break

        yield {
            "type": "generation_metadata",
            "data": {
                "is_partial_output": generated_question_count < effective_question_count,
                "expected_question_count": effective_question_count,
                "generated_question_count": generated_question_count,
                "fix_loop_attempted": fix_loop_attempted,
                "regeneration_used": regeneration_used,
            },
        }

    async def repair_question(
        self,
        broken_question_dict: dict[str, Any],
        validation_reasons: list[str],
        *,
        blueprint: ExamBlueprint | None = None,
        fallback_topic: str | None = None,
        fallback_difficulty_level: int | None = None,
        generation_deadline: float | None = None,
    ) -> Question | None:
        """Attempt to repair one rejected question payload via LLM.

        Args:
            broken_question_dict: Original rejected question payload.
            validation_reasons: Validation reasons that must be fixed.
            blueprint: Optional blueprint used for mapping/topic screens.
            fallback_topic: Fallback topic used during mapping.
            fallback_difficulty_level: Fallback difficulty used during mapping.
            generation_deadline: Optional monotonic deadline for timeout budget.

        Returns:
            Repaired and structurally mapped question when successful,
            otherwise `None`.
        """

        normalized_reasons = [
            reason.strip()
            for reason in validation_reasons
            if isinstance(reason, str) and reason.strip()
        ]
        if not normalized_reasons:
            normalized_reasons = ["Fix validation errors and return a valid question JSON object."]

        prompt_lines = [
            "You generated the following question JSON, but it failed validation.",
            "Fix only the listed errors and return exactly one corrected JSON object.",
            "Do not add markdown or explanation text.",
            "Validation errors:",
        ]
        prompt_lines.extend(f"- {reason}" for reason in normalized_reasons)
        prompt_lines.append("Broken question JSON:")
        prompt_lines.append(json.dumps(broken_question_dict, ensure_ascii=False))
        repair_prompt = "\n".join(prompt_lines)
        system_instruction = (
            "You are a strict JSON repair assistant for exam questions. "
            "Output only one JSON object that matches the question schema. "
            "CRITICAL RULE: For TEST questions, correct_answer must exactly match one item in choices."
        )

        try:
            repair_timeout_seconds = self._resolve_generation_call_timeout_seconds(
                generation_deadline=generation_deadline,
            )
            repaired_dto = await self._orchestrator.call(
                prompt=repair_prompt,
                system_instruction=system_instruction,
                response_model=QuestionDTO,
                fallback_model=None,
                timeout_seconds=repair_timeout_seconds,
                call_purpose="question_repair",
            )
            mapped_questions = self._safe_map_questions(
                dto_list=[repaired_dto],
                fallback_topic=fallback_topic,
                fallback_difficulty_level=fallback_difficulty_level,
                stage_label="smart_repair",
                blueprint=blueprint,
            )
            if not mapped_questions:
                return None
            return mapped_questions[0]
        except (ValueError, RuntimeError) as exc:
            LOGGER.warning("Smart repair failed: %s", exc)
            return None

    @staticmethod
    def _question_to_repair_payload(question: Question) -> dict[str, Any]:
        """Serialize domain question into repair-prompt payload."""

        payload = question.model_dump(mode="json")
        return {key: value for key, value in payload.items() if value is not None}

    @staticmethod
    def _build_repair_reasons_from_validation(validation_result: ValidationResult) -> list[str]:
        """Build concise repair reasons from one validation result."""

        reasons: list[str] = []
        reasoning_text = validation_result.reasoning.strip()
        if reasoning_text:
            reasons.append(reasoning_text)
        for fix in validation_result.suggested_fixes:
            if isinstance(fix, str):
                normalized = fix.strip()
                if normalized:
                    reasons.append(normalized)
        if not reasons:
            reasons.append("Fix all structural and semantic validation issues.")
        return list(dict.fromkeys(reasons))

    @staticmethod
    def _build_missing_count_chunks(missing_count: int, chunk_size: int = CHUNK_SIZE) -> list[int]:
        """Split missing count into bounded chunk sizes."""

        if missing_count <= 0:
            return []
        safe_chunk_size = max(1, int(chunk_size))
        chunks: list[int] = []
        remaining = int(missing_count)
        while remaining > 0:
            current = min(safe_chunk_size, remaining)
            chunks.append(current)
            remaining -= current
        return chunks

    async def _recover_missing_questions_after_slot_generation(
        self,
        blueprint: ExamBlueprint,
        generation_blueprint: ExamBlueprint,
        expected_question_count: int,
        current_questions: list[Question],
        current_validation_outcomes: list[QuestionValidationOutcome],
        context_materials: str,
        subject_generation_rules: list[str],
        prompt_style: str,
        dynamic_rules: DynamicRules,
        fallback_topic: str | None,
        fallback_difficulty_level: int | None,
        user_id: str,
        record_feedback: bool,
        skip_validation: bool,
        generation_deadline: float,
    ) -> tuple[list[Question], list[QuestionValidationOutcome], bool]:
        """Recover missing questions with bounded retry-for-missing loop.

        Args:
            blueprint: Original response blueprint used for coverage guidance.
            generation_blueprint: Internal generation blueprint for DTO mapping.
            expected_question_count: Target count required by generation flow.
            current_questions: Already accepted questions from slot generation.
            current_validation_outcomes: Validation outcomes accumulated so far.
            context_materials: Retrieved context passed to regeneration prompts.
            subject_generation_rules: Subject-specific generation guardrails.
            prompt_style: Prompt style hint passed to generation prompts.
            dynamic_rules: Dynamic rule bundle for generation/validation alignment.
            fallback_topic: Fallback topic used during mapping recovery.
            fallback_difficulty_level: Fallback difficulty used during mapping recovery.
            user_id: User id used by validation side-effects.
            record_feedback: Whether feedback writes are enabled.
            skip_validation: Whether validation loop is bypassed.
            generation_deadline: Monotonic hard deadline for full generation flow.

        Returns:
            Tuple of recovered question list, merged validation outcomes, and a
            boolean flag indicating whether recovery loop was attempted.
        """

        missing_count = expected_question_count - len(current_questions)
        if skip_validation or expected_question_count <= 0:
            return current_questions, current_validation_outcomes, False
        if missing_count <= 0:
            return current_questions, current_validation_outcomes, False

        max_recovery_attempts = 2
        recovery_attempted = False
        recovery_attempt = 0
        recovered_questions = self._deduplicate_questions(
            questions=list(current_questions),
            stage_label="missing_recovery_input",
        )
        recovered_outcomes = list(current_validation_outcomes)

        while missing_count > 0 and recovery_attempt < max_recovery_attempts:
            recovery_attempt += 1
            recovery_attempted = True

            if time.monotonic() >= generation_deadline:
                LOGGER.warning(
                    (
                        "Missing-question recovery stopped due to deadline. "
                        "attempt=%s/%s missing_count=%s expected=%s current=%s"
                    ),
                    recovery_attempt,
                    max_recovery_attempts,
                    missing_count,
                    expected_question_count,
                    len(recovered_questions),
                )
                break

            chunk_plan = self._build_missing_count_chunks(
                missing_count=missing_count,
                chunk_size=CHUNK_SIZE,
            )
            LOGGER.info(
                (
                    "Missing-question recovery attempt %s/%s started. "
                    "expected=%s current=%s missing=%s chunk_plan=%s"
                ),
                recovery_attempt,
                max_recovery_attempts,
                expected_question_count,
                len(recovered_questions),
                missing_count,
                chunk_plan,
            )
            deadline_exceeded = False
            for chunk_index, chunk_size in enumerate(chunk_plan, start=1):
                if missing_count <= 0:
                    break
                if time.monotonic() >= generation_deadline:
                    deadline_exceeded = True
                    LOGGER.warning(
                        (
                            "Missing-question recovery chunk stopped due to deadline. "
                            "attempt=%s/%s chunk=%s/%s current=%s expected=%s missing=%s"
                        ),
                        recovery_attempt,
                        max_recovery_attempts,
                        chunk_index,
                        len(chunk_plan),
                        len(recovered_questions),
                        expected_question_count,
                        missing_count,
                    )
                    break

                requested_count = min(chunk_size, missing_count)
                coverage_snapshot = self._evaluate_blueprint_coverage(
                    blueprint=blueprint,
                    questions=recovered_questions,
                )
                target_batch = self._build_regeneration_target_batch(
                    blueprint=blueprint,
                    coverage_snapshot=coverage_snapshot,
                    missing_count=requested_count,
                    stalled_attempts=0,
                )
                prompt_payload = build_question_regeneration_prompt(
                    blueprint=blueprint,
                    context_materials=context_materials,
                    additional_count=requested_count,
                    subject_generation_rules=subject_generation_rules,
                    prompt_style=prompt_style,
                    dynamic_rules=dynamic_rules,
                    existing_question_texts=[question.question_text for question in recovered_questions],
                    missing_topic_targets=target_batch.missing_topic_targets,
                    missing_difficulty_targets=target_batch.missing_difficulty_targets,
                    prior_rejection_reasons=self._recent_structural_reject_reasons,
                    target_batch_focus=target_batch.focus_label,
                )
                regeneration_timeout_seconds = self._resolve_generation_call_timeout_seconds(
                    generation_deadline=generation_deadline,
                )
                try:
                    regeneration_result_dto = await self._orchestrator.call(
                        prompt=prompt_payload.prompt,
                        system_instruction=prompt_payload.system_instruction,
                        response_model=QuestionListDTO,
                        fallback_model=None,
                        timeout_seconds=regeneration_timeout_seconds,
                        call_purpose=(
                            f"missing_recovery_attempt_{recovery_attempt}_chunk_{chunk_index}"
                        ),
                    )
                except (ValueError, RuntimeError) as exc:
                    LOGGER.warning(
                        (
                            "Missing-question recovery attempt %s/%s chunk %s/%s failed "
                            "during LLM orchestration: %s"
                        ),
                        recovery_attempt,
                        max_recovery_attempts,
                        chunk_index,
                        len(chunk_plan),
                        exc,
                    )
                    continue

                retry_result = await self._process_legacy_fallback(
                    legacy_questions=regeneration_result_dto.questions or [],
                    blueprint=generation_blueprint,
                    effective_question_count=requested_count,
                    fallback_topic=fallback_topic,
                    fallback_difficulty_level=fallback_difficulty_level,
                    user_id=user_id,
                    record_feedback=record_feedback,
                    dynamic_rules=dynamic_rules,
                    fast_mode_enabled=False,
                    skip_validation=False,
                    allow_missing_recovery=False,
                )
                recovered_outcomes.extend(retry_result.validation_outcomes)

                recovered_questions = self._deduplicate_questions(
                    questions=recovered_questions + retry_result.questions,
                    stage_label=(
                        f"missing_recovery_merge_{recovery_attempt}_chunk_{chunk_index}"
                    ),
                )
                if len(recovered_questions) > expected_question_count:
                    recovered_questions = recovered_questions[:expected_question_count]

                missing_count = expected_question_count - len(recovered_questions)
                LOGGER.info(
                    (
                        "Missing-question recovery chunk completed. "
                        "attempt=%s/%s chunk=%s/%s requested=%s added=%s "
                        "current=%s expected=%s missing=%s"
                    ),
                    recovery_attempt,
                    max_recovery_attempts,
                    chunk_index,
                    len(chunk_plan),
                    requested_count,
                    len(retry_result.questions),
                    len(recovered_questions),
                    expected_question_count,
                    missing_count,
                )

            if deadline_exceeded:
                break

        return recovered_questions, recovered_outcomes, recovery_attempted


    async def _process_legacy_fallback(
        self,
        legacy_questions: list[Any],
        blueprint: ExamBlueprint,
        effective_question_count: int,
        fallback_topic: str | None,
        fallback_difficulty_level: int | None,
        user_id: str,
        record_feedback: bool,
        dynamic_rules: DynamicRules,
        fast_mode_enabled: bool,
        skip_validation: bool,
        allow_missing_recovery: bool = True,
    ) -> QuestionGenerationResult:
        """Process legacy full-question payload fallback.

        Args:
            legacy_questions: Raw legacy payload items returned by provider.
            blueprint: Active generation blueprint.
            effective_question_count: Target question count for this fallback.
            fallback_topic: Mapping fallback topic when DTO omits topic.
            fallback_difficulty_level: Mapping fallback difficulty when DTO omits level.
            user_id: User identifier for validation side effects.
            record_feedback: Whether validation feedback persistence is enabled.
            dynamic_rules: Dynamic generation/validation rule bundle.
            fast_mode_enabled: Whether fast-mode truncation behavior is enabled.
            skip_validation: Whether validation loop is bypassed.
            allow_missing_recovery: Whether bounded missing-question recovery is
                allowed after initial legacy validation pass.

        Returns:
            Structured question-generation result for legacy fallback path.
        """
        validation_outcomes: list[QuestionValidationOutcome] = []

        mapped_questions = self._safe_map_questions(
            dto_list=legacy_questions,
            fallback_topic=fallback_topic,
            fallback_difficulty_level=fallback_difficulty_level,
            stage_label="legacy_generation",
            blueprint=blueprint,
        )
        mapped_questions = self._deduplicate_questions(
            questions=mapped_questions,
            stage_label="legacy_generation",
        )

        if fast_mode_enabled and len(mapped_questions) > effective_question_count:
            mapped_questions = mapped_questions[:effective_question_count]

        if skip_validation:
            LOGGER.info("Legacy fallback skip_validation=True: bypassing LLM critic loop.")
            final_questions = mapped_questions[:effective_question_count]
            if not final_questions:
                raise QuestionGenerationError("Legacy generation produced 0 questions.", context={"legacy_fallback_attempted": True})
            return QuestionGenerationResult(
                questions=final_questions,
                validation_outcomes=[],
                fix_loop_attempted=False,
                regeneration_used=False,
                partial_output=len(final_questions) < effective_question_count,
            )

        validation_results = await self._evaluate_questions(
            questions=mapped_questions,
            subject=blueprint.subject,
            dynamic_rules=dynamic_rules,
            was_fixed=False,
            user_id=user_id,
            record_feedback=record_feedback,
        )
        validation_outcomes.extend(
            self._build_validation_outcomes(
                questions=mapped_questions,
                validations=validation_results,
                was_fixed=False,
                origin="legacy_initial",
            )
        )
        confident_valid_questions, low_confidence_pairs, invalid_pairs = self._split_by_quality(
            questions=mapped_questions,
            validations=validation_results,
        )
        LOGGER.info(
            (
                "Legacy fallback validation summary: requested=%s mapped=%s "
                "confident_valid=%s low_confidence=%s invalid=%s allow_missing_recovery=%s"
            ),
            effective_question_count,
            len(mapped_questions),
            len(confident_valid_questions),
            len(low_confidence_pairs),
            len(invalid_pairs),
            allow_missing_recovery,
        )

        regeneration_used = False
        fix_loop_attempted = bool(low_confidence_pairs or invalid_pairs)
        repair_pairs = invalid_pairs + low_confidence_pairs
        if repair_pairs:
            repair_deadline = time.monotonic() + _DEFAULT_GENERATION_DEADLINE_SECONDS
            repaired_questions: list[Question] = []
            repaired_validation_outcomes: list[QuestionValidationOutcome] = []
            for rejected_question, rejected_validation in repair_pairs:
                if time.monotonic() >= repair_deadline:
                    LOGGER.warning(
                        "Legacy smart-repair loop stopped due to deadline. processed=%s pending=%s",
                        len(repaired_questions),
                        max(len(repair_pairs) - len(repaired_questions), 0),
                    )
                    break
                repaired_question = await self.repair_question(
                    broken_question_dict=self._question_to_repair_payload(rejected_question),
                    validation_reasons=self._build_repair_reasons_from_validation(
                        validation_result=rejected_validation
                    ),
                    blueprint=blueprint,
                    fallback_topic=fallback_topic,
                    fallback_difficulty_level=fallback_difficulty_level,
                    generation_deadline=repair_deadline,
                )
                if repaired_question is None:
                    continue
                repaired_validation_results = await self._evaluate_questions(
                    questions=[repaired_question],
                    subject=blueprint.subject,
                    dynamic_rules=dynamic_rules,
                    was_fixed=True,
                    user_id=user_id,
                    record_feedback=record_feedback,
                )
                repaired_validation_result = repaired_validation_results[0]
                repaired_validation_outcomes.extend(
                    self._build_validation_outcomes(
                        questions=[repaired_question],
                        validations=[repaired_validation_result],
                        was_fixed=True,
                        origin="repaired",
                    )
                )
                if (
                    repaired_validation_result.is_valid
                    and repaired_validation_result.confidence_score >= _CONFIDENCE_THRESHOLD
                ):
                    repaired_questions.append(repaired_question)

            if repaired_validation_outcomes:
                validation_outcomes.extend(repaired_validation_outcomes)
            if repaired_questions:
                confident_valid_questions = self._deduplicate_questions(
                    questions=confident_valid_questions + repaired_questions,
                    stage_label="legacy_repair_merge",
                )
                regeneration_used = True
                fix_loop_attempted = True

        final_questions = confident_valid_questions[:effective_question_count]

        if allow_missing_recovery and effective_question_count > 0:
            missing_count = effective_question_count - len(final_questions)
            if missing_count > 0:
                recovery_context_materials = "\n".join(
                    [
                        "Legacy fallback recovery context",
                        f"subject={blueprint.subject.value}",
                        (
                            "topics="
                            + ", ".join(topic.topic_name for topic in blueprint.topic_weights)
                        ),
                    ]
                )
                recovery_generation_rules: list[str] = []
                dynamic_generation_rules = dynamic_rules.get("generation_rules")
                if isinstance(dynamic_generation_rules, list):
                    recovery_generation_rules = [
                        item.strip()
                        for item in dynamic_generation_rules
                        if isinstance(item, str) and item.strip()
                    ]
                recovery_prompt_style = ""
                dynamic_prompt_style = dynamic_rules.get("prompt_style")
                if isinstance(dynamic_prompt_style, str):
                    recovery_prompt_style = dynamic_prompt_style.strip()

                LOGGER.warning(
                    (
                        "Legacy fallback missing-question recovery triggered. "
                        "requested=%s current=%s missing=%s"
                    ),
                    effective_question_count,
                    len(final_questions),
                    missing_count,
                )
                (
                    recovered_questions,
                    recovered_outcomes,
                    recovery_attempted,
                ) = await self._recover_missing_questions_after_slot_generation(
                    blueprint=blueprint,
                    generation_blueprint=blueprint,
                    expected_question_count=effective_question_count,
                    current_questions=final_questions,
                    current_validation_outcomes=validation_outcomes,
                    context_materials=recovery_context_materials,
                    subject_generation_rules=recovery_generation_rules,
                    prompt_style=recovery_prompt_style,
                    dynamic_rules=dynamic_rules,
                    fallback_topic=fallback_topic,
                    fallback_difficulty_level=fallback_difficulty_level,
                    user_id=user_id,
                    record_feedback=record_feedback,
                    skip_validation=False,
                    generation_deadline=(time.monotonic() + _DEFAULT_GENERATION_DEADLINE_SECONDS),
                )
                final_questions = recovered_questions[:effective_question_count]
                validation_outcomes = recovered_outcomes
                if recovery_attempted:
                    regeneration_used = True
                    fix_loop_attempted = True

        return QuestionGenerationResult(
            questions=final_questions,
            validation_outcomes=validation_outcomes,
            fix_loop_attempted=fix_loop_attempted,
            regeneration_used=regeneration_used,
            partial_output=len(final_questions) < effective_question_count,
        )

    @staticmethod
    def _is_local_llm_fast_mode_enabled() -> bool:
        """Return whether local LLM fast mode is enabled via environment.

        Returns:
            `True` when `LOCAL_LLM_FAST_MODE` is one of
            `{\"1\", \"true\", \"yes\", \"on\"}`; otherwise `False`.
        """

        raw_value = os.getenv("LOCAL_LLM_FAST_MODE", "true").strip().lower()
        return raw_value in {"1", "true", "yes", "on"}

    @staticmethod
    def _trim_context_for_fast_mode(context_materials: str, fast_mode_enabled: bool) -> str:
        """Trim context text for fast mode to reduce prompt payload.

        Args:
            context_materials: Retrieved context text.
            fast_mode_enabled: Whether fast mode is enabled.

        Returns:
            Prompt-ready context text.
        """

        if not fast_mode_enabled:
            return context_materials
        return context_materials[:_FAST_MODE_CONTEXT_LIMIT]

    @staticmethod
    def _build_internal_batch_blueprint(
        blueprint: ExamBlueprint,
        batch_question_count: int,
    ) -> ExamBlueprint:
        """Build internal-only batch blueprint for fast-mode first pass.

        This internal blueprint is never exposed to API responses and exists
        only to keep local model latency bounded during the initial generation
        attempt.
        """

        if batch_question_count <= 0:
            raise ValueError("batch_question_count must be greater than 0.")

        dominant_level = QuestionGenerator._dominant_difficulty_level(blueprint=blueprint)
        selected_level = dominant_level if dominant_level is not None else 5
        return blueprint.model_copy(
            update={
                "difficulty_distribution": {int(selected_level): int(batch_question_count)},
                "total_question_count": int(batch_question_count),
            }
        )

    @staticmethod
    def _build_fast_mode_blueprint(blueprint: ExamBlueprint, preferred_difficulty: int) -> ExamBlueprint:
        """Build a temporary single-question blueprint for fast local generation.

        Args:
            blueprint: Source blueprint.
            preferred_difficulty: Preferred difficulty candidate from adaptive plan.

        Returns:
            Single-question blueprint used only during fast mode generation.
        """

        if preferred_difficulty in blueprint.difficulty_distribution:
            selected_level = preferred_difficulty
        elif blueprint.difficulty_distribution:
            selected_level = sorted(blueprint.difficulty_distribution.keys())[0]
        else:
            selected_level = 5

        return blueprint.model_copy(
            update={
                "difficulty_distribution": {int(selected_level): 1},
                "total_question_count": 1,
            }
        )

    def _retrieve_context_for_blueprint(
        self,
        blueprint: ExamBlueprint,
        strategy: BaseSubjectStrategy,
        dynamic_rules: DynamicRules,
        adaptive_topic_order: list[str],
        weak_topics: list[str],
        strong_topics: list[str],
        source_context_text: str | None,
    ) -> str:
        """Build retrieval query from blueprint topics and fetch context.

        Args:
            blueprint: Exam blueprint used to extract retrieval signals.
            strategy: Subject-specific behavior strategy.
            dynamic_rules: Context-adaptive dynamic rule dictionary.
            adaptive_topic_order: Topic order adapted by student mastery.
            weak_topics: Weak topic list to be emphasized.
            strong_topics: Strong topic list to be de-emphasized.
            source_context_text: Optional raw syllabus/context text used as
                retrieval fallback source.

        Returns:
            Retrieved context string.
        """

        query = self._build_retrieval_query(
            blueprint=blueprint,
            strategy=strategy,
            dynamic_rules=dynamic_rules,
            adaptive_topic_order=adaptive_topic_order,
            weak_topics=weak_topics,
            strong_topics=strong_topics,
        )
        LOGGER.info("Retrieving context with query: %s", query)
        return self._context_retriever.retrieve_ranked_context(
            query=query,
            top_k=5,
            fallback_source_text=source_context_text,
        )

    def _build_retrieval_query(
        self,
        blueprint: ExamBlueprint,
        strategy: BaseSubjectStrategy,
        dynamic_rules: DynamicRules,
        adaptive_topic_order: list[str],
        weak_topics: list[str],
        strong_topics: list[str],
    ) -> str:
        """Construct deterministic retrieval query from subject and topics.

        Args:
            blueprint: Exam blueprint containing topic constraints.
            strategy: Subject-specific behavior strategy.
            dynamic_rules: Context-adaptive dynamic rule dictionary.
            adaptive_topic_order: Topic order adapted by student mastery.
            weak_topics: Weak topic list to be emphasized.
            strong_topics: Strong topic list to be de-emphasized.

        Returns:
            Query string for semantic retrieval.
        """

        static_fragment = strategy.build_retrieval_query_fragment().strip()
        dynamic_fragment = self._dynamic_rule_text(
            dynamic_rules=dynamic_rules,
            key="retrieval_query_fragment",
        )
        subject_fragment = dynamic_fragment or static_fragment
        weighted_topics = adaptive_topic_order or self._sorted_topic_names(
            topic_weights=blueprint.topic_weights
        )
        mandatory_topics = [topic.strip() for topic in blueprint.must_include_topics if topic.strip()]
        weak_prioritized_topics = [topic for topic in weighted_topics if topic in weak_topics]
        neutral_topics = [topic for topic in weighted_topics if topic not in weak_topics and topic not in strong_topics]
        strong_deprioritized_topics = [topic for topic in weighted_topics if topic in strong_topics]
        merged_topics = list(
            dict.fromkeys(
                mandatory_topics
                + weak_prioritized_topics
                + weak_prioritized_topics
                + neutral_topics
                + strong_deprioritized_topics
            )
        )
        query_parts: list[str] = []
        if subject_fragment:
            query_parts.append(subject_fragment)
        query_parts.extend(merged_topics)

        if not query_parts:
            normalized_subject = blueprint.subject.value.replace("_", " ").lower()
            return f"{normalized_subject} exam topics"
        return " ; ".join(query_parts)

    @staticmethod
    def _sorted_topic_names(topic_weights: list[TopicWeight]) -> list[str]:
        """Return topic names sorted by descending weight.

        Args:
            topic_weights: Topic weight entries from blueprint.

        Returns:
            Sorted topic-name list.
        """

        sorted_items = sorted(topic_weights, key=lambda item: item.weight_percentage, reverse=True)
        return [item.topic_name.strip() for item in sorted_items if item.topic_name.strip()]

    @staticmethod
    def _dynamic_rule_text(dynamic_rules: DynamicRules, key: str) -> str:
        """Extract string-type value from dynamic rules.

        Args:
            dynamic_rules: Context-adaptive dynamic rule dictionary.
            key: Target dictionary key.

        Returns:
            Normalized text value or empty string.
        """

        raw_value = dynamic_rules.get(key)
        if isinstance(raw_value, str):
            return raw_value.strip()
        return ""

    def _safe_map_questions(
        self,
        dto_list: list[QuestionDTO | dict[str, object] | str],
        fallback_topic: str | None,
        fallback_difficulty_level: int | None,
        stage_label: str = "generation",
        blueprint: ExamBlueprint | None = None,
    ) -> list[Question]:
        """Safely map DTO questions to validated domain questions.

        Each DTO item is mapped independently. Mapping failures are logged and
        skipped so that valid questions can continue through the pipeline.

        Args:
            dto_list: Question DTO records returned by the LLM.
            fallback_topic: Optional fallback topic used when DTO topic is
                missing.
            fallback_difficulty_level: Optional fallback difficulty used when
                DTO difficulty is missing.
            stage_label: Mapping stage label for structural-reject diagnostics.

        Returns:
            Successfully mapped `Question` domain objects.
        """

        valid_questions: list[Question] = []
        allowed_topic_profile = self._build_allowed_topic_profile(blueprint=blueprint)
        for index, raw_item in enumerate(dto_list):
            try:
                if isinstance(raw_item, QuestionDTO):
                    question_dto = raw_item
                elif isinstance(raw_item, dict):
                    (
                        normalized_payload,
                        normalization_events,
                        raw_rejection_reasons,
                    ) = self._normalize_raw_question_payload_for_dto(
                        raw_item=raw_item,
                    )
                    if raw_rejection_reasons:
                        for reason in raw_rejection_reasons:
                            self._register_rejection_reason(reason)
                        LOGGER.warning(
                            (
                                "Generator-side raw payload reject before DTO validation. "
                                "stage='%s' index=%s reasons=%s"
                            ),
                            stage_label,
                            index,
                            raw_rejection_reasons,
                        )
                        continue
                    if normalization_events:
                        LOGGER.info(
                            (
                                "Generator-side raw payload normalization applied before DTO validation. "
                                "stage='%s' index=%s events=%s"
                            ),
                            stage_label,
                            index,
                            normalization_events,
                        )
                    question_dto = QuestionDTO.model_validate(normalized_payload)
                elif isinstance(raw_item, str):
                    LOGGER.warning(
                        "Question DTO payload at index %s is string and will be skipped.",
                        index,
                    )
                    continue
                else:
                    LOGGER.warning(
                        "Question DTO payload at index %s has unsupported type '%s' and will be skipped.",
                        index,
                        type(raw_item).__name__,
                    )
                    continue
                self._coerce_question_type_with_blueprint_format(
                    question_dto=question_dto,
                    blueprint=blueprint,
                )
                dto_normalization_events = self._normalize_test_answer_choice_alignment_on_dto(
                    question_dto=question_dto,
                )
                if dto_normalization_events:
                    LOGGER.info(
                        (
                            "Generator-side TEST DTO normalization applied before structural screen. "
                            "stage='%s' index=%s events=%s"
                        ),
                        stage_label,
                        index,
                        dto_normalization_events,
                    )
                structurally_valid, structural_reasons = self._screen_question_dto_structure(
                    question_dto=question_dto
                )
                if not structurally_valid:
                    for reason in structural_reasons:
                        self._register_rejection_reason(reason)
                    LOGGER.warning(
                        (
                            "Generator-side structural reject before mapper stage. "
                            "stage='%s' index=%s question_type='%s' topic='%s' reasons=%s"
                        ),
                        stage_label,
                        index,
                        (question_dto.question_type or "").strip() or "UNKNOWN",
                        (question_dto.topic or "").strip() or "UNKNOWN",
                        structural_reasons,
                    )
                    continue
                topically_valid, topical_reasons = self._screen_question_dto_topic_relevance(
                    question_dto=question_dto,
                    allowed_topic_profile=allowed_topic_profile,
                )
                if topically_valid:
                    aliased_topic = (question_dto.topic or "").strip() or "UNKNOWN"
                    LOGGER.debug(
                        (
                            "Generator-side topical screening passed. "
                            "stage='%s' index=%s resolved_topic='%s'"
                        ),
                        stage_label,
                        index,
                        aliased_topic,
                    )
                if not topically_valid:
                    for reason in topical_reasons:
                        self._register_rejection_reason(reason)
                    LOGGER.warning(
                        (
                            "Generator-side topical reject before mapper stage. "
                            "stage='%s' index=%s question_type='%s' topic='%s' reasons=%s"
                        ),
                        stage_label,
                        index,
                        (question_dto.question_type or "").strip() or "UNKNOWN",
                        (question_dto.topic or "").strip() or "UNKNOWN",
                        topical_reasons,
                    )
                    continue
                valid_questions.append(
                    map_question(
                        dto=question_dto,
                        fallback_topic=fallback_topic,
                        fallback_difficulty_level=fallback_difficulty_level,
                        mapped_index=index,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                self._register_rejection_reason(
                    f"Mapper rejection at {stage_label}[{index}]: {exc}"
                )
                LOGGER.exception("Question DTO mapping failed at index %s. Entry skipped.", index)
        return valid_questions

    def _coerce_question_type_with_blueprint_format(
        self,
        question_dto: QuestionDTO,
        blueprint: ExamBlueprint | None,
    ) -> None:
        """Coerce DTO question type to TEST when blueprint format requires TEST."""

        if blueprint is None:
            return
        if blueprint.format.value != "test":
            return
        raw_type = (question_dto.question_type or "").strip().upper()
        if raw_type == "TEST":
            return
        raw_choices = question_dto.choices or question_dto.options
        choice_texts: list[str] = []
        if isinstance(raw_choices, list):
            for item in raw_choices:
                extracted = self._extract_choice_text(item)
                if extracted:
                    choice_texts.append(extracted)
        if len(choice_texts) >= 2:
            question_dto.question_type = "TEST"
            return
        if raw_type:
            return
        question_dto.question_type = "CLASSIC"

    def _normalize_test_answer_choice_alignment_on_dto(self, question_dto: QuestionDTO) -> list[str]:
        """Best-effort normalize TEST answer/choice alignment before structural checks."""

        events: list[str] = []
        question_type = self._resolve_candidate_question_type(question_dto)
        if question_type != "TEST":
            return events

        raw_choices = question_dto.choices or question_dto.options
        if raw_choices is None:
            return events

        choice_texts: list[str] = []
        for item in raw_choices:
            extracted = self._extract_choice_text(item)
            if extracted:
                choice_texts.append(extracted)
        if len(choice_texts) < 2:
            return events

        current_answer = (question_dto.correct_answer or "").strip()
        aligned_choice = self._resolve_aligned_choice_from_answer(
            answer_text=current_answer,
            choice_texts=choice_texts,
        )
        if aligned_choice is not None and current_answer != aligned_choice:
            question_dto.correct_answer = aligned_choice
            events.append("Aligned correct_answer to one concrete choice text.")
            return events
        if not current_answer and choice_texts:
            question_dto.correct_answer = choice_texts[0]
            events.append("Filled empty correct_answer using first available choice text.")
        return events

    def _normalize_raw_question_payload_for_dto(
        self,
        raw_item: dict[str, object],
    ) -> tuple[dict[str, object], list[str], list[str]]:
        """Normalize raw payload shape variations before `QuestionDTO` validation."""

        normalized = dict(raw_item)
        normalization_events: list[str] = []
        rejection_reasons: list[str] = []

        raw_question_type = normalized.get("question_type")
        normalized_question_type = (
            raw_question_type.strip().upper()
            if isinstance(raw_question_type, str)
            else ""
        )
        if not normalized_question_type and (
            "choices" in normalized or "options" in normalized
        ):
            normalized_question_type = "TEST"
        question_text = str(normalized.get("question_text", "")).strip()
        if not normalized_question_type and question_text:
            inline_stem, inline_choices = self._extract_inline_choices_from_question_text(question_text)
            if len(inline_choices) >= 2:
                normalized["question_text"] = inline_stem
                normalized["choices"] = inline_choices
                normalized_question_type = "TEST"
                normalization_events.append(
                    "Extracted inline labeled options from question_text into choices."
                )

        raw_keys_lower = {str(key).strip().lower() for key in normalized.keys()}
        disallowed_keys = sorted(raw_keys_lower & _MCQ_STYLE_DISALLOWED_KEYS)
        answer_key_bridged = False
        if disallowed_keys == ["answer_key"]:
            answer_key_value = None
            for key, value in normalized.items():
                if str(key).strip().lower() == "answer_key":
                    answer_key_value = value
                    break
            if answer_key_value is not None:
                mapped_answer_key = str(answer_key_value).strip()
                if mapped_answer_key:
                    normalized["correct_answer"] = mapped_answer_key
                    normalization_events.append(
                        "Mapped scalar answer_key into correct_answer."
                    )
                    answer_key_bridged = True
        if disallowed_keys and not answer_key_bridged:
            rejection_reasons.append(
                (
                    "Rejected multi-layer answer-key/grouped-options structure: "
                    f"disallowed_keys={disallowed_keys}"
                )
            )

        if normalized_question_type == "TEST":
            question_text = str(normalized.get("question_text", "")).strip()
            if question_text and _MULTI_SELECT_OR_MATCHING_TEXT_RE.search(question_text):
                rejection_reasons.append(
                    "Rejected multi-select/matching-question style payload for TEST schema."
                )

            raw_correct_answer = normalized.get("correct_answer")
            if (
                not isinstance(raw_correct_answer, str)
                or not raw_correct_answer.strip()
            ):
                for alias_key in (
                    "answer",
                    "correct_option",
                    "correct_choice",
                    "correctoption",
                    "answer_text",
                ):
                    alias_value = normalized.get(alias_key)
                    if isinstance(alias_value, str) and alias_value.strip():
                        normalized["correct_answer"] = alias_value.strip()
                        raw_correct_answer = normalized["correct_answer"]
                        normalization_events.append(
                            f"Mapped alias field '{alias_key}' into correct_answer."
                        )
                        break
            if isinstance(raw_correct_answer, list):
                if (
                    len(raw_correct_answer) == 1
                    and isinstance(raw_correct_answer[0], str)
                    and raw_correct_answer[0].strip()
                ):
                    normalized["correct_answer"] = raw_correct_answer[0].strip()
                    normalization_events.append(
                        "Unwrapped single-item list correct_answer into string."
                    )
                else:
                    rejection_reasons.append(
                        "Rejected list-valued correct_answer that cannot be safely unwrapped."
                    )

            for choice_field in ("choices", "options"):
                raw_choices = normalized.get(choice_field)
                if raw_choices is None:
                    continue

                if isinstance(raw_choices, list):
                    contains_nested_lists = any(isinstance(item, list) for item in raw_choices)
                    if not contains_nested_lists:
                        continue

                    flattened_choices, nested_reject_reason = self._normalize_nested_choices_payload(
                        raw_choices=raw_choices,
                    )
                    if flattened_choices is not None:
                        normalized[choice_field] = flattened_choices
                        normalization_events.append(
                            (
                                f"Flattened nested {choice_field} payload by keeping first real "
                                "option list and dropping label-marker layer."
                            )
                        )
                    else:
                        rejection_reasons.append(nested_reject_reason)
                    continue

                if isinstance(raw_choices, str):
                    parsed_choices = self._parse_choices_string_payload(raw_choices)
                    if len(parsed_choices) >= 2:
                        normalized[choice_field] = parsed_choices
                        normalization_events.append(
                            (
                                f"Parsed string-valued {choice_field} into flat choices list "
                                "for TEST schema."
                            )
                        )
                    else:
                        rejection_reasons.append(
                            f"Rejected non-list {choice_field} payload for TEST schema."
                        )
                    continue

                rejection_reasons.append(
                    f"Rejected non-list {choice_field} payload for TEST schema."
                )

            raw_choice_items = normalized.get("choices")
            if raw_choice_items is None:
                raw_choice_items = normalized.get("options")
            choice_texts: list[str] = []
            if isinstance(raw_choice_items, list):
                for item in raw_choice_items:
                    extracted = self._extract_choice_text(item)
                    if extracted:
                        choice_texts.append(extracted)
            aligned_choice = self._resolve_aligned_choice_from_answer(
                answer_text=str(normalized.get("correct_answer", "")).strip(),
                choice_texts=choice_texts,
            )
            if aligned_choice is not None and str(normalized.get("correct_answer", "")).strip() != aligned_choice:
                normalized["correct_answer"] = aligned_choice
                normalization_events.append(
                    "Aligned correct_answer to one concrete choice text (raw payload normalization)."
                )
            elif not str(normalized.get("correct_answer", "")).strip() and choice_texts:
                normalized["correct_answer"] = choice_texts[0]
                normalization_events.append(
                    "Filled empty correct_answer using first available choice text (raw payload normalization)."
                )

        return normalized, normalization_events, rejection_reasons

    def _normalize_nested_choices_payload(
        self,
        raw_choices: list[object],
    ) -> tuple[list[str] | None, str]:
        """Safely flatten nested choices payload when shape is unambiguous."""

        if (
            len(raw_choices) == 2
            and isinstance(raw_choices[0], list)
            and isinstance(raw_choices[1], list)
        ):
            first_group = raw_choices[0]
            second_group = raw_choices[1]
            if self._is_non_empty_string_list(first_group) and self._is_label_marker_list(second_group):
                normalized_first_group = [str(item).strip() for item in first_group]
                return normalized_first_group, ""

        if self._looks_like_matching_payload(raw_choices):
            return None, (
                "Rejected nested choices payload: matching-question style structure "
                "is not supported by TEST schema."
            )

        return None, (
            "Rejected nested choices payload: ambiguous grouped options cannot be safely flattened."
        )

    @staticmethod
    def _parse_choices_string_payload(raw_choices_text: str) -> list[str]:
        """Parse string-form choices payload into flat option list."""

        text = " ".join(raw_choices_text.strip().split())
        if not text:
            return []

        split_candidates = _MCQ_INLINE_SPLIT_RE.split(text)
        inline_parts = [
            part.strip(" -•\t")
            for part in split_candidates
            if part and part.strip(" -•\t")
        ]
        if len(inline_parts) >= 2:
            return list(dict.fromkeys(inline_parts))

        for separator in ("\n", "||", ";"):
            if separator not in raw_choices_text:
                continue
            parts = [
                part.strip(" -•\t")
                for part in raw_choices_text.split(separator)
                if part.strip(" -•\t")
            ]
            if len(parts) >= 2:
                return list(dict.fromkeys(parts))

        if raw_choices_text.count(",") >= 2:
            comma_parts = [
                part.strip(" -•\t")
                for part in raw_choices_text.split(",")
                if part.strip(" -•\t")
            ]
            if len(comma_parts) >= 2:
                return list(dict.fromkeys(comma_parts))

        return []

    @staticmethod
    def _extract_inline_choices_from_question_text(question_text: str) -> tuple[str, list[str]]:
        """Extract inline A/B/C style choices from question text when present."""

        normalized_text = " ".join(question_text.strip().split())
        if not normalized_text:
            return "", []

        split_candidates = _MCQ_INLINE_SPLIT_RE.split(normalized_text)
        if len(split_candidates) < 3:
            return normalized_text, []

        stem = split_candidates[0].strip(" -•\t")
        raw_choices = [
            part.strip(" -•\t")
            for part in split_candidates[1:]
            if isinstance(part, str) and part.strip(" -•\t")
        ]
        choices = list(dict.fromkeys(raw_choices))
        if len(choices) < 2:
            return normalized_text, []
        if not stem:
            stem = normalized_text
        return stem, choices

    @staticmethod
    def _is_non_empty_string_list(items: list[object]) -> bool:
        """Return whether all items are non-empty strings."""

        if not items:
            return False
        return all(isinstance(item, str) and item.strip() for item in items)

    @staticmethod
    def _is_label_marker_list(items: list[object]) -> bool:
        """Return whether items are typical option-label markers (A/B/C/D, 1/2/3/4)."""

        if not items:
            return False
        for item in items:
            if not isinstance(item, str):
                return False
            normalized = item.strip()
            if not normalized or _MCQ_LABEL_MARKER_RE.fullmatch(normalized) is None:
                return False
        return True

    @staticmethod
    def _looks_like_matching_payload(raw_choices: list[object]) -> bool:
        """Return whether nested choices resembles matching-question structures."""

        if not raw_choices:
            return False
        if all(
            isinstance(item, list)
            and len(item) == 2
            and all(isinstance(part, str) and part.strip() for part in item)
            for item in raw_choices
        ):
            return True
        return False

    def _build_allowed_topic_profile(self, blueprint: ExamBlueprint | None) -> _AllowedTopicProfile | None:
        """Build topical scope profile from blueprint for drift filtering."""

        if blueprint is None:
            return None

        topic_display_names = self._build_topic_display_name_map(blueprint=blueprint)
        canonical_topics = set(topic_display_names.keys())
        canonical_topic_display_map = {
            canonical_topic: (
                topic_display_names.get(canonical_topic)
                or self._humanize_topic_label(canonical_topic)
            )
            for canonical_topic in canonical_topics
        }
        safe_alias_to_canonical_topic = self._build_safe_topic_alias_bridge_map(
            canonical_topics=canonical_topics
        )
        allowed_tokens: set[str] = set()
        raw_topic_fragments: list[str] = []
        for topic in list(blueprint.must_include_topics) + [item.topic_name for item in blueprint.topic_weights]:
            normalized_topic = self._normalize_topic_key(topic)
            if normalized_topic:
                raw_topic_fragments.append(normalized_topic)
                allowed_tokens.update(_TOPIC_TOKEN_RE.findall(normalized_topic))
        for raw_alias, raw_target_candidates in _SAFE_TOPIC_ALIAS_CANDIDATES.items():
            normalized_targets = [
                self._normalize_topic_key(target)
                for target in raw_target_candidates
                if self._normalize_topic_key(target)
            ]
            if not any(target in canonical_topics for target in normalized_targets):
                continue
            normalized_alias = self._normalize_topic_key(raw_alias)
            if not normalized_alias:
                continue
            raw_topic_fragments.append(normalized_alias)
            allowed_tokens.update(_TOPIC_TOKEN_RE.findall(normalized_alias))
        allowed_tokens = {token for token in allowed_tokens if token}

        all_topic_text = " ".join(raw_topic_fragments).lower()
        explicitly_allowed_domains: set[str] = set()
        if any(token in all_topic_text for token in ("python", "py")):
            explicitly_allowed_domains.add("python_syntax")
        if any(token in all_topic_text for token in ("javascript", "java script", "js")):
            explicitly_allowed_domains.add("javascript_syntax")
        if any(token in all_topic_text for token in ("regex", "regular expression")):
            explicitly_allowed_domains.add("regex")
        if any(token in all_topic_text for token in ("data structure", "linked list", "stack", "queue", "tree", "hash")):
            explicitly_allowed_domains.add("data_structures")
        if any(token in all_topic_text for token in ("sorting", "searching", "sort", "search")):
            explicitly_allowed_domains.add("sorting_searching")
        if any(token in all_topic_text for token in ("programming", "coding")):
            explicitly_allowed_domains.add("generic_programming")

        display_topics = sorted(topic_display_names.values())
        return _AllowedTopicProfile(
            canonical_topics=canonical_topics,
            allowed_tokens=allowed_tokens,
            display_topics=display_topics,
            canonical_topic_display_map=canonical_topic_display_map,
            safe_alias_to_canonical_topic=safe_alias_to_canonical_topic,
            explicitly_allowed_domains=explicitly_allowed_domains,
        )

    def _build_safe_topic_alias_bridge_map(self, canonical_topics: set[str]) -> dict[str, str]:
        """Build explicit alias-bridge map constrained by available blueprint topics."""

        alias_bridge_map: dict[str, str] = {}
        for raw_alias, raw_target_candidates in _SAFE_TOPIC_ALIAS_CANDIDATES.items():
            normalized_alias = self._normalize_topic_key(raw_alias)
            if not normalized_alias:
                continue
            normalized_targets = [
                self._normalize_topic_key(target)
                for target in raw_target_candidates
                if self._normalize_topic_key(target)
            ]
            for normalized_target in normalized_targets:
                if normalized_target in canonical_topics:
                    alias_bridge_map[normalized_alias] = normalized_target
                    break
        return alias_bridge_map

    def _screen_question_dto_topic_relevance(
        self,
        question_dto: QuestionDTO,
        allowed_topic_profile: _AllowedTopicProfile | None,
    ) -> tuple[bool, list[str]]:
        """Apply lightweight topical relevance checks before mapper stage."""

        if allowed_topic_profile is None:
            return True, []

        alias_bridge_events = self._apply_safe_topic_alias_bridge(
            question_dto=question_dto,
            allowed_topic_profile=allowed_topic_profile,
        )
        if alias_bridge_events:
            LOGGER.info(
                "Generator-side topic alias bridging applied. events=%s",
                alias_bridge_events,
            )

        candidate_topics = self._resolve_question_candidate_topics(question_dto=question_dto)
        candidate_canonical_topics = {
            self._normalize_topic_key(topic)
            for topic in candidate_topics
            if self._normalize_topic_key(topic)
        }
        has_direct_topic_match = bool(
            candidate_canonical_topics & allowed_topic_profile.canonical_topics
        )

        content_fragments = [
            (question_dto.question_text or "").strip(),
            *candidate_topics,
        ]
        content_text = " ".join(fragment for fragment in content_fragments if fragment).lower()
        content_tokens = {
            token
            for token in _TOPIC_TOKEN_RE.findall(content_text)
            if token and token not in _TOPICAL_DRIFT_GENERIC_TOKENS
        }
        has_semantic_token_overlap = bool(content_tokens & allowed_topic_profile.allowed_tokens)
        prohibited_domains = [
            domain
            for domain, pattern in _TOPICAL_DRIFT_DOMAIN_PATTERNS.items()
            if pattern.search(content_text)
            and domain not in allowed_topic_profile.explicitly_allowed_domains
        ]

        rejection_reasons: list[str] = []
        if prohibited_domains and not has_direct_topic_match and not has_semantic_token_overlap:
            rejection_reasons.append(
                (
                    "Topic drift detected: generic/off-syllabus domains="
                    f"{sorted(prohibited_domains)} not present in blueprint topics."
                )
            )
        if not has_direct_topic_match and not has_semantic_token_overlap:
            rejection_reasons.append(
                (
                    "Question topic is outside syllabus blueprint scope. "
                    f"candidate_topics={sorted(candidate_canonical_topics)} "
                    f"allowed_topics={allowed_topic_profile.display_topics}"
                )
            )

        return (len(rejection_reasons) == 0, rejection_reasons)

    def _apply_safe_topic_alias_bridge(
        self,
        question_dto: QuestionDTO,
        allowed_topic_profile: _AllowedTopicProfile,
    ) -> list[str]:
        """Apply curated topic alias bridging into blueprint-approved labels."""

        rewrite_events: list[str] = []
        safe_alias_map = allowed_topic_profile.safe_alias_to_canonical_topic
        if not safe_alias_map:
            return rewrite_events

        current_topic = (question_dto.topic or "").strip()
        if current_topic:
            normalized_current_topic = self._normalize_topic_key(current_topic)
            bridged_canonical_topic = self._resolve_safe_alias_bridge_target(
                normalized_topic=normalized_current_topic,
                safe_alias_map=safe_alias_map,
            )
            if bridged_canonical_topic is not None:
                bridged_display_topic = allowed_topic_profile.canonical_topic_display_map.get(
                    bridged_canonical_topic,
                    self._humanize_topic_label(bridged_canonical_topic),
                )
                if bridged_display_topic and bridged_display_topic != current_topic:
                    question_dto.topic = bridged_display_topic
                    rewrite_events.append(
                        f"topic: {current_topic} -> {bridged_display_topic}"
                    )

        original_target_topics = self._coerce_dto_topic_label_list(question_dto.target_topics)
        if original_target_topics:
            rewritten_target_topics: list[str] = []
            target_topics_rewritten = False
            for topic_label in original_target_topics:
                normalized_topic_label = self._normalize_topic_key(topic_label)
                bridged_canonical_topic = self._resolve_safe_alias_bridge_target(
                    normalized_topic=normalized_topic_label,
                    safe_alias_map=safe_alias_map,
                )
                if bridged_canonical_topic is None:
                    rewritten_target_topics.append(topic_label)
                    continue
                bridged_display_topic = allowed_topic_profile.canonical_topic_display_map.get(
                    bridged_canonical_topic,
                    self._humanize_topic_label(bridged_canonical_topic),
                )
                rewritten_target_topics.append(bridged_display_topic)
                target_topics_rewritten = True
                if bridged_display_topic != topic_label:
                    rewrite_events.append(
                        f"target_topic: {topic_label} -> {bridged_display_topic}"
                    )

            if target_topics_rewritten:
                question_dto.target_topics = list(dict.fromkeys(rewritten_target_topics))

        return rewrite_events

    def _normalize_skeleton_topics_with_alias_bridge(
        self,
        skeletons: list[QuestionSkeleton],
        allowed_topic_profile: _AllowedTopicProfile,
        force_test_question_type: bool,
    ) -> None:
        """Normalize skeleton topics into blueprint-approved topic labels."""

        safe_alias_map = allowed_topic_profile.safe_alias_to_canonical_topic

        for skeleton in skeletons:
            if force_test_question_type:
                skeleton.question_type = QuestionType.TEST
            current_topic = skeleton.topic.strip()
            if not current_topic or not safe_alias_map:
                continue
            normalized_current_topic = self._normalize_topic_key(current_topic)
            bridged_canonical_topic = self._resolve_safe_alias_bridge_target(
                normalized_topic=normalized_current_topic,
                safe_alias_map=safe_alias_map,
            )
            if bridged_canonical_topic is None:
                continue
            bridged_display_topic = allowed_topic_profile.canonical_topic_display_map.get(
                bridged_canonical_topic,
                self._humanize_topic_label(bridged_canonical_topic),
            )
            if bridged_display_topic and bridged_display_topic != current_topic:
                skeleton.topic = bridged_display_topic

    @staticmethod
    def _resolve_safe_alias_bridge_target(
        normalized_topic: str,
        safe_alias_map: dict[str, str],
    ) -> str | None:
        """Resolve alias bridge target using exact and semantic token-subset matching."""

        if not normalized_topic:
            return None
        direct = safe_alias_map.get(normalized_topic)
        if direct is not None:
            return direct

        normalized_tokens = {
            token
            for token in _TOPIC_TOKEN_RE.findall(normalized_topic)
            if token
        }
        if not normalized_tokens:
            return None

        sorted_aliases = sorted(
            safe_alias_map.keys(),
            key=lambda item: (-len(item.split()), -len(item)),
        )
        for alias in sorted_aliases:
            alias_tokens = {
                token
                for token in _TOPIC_TOKEN_RE.findall(alias)
                if token
            }
            if len(alias_tokens) < 2:
                continue
            if alias_tokens.issubset(normalized_tokens):
                return safe_alias_map[alias]
        return None

    @staticmethod
    def _resolve_question_candidate_topics(question_dto: QuestionDTO) -> list[str]:
        """Return normalized candidate topic labels from DTO fields."""

        candidates: list[str] = []
        if question_dto.topic and question_dto.topic.strip():
            candidates.append(question_dto.topic.strip())
        candidates.extend(QuestionGenerator._coerce_dto_topic_label_list(question_dto.target_topics))
        return list(dict.fromkeys(candidates))

    @staticmethod
    def _coerce_dto_topic_label_list(raw_value: object) -> list[str]:
        """Coerce mixed DTO topic payload into list of labels."""

        def _extract_text_from_mapping(payload: Mapping[str, Any]) -> str | None:
            preferred_keys = ("topic_name", "text", "label", "description", "value", "name")
            for key in preferred_keys:
                value = payload.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
            for key in payload.keys():
                candidate_key = str(key).strip()
                if candidate_key:
                    return candidate_key
            for value in payload.values():
                if isinstance(value, str) and value.strip():
                    return value.strip()
            return None

        if raw_value is None:
            return []
        if isinstance(raw_value, str):
            normalized = raw_value.strip()
            return [normalized] if normalized else []
        if isinstance(raw_value, Mapping):
            extracted = _extract_text_from_mapping(raw_value)
            return [extracted] if extracted else []
        if not isinstance(raw_value, list):
            return []

        labels: list[str] = []
        for item in raw_value:
            if isinstance(item, str):
                normalized = item.strip()
                if normalized:
                    labels.append(normalized)
                continue
            if isinstance(item, Mapping):
                extracted = _extract_text_from_mapping(item)
                if extracted:
                    labels.append(extracted)
        return list(dict.fromkeys(labels))

    def _screen_question_dto_structure(self, question_dto: QuestionDTO) -> tuple[bool, list[str]]:
        """Apply lightweight structural checks before mapper validation."""

        reasons: list[str] = []
        question_type = self._resolve_candidate_question_type(question_dto)
        correct_answer = (question_dto.correct_answer or "").strip()

        if question_type == "TEST":
            question_text = (question_dto.question_text or "").strip()
            if question_text and _MULTI_SELECT_OR_MATCHING_TEXT_RE.search(question_text):
                reasons.append(
                    "TEST schema does not support multi-select or matching-question phrasing."
                )
            if not correct_answer:
                reasons.append("Never output an empty correct_answer.")
            raw_choices = question_dto.choices or question_dto.options
            if raw_choices is None or len(raw_choices) < 2:
                reasons.append("TEST question must include at least two choices.")
            else:
                choice_texts: list[str] = []
                for item in raw_choices:
                    extracted = self._extract_choice_text(item)
                    if extracted:
                        choice_texts.append(extracted)
                if len(choice_texts) < 2:
                    reasons.append("TEST question choices must be readable non-empty text.")
                elif correct_answer:
                    aligned_choice = self._resolve_aligned_choice_from_answer(
                        answer_text=correct_answer,
                        choice_texts=choice_texts,
                    )
                    if aligned_choice is None:
                        reasons.append(
                            "TEST correct_answer must exactly match one provided choice "
                            "(or safe formatting-normalized match)."
                        )
                    else:
                        question_dto.correct_answer = aligned_choice

        if question_type == "CODE":
            if not correct_answer:
                reasons.append("CODE question must have non-empty correct_answer.")
            raw_choices = question_dto.choices or question_dto.options
            if raw_choices:
                reasons.append("CODE question must omit choices.")

        return (len(reasons) == 0, reasons)

    @staticmethod
    def _resolve_candidate_question_type(question_dto: QuestionDTO) -> str:
        """Resolve candidate question type with fallback behavior."""

        raw_type = (question_dto.question_type or "").strip().upper()
        if raw_type:
            return raw_type
        if question_dto.choices is not None or question_dto.options is not None:
            return "TEST"
        return "CLASSIC"

    @staticmethod
    def _extract_choice_text(choice_item: str | dict[str, object]) -> str | None:
        """Extract best-effort human-readable text from choice payload."""

        if isinstance(choice_item, str):
            stripped = choice_item.strip()
            return stripped if stripped else None
        if isinstance(choice_item, dict):
            for key in _CHOICE_TEXT_PREFERRED_KEYS:
                value = choice_item.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
            for value in choice_item.values():
                if isinstance(value, str) and value.strip():
                    return value.strip()
        return None

    @staticmethod
    def _normalize_structural_text_key(value: str) -> str:
        """Normalize text for safe structural string comparisons."""

        normalized = " ".join(value.strip().split())
        normalized = normalized.strip(_STRUCTURAL_SURROUNDING_QUOTE_CHARS)
        normalized = " ".join(normalized.split())
        normalized = _STRUCTURAL_TRAILING_PUNCTUATION_RE.sub("", normalized).strip()
        normalized = normalized.strip(_STRUCTURAL_SURROUNDING_QUOTE_CHARS)
        return normalized.casefold()

    @staticmethod
    def _resolve_choice_index_from_answer_label(answer_text: str, choice_count: int) -> int | None:
        """Resolve answer labels like A/B/C or 1/2/3 into choice indexes."""

        if choice_count <= 0:
            return None

        normalized = " ".join(answer_text.strip().split())
        normalized = normalized.strip(_STRUCTURAL_SURROUNDING_QUOTE_CHARS)
        normalized = _STRUCTURAL_TRAILING_PUNCTUATION_RE.sub("", normalized).strip().casefold()
        if not normalized:
            return None

        alpha_match = re.fullmatch(r"(?:option|choice|şık|secenek)?\s*([a-z])", normalized)
        if alpha_match is not None:
            index = ord(alpha_match.group(1)) - ord("a")
            if 0 <= index < choice_count:
                return index
            return None

        numeric_match = re.fullmatch(r"([1-9][0-9]*)", normalized)
        if numeric_match is None:
            return None
        index = int(numeric_match.group(1)) - 1
        if 0 <= index < choice_count:
            return index
        return None

    def _resolve_aligned_choice_from_answer(
        self,
        answer_text: str,
        choice_texts: list[str],
    ) -> str | None:
        """Resolve answer text to one unambiguous choice text."""

        if len(choice_texts) < 2:
            return None
        normalized_answer = self._normalize_structural_text_key(answer_text)
        if not normalized_answer:
            return None

        normalized_choices = [
            self._normalize_structural_text_key(choice_text)
            for choice_text in choice_texts
        ]
        exact_match_indexes = [
            idx
            for idx, normalized_choice in enumerate(normalized_choices)
            if normalized_choice == normalized_answer
        ]
        if len(exact_match_indexes) == 1:
            return choice_texts[exact_match_indexes[0]]
        if len(exact_match_indexes) > 1:
            return None

        label_choice_index = self._resolve_choice_index_from_answer_label(
            answer_text=answer_text,
            choice_count=len(choice_texts),
        )
        if label_choice_index is not None:
            return choice_texts[label_choice_index]

        stripped_answer = self._strip_answer_prefixes(answer_text)
        stripped_normalized_answer = self._normalize_structural_text_key(stripped_answer)
        if stripped_normalized_answer and stripped_normalized_answer != normalized_answer:
            stripped_match_indexes = [
                idx
                for idx, normalized_choice in enumerate(normalized_choices)
                if normalized_choice == stripped_normalized_answer
            ]
            if len(stripped_match_indexes) == 1:
                return choice_texts[stripped_match_indexes[0]]

        fuzzy_source = stripped_normalized_answer or normalized_answer
        if len(fuzzy_source) < 5:
            return None
        contains_match_indexes = [
            idx
            for idx, normalized_choice in enumerate(normalized_choices)
            if fuzzy_source in normalized_choice
            or (
                len(normalized_choice) >= 5
                and normalized_choice in fuzzy_source
            )
        ]
        if len(contains_match_indexes) == 1:
            return choice_texts[contains_match_indexes[0]]
        return None

    @staticmethod
    def _strip_answer_prefixes(answer_text: str) -> str:
        """Strip leading answer prefixes and choice labels from answer text."""

        stripped = answer_text.strip()
        stripped = _STRUCTURAL_ANSWER_PREFIX_RE.sub("", stripped)
        stripped = _STRUCTURAL_LEADING_CHOICE_LABEL_RE.sub("", stripped)
        return stripped.strip()

    def _register_rejection_reason(self, reason: str) -> None:
        """Register one rejection reason for regeneration guidance."""

        normalized = " ".join(reason.strip().split())
        if not normalized:
            return
        if normalized in self._recent_structural_reject_reasons:
            return
        self._recent_structural_reject_reasons.append(normalized)
        if len(self._recent_structural_reject_reasons) > _MAX_REGEN_REJECTION_REASON_COUNT:
            self._recent_structural_reject_reasons = self._recent_structural_reject_reasons[
                -_MAX_REGEN_REJECTION_REASON_COUNT:
            ]

    def _register_rejection_reasons_from_validation(
        self,
        invalid_pairs: list[tuple[Question, ValidationResult]],
        low_confidence_pairs: list[tuple[Question, ValidationResult]],
    ) -> None:
        """Capture validator-side failures to tighten future regeneration prompts."""

        for _, result in invalid_pairs + low_confidence_pairs:
            self._register_rejection_reason(
                f"Validation reason: {self._short_preview(result.reasoning, limit=220)}"
            )
            for fix in result.suggested_fixes:
                self._register_rejection_reason(
                    f"Suggested fix: {self._short_preview(fix, limit=180)}"
                )

    def _log_fix_loop_input(
        self,
        invalid_pairs: list[tuple[Question, ValidationResult]],
        required_count: int,
        confident_valid_count: int,
    ) -> None:
        """Log compact fix-loop input diagnostics.

        Args:
            invalid_pairs: Invalid question-validation pairs from initial batch.
            required_count: Target count expected from current generation flow.
            confident_valid_count: Count of initially valid/confident questions.
        """

        missing_count = max(required_count - confident_valid_count, 0)
        rejected_previews = [
            self._short_preview(question.question_text, limit=160)
            for question, _ in invalid_pairs
        ]
        validation_reasons = [
            self._short_preview(result.reasoning, limit=220)
            for _, result in invalid_pairs
        ]
        suggested_fixes = [
            [
                self._short_preview(item, limit=140)
                for item in result.suggested_fixes
            ]
            for _, result in invalid_pairs
        ]
        LOGGER.info(
            "Fix loop input diagnostics: rejected_question_count=%s missing_count=%s "
            "rejected_question_texts=%s validation_reasons=%s suggested_fixes=%s",
            len(invalid_pairs),
            missing_count,
            rejected_previews,
            validation_reasons,
            suggested_fixes,
        )

    @staticmethod
    def _short_preview(text: str, limit: int) -> str:
        """Build whitespace-normalized short preview text.

        Args:
            text: Source text.
            limit: Maximum preview character length.

        Returns:
            Compact preview string.
        """

        normalized = " ".join(text.strip().split())
        if len(normalized) <= limit:
            return normalized
        return f"{normalized[:limit]}..."

    async def _evaluate_questions(
        self,
        questions: list[Question],
        subject: SubjectType,
        dynamic_rules: DynamicRules,
        was_fixed: bool,
        user_id: str,
        record_feedback: bool,
    ) -> list[ValidationResult]:
        """Evaluate generated questions via the critic agent.

        Args:
            questions: Candidate mapped questions.
            subject: Subject domain used for subject-aware critic behavior.
            dynamic_rules: Context-adaptive dynamic rule dictionary.
            was_fixed: Whether evaluated questions are from fix loop.
            user_id: User identifier.
            record_feedback: Whether feedback should be recorded for this
                evaluation batch.

        Returns:
            Validation results aligned with input order.
        """
        validation_timeout_seconds = self._resolve_validation_timeout_seconds()
        validation_concurrency = self._resolve_validation_concurrency()
        semaphore = asyncio.Semaphore(validation_concurrency)

        validator_fallback_policy = os.environ.get("VALIDATOR_FALLBACK_POLICY", "optimistic_if_deterministic_pass")

        async def _validate_one(question: Question) -> ValidationResult:
            async with semaphore:
                result = None
                try:
                    result = await asyncio.wait_for(
                        self._question_validator.evaluate_question(
                            question=question,
                            subject=subject,
                            dynamic_rules=dynamic_rules,
                        ),
                        timeout=validation_timeout_seconds,
                    )
                except asyncio.TimeoutError:
                    LOGGER.error(
                        "Question validation timed out. topic='%s' difficulty=%s timeout_seconds=%.1f",
                        question.topic,
                        question.difficulty_level,
                        validation_timeout_seconds,
                    )
                    result = ValidationResult(
                        is_valid=False,
                        reasoning="Validation timed out before completion.",
                        suggested_fixes=["Regenerate with stricter format."],
                        confidence_score=0.0,
                        validator_failed=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    LOGGER.exception(
                        "Question validation failed with %s. Question treated as invalid.",
                        type(exc).__name__,
                    )
                    result = ValidationResult(
                        is_valid=False,
                        reasoning=f"Validation failed with runtime error: {exc}",
                        suggested_fixes=["Regenerate the question and re-run validation."],
                        confidence_score=0.0,
                        validator_failed=True,
                    )

                if result.validator_failed:
                    if validator_fallback_policy == "optimistic_if_deterministic_pass":
                        deterministic_sanity_pass = False
                        if question.question_type == QuestionType.TEST:
                            deterministic_sanity_pass = (
                                self._question_validator._evaluate_rule_based_test_sanity(question) is None
                            )
                        if deterministic_sanity_pass:
                            LOGGER.info(
                                (
                                    "Validator runtime down, deterministic sanity checks passed. "
                                    "topic='%s' Escalating to valid fallback."
                                ),
                                question.topic,
                            )
                            return ValidationResult(
                                is_valid=True,
                                reasoning=(
                                    "Validator failed/timed out; used optimistic deterministic "
                                    "sanity fallback."
                                ),
                                confidence_score=0.55,
                                suggested_fixes=[],
                                validator_unverified=True,
                                validator_failed=True,
                            )
                        else:
                            LOGGER.info(
                                (
                                    "Validator runtime down, deterministic sanity checks failed. "
                                    "Leaving invalid. topic='%s'"
                                ),
                                question.topic,
                            )
                
                return result

        validation_results = await asyncio.gather(*(_validate_one(question) for question in questions))

        # --- Part 6: Per-question validation logging ---
        for idx, (question, vr) in enumerate(zip(questions, validation_results)):
            hard_fail_reason = None
            soft_fail_reasons: list[str] = []
            if not vr.is_valid:
                if "HARD-FAIL" in vr.reasoning:
                    hard_fail_reason = vr.reasoning
                else:
                    soft_fail_reasons = vr.suggested_fixes or [vr.reasoning]

            final_decision = "ACCEPT" if vr.is_valid else "REJECT"
            if vr.validator_unverified:
                final_decision = "ACCEPT_UNVERIFIED"

            LOGGER.info(
                (
                    "Per-question validation [%s/%s]: topic='%s' difficulty=%s "
                    "confidence_score=%.2f hard_fail=%s soft_fails=%s "
                    "validator_failed=%s validator_unverified=%s final_decision='%s'"
                ),
                idx + 1,
                len(questions),
                question.topic,
                question.difficulty_level,
                vr.confidence_score,
                hard_fail_reason or "none",
                soft_fail_reasons or "none",
                vr.validator_failed,
                vr.validator_unverified,
                final_decision,
            )

        unverified_count = sum(1 for r in validation_results if getattr(r, 'validator_unverified', False))
        failed_count = sum(1 for r in validation_results if getattr(r, 'validator_failed', False))
        
        if failed_count > 0:
            LOGGER.info(
                "Validation stage completed with %s validator runtime parsing failures. "
                "%s recovered into unverified logical bucket via fallback policy (validator-unverified count).",
                failed_count,
                unverified_count,
            )
        if record_feedback:
            self._record_feedback_batch(
                questions=questions,
                validation_results=validation_results,
                subject=subject,
                was_fixed=was_fixed,
                user_id=user_id,
            )
        self._log_validation_performance(
            questions=questions,
            stage_label="post_fix_validation" if was_fixed else "post_generation_validation",
            user_id=user_id,
        )
        return validation_results

    async def _fix_invalid_questions(
        self,
        blueprint: ExamBlueprint,
        context_materials: str,
        invalid_pairs: list[tuple[Question, ValidationResult]],
        subject: SubjectType,
        subject_generation_rules: list[str],
        prompt_style: str,
        dynamic_rules: DynamicRules,
        user_id: str,
        record_feedback: bool,
        fallback_topic: str | None,
        fallback_difficulty_level: int | None,
        missing_topic_targets: dict[str, int] | None = None,
        missing_difficulty_targets: dict[int, int] | None = None,
        generation_deadline: float | None = None,
    ) -> _FixLoopResult:
        """Generate corrected versions of invalid questions.

        This flow runs at most one fix iteration by design.

        Args:
            blueprint: Exam blueprint constraints.
            context_materials: Source material used for question production.
            invalid_pairs: Invalid question and validator result tuples.
            subject: Subject domain used for critic re-validation.
            subject_generation_rules: Subject-specific generation rules.
            prompt_style: Subject-specific prompt style.
            dynamic_rules: Context-adaptive dynamic rule dictionary.
            user_id: User identifier.
            record_feedback: Whether feedback should be recorded for fix-loop
                evaluations.
            fallback_topic: Optional fallback topic used when DTO topic is
                missing.
            fallback_difficulty_level: Optional fallback difficulty used when
                DTO difficulty is missing.
            prior_rejection_reasons: Optional failure reasons from earlier
                rejected candidates used to tighten regeneration prompts.
            missing_topic_targets: Remaining topic targets that should be
                prioritized while fixing questions.
            missing_difficulty_targets: Remaining difficulty targets that
                should be prioritized while fixing questions.

        Returns:
            Structured fix-loop result with accepted questions and debug counts.
        """

        invalid_questions = [question for question, _ in invalid_pairs]
        validation_reasons = [result.reasoning for _, result in invalid_pairs]
        suggested_fixes_list = [result.suggested_fixes for _, result in invalid_pairs]

        LOGGER.info("Fix loop input count: %s invalid questions.", len(invalid_questions))

        prompt_payload = build_question_fix_prompt(
            blueprint=blueprint,
            context_materials=context_materials,
            invalid_questions=invalid_questions,
            validation_reasons=validation_reasons,
            suggested_fixes_list=suggested_fixes_list,
            subject_generation_rules=subject_generation_rules,
            prompt_style=prompt_style,
            dynamic_rules=dynamic_rules,
            missing_topic_targets=missing_topic_targets,
            missing_difficulty_targets=missing_difficulty_targets,
        )
        fix_call_timeout_seconds = self._resolve_generation_call_timeout_seconds(
            generation_deadline=generation_deadline,
        )
        fix_result_dto = await self._orchestrator.call(
            prompt=prompt_payload.prompt,
            system_instruction=prompt_payload.system_instruction,
            response_model=QuestionListDTO,
            fallback_model=None,
            timeout_seconds=fix_call_timeout_seconds,
            call_purpose="regeneration_fix_loop",
        )
        raw_fix_response_text = self._orchestrator.get_last_raw_response_text()
        if raw_fix_response_text is not None:
            LOGGER.debug("RAW FIX LLM RESPONSE: %s", raw_fix_response_text[:2000])

        fix_dto_list = fix_result_dto.questions or []
        fixed_questions = self._safe_map_questions(
            dto_list=fix_dto_list,
            fallback_topic=fallback_topic,
            fallback_difficulty_level=fallback_difficulty_level,
            stage_label="fix_loop",
            blueprint=blueprint,
        )
        failed_fix_count = len(fix_dto_list) - len(fixed_questions)
        fixed_validation_results = await self._evaluate_questions(
            questions=fixed_questions,
            subject=subject,
            dynamic_rules=dynamic_rules,
            was_fixed=True,
            user_id=user_id,
            record_feedback=record_feedback,
        )
        fixed_validation_outcomes = self._build_validation_outcomes(
            questions=fixed_questions,
            validations=fixed_validation_results,
            was_fixed=True,
            origin="fixed",
        )
        confident_fixed_questions, low_confidence_fixed_pairs, invalid_fixed_pairs = self._split_by_quality(
            questions=fixed_questions,
            validations=fixed_validation_results,
        )
        revalidation_failed_count = len(invalid_fixed_pairs)
        if low_confidence_fixed_pairs:
            LOGGER.warning(
                "Low-confidence fixed questions discarded: %s (threshold=%.2f).",
                len(low_confidence_fixed_pairs),
                _CONFIDENCE_THRESHOLD,
            )

        LOGGER.info(
            "Fix iteration completed. Invalid input: %s, regenerated: %s, mapping failures: %s.",
            len(invalid_questions),
            len(fixed_questions),
            failed_fix_count,
        )
        LOGGER.info(
            "Fix re-validation results. Valid after fix: %s, Failed after fix: %s.",
            len(confident_fixed_questions),
            revalidation_failed_count,
        )

        return _FixLoopResult(
            questions=confident_fixed_questions,
            validation_outcomes=fixed_validation_outcomes,
            llm_returned_question_count=len(fix_dto_list),
            mapped_question_count=len(fixed_questions),
            valid_question_count=len(confident_fixed_questions),
        )

    async def _recover_missing_questions(
        self,
        blueprint: ExamBlueprint,
        context_materials: str,
        base_questions: list[Question],
        subject_generation_rules: list[str],
        prompt_style: str,
        dynamic_rules: DynamicRules,
        fallback_topic: str | None,
        fallback_difficulty_level: int | None,
        prior_rejection_reasons: list[str] | None = None,
        generation_deadline: float | None = None,
    ) -> list[Question]:
        """Recover missing questions via bounded regeneration attempts.

        Deduplication is applied on each regeneration merge so repeated question
        texts do not inflate the resulting set.

        Args:
            blueprint: Exam blueprint with target question count.
            context_materials: Context material used for regeneration prompts.
            base_questions: Current question set before regeneration.
            subject_generation_rules: Subject-specific generation rules.
            prompt_style: Subject-specific prompt style.
            dynamic_rules: Context-adaptive dynamic rule dictionary.
            fallback_topic: Optional fallback topic used when DTO topic is
                missing.
            fallback_difficulty_level: Optional fallback difficulty used when
                DTO difficulty is missing.

        Returns:
            A question list aligned to `total_question_count`.
        """

        required_count = blueprint.total_question_count
        questions = self._deduplicate_questions(
            questions=base_questions,
            stage_label="recovery_input",
        )
        input_coverage = self._evaluate_blueprint_coverage(
            blueprint=blueprint,
            questions=questions,
        )
        self._log_coverage_gaps(
            snapshot=input_coverage,
            stage_label="recovery_input",
        )
        missing_count = required_count - len(questions)

        regeneration_attempt = 0
        max_attempts = min(max(required_count * 2, 6), _MAX_RECOVERY_ATTEMPTS_CAP)
        stalled_attempts = 0
        while missing_count > 0 and regeneration_attempt < max_attempts:
            if generation_deadline is not None and time.monotonic() >= generation_deadline:
                raise ValueError(
                    "Question generation deadline exceeded during regeneration loop."
                )
            regeneration_attempt += 1
            pre_regen_coverage = self._evaluate_blueprint_coverage(
                blueprint=blueprint,
                questions=questions,
            )
            self._log_coverage_gaps(
                snapshot=pre_regen_coverage,
                stage_label=f"regeneration_attempt_{regeneration_attempt}_pre",
            )
            target_batch = self._build_regeneration_target_batch(
                blueprint=blueprint,
                coverage_snapshot=pre_regen_coverage,
                missing_count=missing_count,
                stalled_attempts=stalled_attempts,
            )
            LOGGER.info(
                (
                    "Regeneration attempt %s/%s started. missing_question_count=%s "
                    "target_batch_count=%s focus='%s' requested_missing_topics=%s "
                    "requested_missing_difficulty=%s stalled_attempts=%s"
                ),
                regeneration_attempt,
                max_attempts,
                missing_count,
                target_batch.target_count,
                target_batch.focus_label,
                target_batch.missing_topic_targets,
                target_batch.missing_difficulty_targets,
                stalled_attempts,
            )

            regen_prompt_payload = build_question_regeneration_prompt(
                blueprint=blueprint,
                context_materials=context_materials,
                additional_count=target_batch.target_count,
                subject_generation_rules=subject_generation_rules,
                prompt_style=prompt_style,
                dynamic_rules=dynamic_rules,
                existing_question_texts=[question.question_text for question in questions],
                missing_topic_targets=target_batch.missing_topic_targets,
                missing_difficulty_targets=target_batch.missing_difficulty_targets,
                prior_rejection_reasons=prior_rejection_reasons or self._recent_structural_reject_reasons,
                target_batch_focus=target_batch.focus_label,
            )
            regeneration_call_timeout_seconds = self._resolve_generation_call_timeout_seconds(
                generation_deadline=generation_deadline,
            )
            regen_result_dto = await self._orchestrator.call(
                prompt=regen_prompt_payload.prompt,
                system_instruction=regen_prompt_payload.system_instruction,
                response_model=QuestionListDTO,
                fallback_model=None,
                timeout_seconds=regeneration_call_timeout_seconds,
                call_purpose=f"regeneration_attempt_{regeneration_attempt}",
            )

            regen_dto_list = regen_result_dto.questions or []
            regen_mapped_questions = self._safe_map_questions(
                dto_list=regen_dto_list,
                fallback_topic=fallback_topic,
                fallback_difficulty_level=fallback_difficulty_level,
                stage_label=f"regeneration_attempt_{regeneration_attempt}",
                blueprint=blueprint,
            )
            regen_failed_count = len(regen_dto_list) - len(regen_mapped_questions)
            regen_mapped_questions = self._deduplicate_questions(
                questions=regen_mapped_questions,
                stage_label=f"regeneration_attempt_{regeneration_attempt}_batch",
            )

            previous_count = len(questions)
            questions = self._deduplicate_questions(
                questions=questions + regen_mapped_questions,
                stage_label=f"regeneration_attempt_{regeneration_attempt}_merge",
            )
            actual_added = len(questions) - previous_count
            missing_count = required_count - len(questions)
            if actual_added == 0:
                stalled_attempts += 1
            else:
                stalled_attempts = 0

            LOGGER.info(
                (
                    "Regeneration attempt %s finished. Added=%s, Failed mapping=%s, "
                    "Remaining missing=%s stalled_attempts=%s."
                ),
                regeneration_attempt,
                actual_added,
                regen_failed_count,
                missing_count,
                stalled_attempts,
            )
            post_regen_coverage = self._evaluate_blueprint_coverage(
                blueprint=blueprint,
                questions=questions,
            )
            missing_total_delta = (
                pre_regen_coverage.missing_total_count - post_regen_coverage.missing_total_count
            )
            missing_topic_delta = (
                sum(pre_regen_coverage.missing_topic_counts.values())
                - sum(post_regen_coverage.missing_topic_counts.values())
            )
            missing_difficulty_delta = (
                sum(pre_regen_coverage.missing_difficulty_counts.values())
                - sum(post_regen_coverage.missing_difficulty_counts.values())
            )
            LOGGER.info(
                (
                    "Regeneration batch delta (attempt=%s): focus='%s' "
                    "added_questions=%s missing_total_delta=%s "
                    "missing_topic_delta=%s missing_difficulty_delta=%s"
                ),
                regeneration_attempt,
                target_batch.focus_label,
                actual_added,
                missing_total_delta,
                missing_topic_delta,
                missing_difficulty_delta,
            )
            self._log_coverage_gaps(
                snapshot=post_regen_coverage,
                stage_label=f"regeneration_attempt_{regeneration_attempt}_post",
            )
            if stalled_attempts >= _RECOVERY_STALL_LIMIT:
                LOGGER.warning(
                    (
                        "Regeneration stalled for %s consecutive attempts. "
                        "Breaking recovery loop early. remaining_missing_count=%s"
                    ),
                    stalled_attempts,
                    missing_count,
                )
                break

        if missing_count > 0:
            raise ValueError(
                (
                    "Unable to generate enough questions after regeneration. "
                    f"missing_count={missing_count} attempts={regeneration_attempt} "
                    f"max_attempts={max_attempts}."
                )
            )

        if len(questions) > required_count:
            questions = questions[:required_count]
        return questions

    @staticmethod
    def _select_recovery_batch_size(missing_count: int) -> int:
        """Return bounded per-attempt regeneration target count."""

        if missing_count <= 0:
            return 1
        return min(max(1, _TARGETED_RECOVERY_BATCH_SIZE), missing_count)

    def _build_regeneration_target_batch(
        self,
        blueprint: ExamBlueprint,
        coverage_snapshot: _CoverageSnapshot,
        missing_count: int,
        stalled_attempts: int,
    ) -> _RegenerationTargetBatch:
        """Build a small targeted batch plan from remaining blueprint gaps."""

        target_count = self._select_recovery_batch_size(missing_count=missing_count)
        must_include_canonical = {
            self._normalize_topic_key(topic)
            for topic in blueprint.must_include_topics
            if self._normalize_topic_key(topic)
        }
        missing_topic_counts = {
            key: int(value)
            for key, value in coverage_snapshot.missing_topic_counts.items()
            if int(value) > 0
        }
        must_missing_topic_counts = {
            topic: count
            for topic, count in missing_topic_counts.items()
            if topic in must_include_canonical
        }
        other_missing_topic_counts = {
            topic: count
            for topic, count in missing_topic_counts.items()
            if topic not in must_include_canonical
        }

        requested_difficulty_targets: dict[int, int] = {}
        requested_topic_targets_canonical: dict[str, int] = {}
        remaining_budget = target_count

        reserve_for_must_topics = 0
        if stalled_attempts >= 2 and must_missing_topic_counts and remaining_budget >= 2:
            reserve_for_must_topics = 1
            LOGGER.info(
                (
                    "Regeneration target tuning: reserving one slot for must-have topics "
                    "after repeated stalls. stalled_attempts=%s"
                ),
                stalled_attempts,
            )

        difficulty_budget = max(remaining_budget - reserve_for_must_topics, 0)
        sorted_missing_difficulties = sorted(
            (
                (int(level), int(count))
                for level, count in coverage_snapshot.missing_difficulty_counts.items()
                if int(count) > 0
            ),
            key=lambda item: (-item[1], -item[0], item[0]),
        )
        for level, count in sorted_missing_difficulties:
            if difficulty_budget <= 0:
                break
            requested = min(count, difficulty_budget)
            requested_difficulty_targets[level] = requested
            difficulty_budget -= requested
            remaining_budget -= requested

        for topic_counts in (must_missing_topic_counts, other_missing_topic_counts):
            if remaining_budget <= 0:
                break
            sorted_topics = sorted(
                topic_counts.items(),
                key=lambda item: (
                    -item[1],
                    coverage_snapshot.topic_display_names.get(
                        item[0],
                        self._humanize_topic_label(item[0]),
                    ).lower(),
                ),
            )
            for topic_key, missing_topic_count in sorted_topics:
                if remaining_budget <= 0:
                    break
                requested = min(int(missing_topic_count), remaining_budget)
                requested_topic_targets_canonical[topic_key] = requested
                remaining_budget -= requested

        if not requested_difficulty_targets and not requested_topic_targets_canonical:
            for level, count in sorted_missing_difficulties:
                requested_difficulty_targets[level] = min(count, target_count)
                break

        focus_parts: list[str] = []
        if requested_difficulty_targets:
            focus_parts.append("missing_difficulty")
        if any(topic in must_include_canonical for topic in requested_topic_targets_canonical):
            focus_parts.append("must_include_topics")
        if any(topic not in must_include_canonical for topic in requested_topic_targets_canonical):
            focus_parts.append("topic_coverage")
        if not focus_parts:
            focus_parts.append("targeted_recovery")

        missing_topic_targets = self._humanize_topic_count_dict(
            topic_counts=requested_topic_targets_canonical,
            topic_display_names=coverage_snapshot.topic_display_names,
        )
        return _RegenerationTargetBatch(
            target_count=target_count,
            focus_label="+".join(focus_parts),
            missing_topic_targets=missing_topic_targets,
            missing_difficulty_targets=requested_difficulty_targets,
        )

    @staticmethod
    def _resolve_generation_deadline_seconds() -> float:
        """Resolve hard deadline budget for one generation request."""

        raw_value = os.getenv(
            "QUESTION_GENERATION_DEADLINE_SECONDS",
            str(_DEFAULT_GENERATION_DEADLINE_SECONDS),
        ).strip()
        try:
            parsed = float(raw_value)
        except ValueError:
            LOGGER.warning(
                "Invalid QUESTION_GENERATION_DEADLINE_SECONDS='%s'. Falling back to %.1fs.",
                raw_value,
                _DEFAULT_GENERATION_DEADLINE_SECONDS,
            )
            return _DEFAULT_GENERATION_DEADLINE_SECONDS
        if parsed <= 0:
            LOGGER.warning(
                "QUESTION_GENERATION_DEADLINE_SECONDS must be > 0. Falling back to %.1fs.",
                _DEFAULT_GENERATION_DEADLINE_SECONDS,
            )
            return _DEFAULT_GENERATION_DEADLINE_SECONDS
        return parsed

    @staticmethod
    def _resolve_orchestrator_max_retries() -> int:
        """Resolve LLM orchestrator retry count for question generation calls."""

        raw_value = os.getenv(
            "QUESTION_LLM_MAX_RETRIES",
            str(_DEFAULT_QUESTION_ORCHESTRATOR_RETRIES),
        ).strip()
        try:
            parsed = int(raw_value)
        except ValueError:
            LOGGER.warning(
                "Invalid QUESTION_LLM_MAX_RETRIES='%s'. Falling back to %s.",
                raw_value,
                _DEFAULT_QUESTION_ORCHESTRATOR_RETRIES,
            )
            return _DEFAULT_QUESTION_ORCHESTRATOR_RETRIES
        if parsed < 0:
            LOGGER.warning(
                "Negative QUESTION_LLM_MAX_RETRIES='%s'. Falling back to %s.",
                raw_value,
                _DEFAULT_QUESTION_ORCHESTRATOR_RETRIES,
            )
            return _DEFAULT_QUESTION_ORCHESTRATOR_RETRIES
        return parsed

    def _resolve_generation_call_timeout_seconds(self, generation_deadline: float | None) -> float:
        """Resolve per-LLM-call timeout bounded by remaining generation budget."""

        provider_timeout_diagnostics = self._orchestrator.get_provider_timeout_diagnostics()
        provider_timeout_seconds = self._coerce_positive_float(
            provider_timeout_diagnostics.get("provider_timeout_seconds")
        )
        provider_max_attempts = self._coerce_positive_int(
            provider_timeout_diagnostics.get("provider_max_attempts")
        )
        provider_budget_seconds = self._coerce_positive_float(
            provider_timeout_diagnostics.get("provider_budget_seconds")
        )

        raw_value = os.getenv(
            "QUESTION_GENERATION_CALL_TIMEOUT_SECONDS",
            str(_DEFAULT_GENERATION_CALL_TIMEOUT_SECONDS),
        ).strip()
        try:
            parsed = float(raw_value)
        except ValueError:
            LOGGER.warning(
                "Invalid QUESTION_GENERATION_CALL_TIMEOUT_SECONDS='%s'. Falling back to %.1fs.",
                raw_value,
                _DEFAULT_GENERATION_CALL_TIMEOUT_SECONDS,
            )
            parsed = _DEFAULT_GENERATION_CALL_TIMEOUT_SECONDS
        if parsed <= 0:
            parsed = _DEFAULT_GENERATION_CALL_TIMEOUT_SECONDS

        if provider_budget_seconds is not None and parsed < provider_budget_seconds:
            LOGGER.info(
                (
                    "Elevating generation call timeout to provider retry budget. "
                    "configured_call_timeout_seconds=%.1f provider_timeout_seconds=%s "
                    "provider_max_attempts=%s provider_budget_seconds=%.1f"
                ),
                parsed,
                provider_timeout_seconds,
                provider_max_attempts,
                provider_budget_seconds,
            )
            parsed = provider_budget_seconds

        if generation_deadline is None:
            LOGGER.info(
                (
                    "Resolved generation call timeout. effective_timeout_seconds=%.1f "
                    "provider_timeout_seconds=%s provider_max_attempts=%s provider_budget_seconds=%s"
                ),
                parsed,
                provider_timeout_seconds,
                provider_max_attempts,
                provider_budget_seconds,
            )
            return parsed

        remaining = generation_deadline - time.monotonic()
        if remaining <= 0.0:
            raise ValueError("Question generation deadline exceeded before LLM call.")
        bounded_timeout = min(parsed, remaining)
        if provider_budget_seconds is not None and bounded_timeout < provider_budget_seconds:
            LOGGER.warning(
                (
                    "Generation deadline bounds per-call timeout below provider retry budget. "
                    "bounded_timeout_seconds=%.1f provider_budget_seconds=%.1f "
                    "remaining_deadline_seconds=%.1f"
                ),
                bounded_timeout,
                provider_budget_seconds,
                remaining,
            )
        LOGGER.info(
            (
                "Resolved generation call timeout. effective_timeout_seconds=%.1f "
                "provider_timeout_seconds=%s provider_max_attempts=%s provider_budget_seconds=%s "
                "remaining_deadline_seconds=%.1f"
            ),
            bounded_timeout,
            provider_timeout_seconds,
            provider_max_attempts,
            provider_budget_seconds,
            remaining,
        )
        return bounded_timeout

    @staticmethod
    def _coerce_positive_float(value: object) -> float | None:
        """Coerce runtime value to positive float when possible."""

        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            parsed = float(value)
            if parsed > 0:
                return parsed
        return None

    @staticmethod
    def _coerce_positive_int(value: object) -> int | None:
        """Coerce runtime value to positive int when possible."""

        if isinstance(value, bool):
            return None
        if isinstance(value, int) and value > 0:
            return value
        if isinstance(value, float) and value.is_integer() and int(value) > 0:
            return int(value)
        return None

    @staticmethod
    def _resolve_validation_timeout_seconds() -> float:
        """Resolve per-question validator timeout budget."""

        raw_value = os.getenv(
            "QUESTION_VALIDATION_TIMEOUT_SECONDS",
            str(_DEFAULT_VALIDATION_TIMEOUT_SECONDS),
        ).strip()
        try:
            parsed = float(raw_value)
        except ValueError:
            LOGGER.warning(
                "Invalid QUESTION_VALIDATION_TIMEOUT_SECONDS='%s'. Falling back to %.1fs.",
                raw_value,
                _DEFAULT_VALIDATION_TIMEOUT_SECONDS,
            )
            return _DEFAULT_VALIDATION_TIMEOUT_SECONDS
        if parsed <= 0:
            LOGGER.warning(
                "QUESTION_VALIDATION_TIMEOUT_SECONDS must be > 0. Falling back to %.1fs.",
                _DEFAULT_VALIDATION_TIMEOUT_SECONDS,
            )
            return _DEFAULT_VALIDATION_TIMEOUT_SECONDS
        return parsed

    @staticmethod
    def _resolve_validation_concurrency() -> int:
        """Resolve max concurrent validation calls."""

        raw_value = os.getenv(
            "QUESTION_VALIDATION_CONCURRENCY",
            str(_DEFAULT_VALIDATION_CONCURRENCY),
        ).strip()
        try:
            parsed = int(raw_value)
        except ValueError:
            LOGGER.warning(
                "Invalid QUESTION_VALIDATION_CONCURRENCY='%s'. Falling back to %s.",
                raw_value,
                _DEFAULT_VALIDATION_CONCURRENCY,
            )
            return _DEFAULT_VALIDATION_CONCURRENCY
        if parsed <= 0:
            LOGGER.warning(
                "QUESTION_VALIDATION_CONCURRENCY must be > 0. Falling back to %s.",
                _DEFAULT_VALIDATION_CONCURRENCY,
            )
            return _DEFAULT_VALIDATION_CONCURRENCY
        return parsed

    def _deduplicate_questions(self, questions: list[Question], stage_label: str) -> list[Question]:
        """Remove deterministic duplicates by normalized question text.

        Normalization rule:
        - `question_text.strip().lower()`

        Args:
            questions: Candidate questions.
            stage_label: Flow stage label used for logging.

        Returns:
            Deduplicated question list preserving first-seen order.
        """

        seen: set[str] = set()
        deduplicated: list[Question] = []
        duplicate_count = 0

        for question in questions:
            normalized_text = question.question_text.strip().lower()
            if normalized_text in seen:
                duplicate_count += 1
                continue
            seen.add(normalized_text)
            deduplicated.append(question)

        if duplicate_count > 0:
            LOGGER.info(
                "Deduplication stage '%s': duplicates_found=%s questions_eliminated=%s",
                stage_label,
                duplicate_count,
                duplicate_count,
            )

        return deduplicated

    def _record_feedback_batch(
        self,
        questions: list[Question],
        validation_results: list[ValidationResult],
        subject: SubjectType,
        was_fixed: bool,
        user_id: str,
    ) -> None:
        """Record feedback entries for a validated question batch.

        Args:
            questions: Questions aligned with validation outputs.
            validation_results: Validation results aligned with questions.
            subject: Subject domain of the generation flow.
            was_fixed: Whether the batch belongs to the fix loop.
            user_id: User identifier.

        Raises:
            ValueError: If list lengths do not match.
        """

        if len(questions) != len(validation_results):
            raise ValueError("questions and validation_results must have the same length.")

        for question, validation in zip(questions, validation_results):
            validation_score = self._derive_validation_score(
                validation_result=validation,
                was_fixed=was_fixed,
            )
            confidence_score = self._derive_confidence_score(
                validation_result=validation,
                validation_score=validation_score,
            )
            reward = self._derive_reward(
                validation_result=validation,
                validation_score=validation_score,
                confidence_score=confidence_score,
            )
            feedback_entry = GenerationFeedback(
                user_id=user_id,
                subject=subject,
                topic=question.topic,
                difficulty_level=int(question.difficulty_level),
                is_valid=validation.is_valid,
                was_fixed=was_fixed,
                validation_score=validation_score,
                confidence_score=confidence_score,
                reward=reward,
            )
            feedback = self._feedback_service.record_feedback(
                feedback=feedback_entry,
            )
            if feedback.reward is not None:
                self._adaptive_engine.apply_reward_feedback(
                    user_id=user_id,
                    reward=feedback.reward,
                )
                LOGGER.info(
                    (
                        "Generator reward loop: topic='%s' difficulty=%s reward=%.4f "
                        "policy_update_triggered=%s reward_source=RewardService"
                    ),
                    question.topic,
                    int(question.difficulty_level),
                    feedback.reward,
                    True,
                )

    @staticmethod
    def _derive_validation_score(validation_result: ValidationResult, was_fixed: bool) -> float:
        """Derive normalized validation score from validation outcome.

        Args:
            validation_result: Validation result returned by critic service.
            was_fixed: Whether the question belongs to fix loop.

        Returns:
            Validation score in [0, 1].
        """

        if not validation_result.is_valid:
            return 0.10
        if was_fixed:
            return 0.60
        return 0.90

    @staticmethod
    def _derive_confidence_score(validation_result: ValidationResult, validation_score: float) -> float:
        """Blend validator confidence with validation-status prior.

        Args:
            validation_result: Validation result returned by critic service.
            validation_score: Derived validation score in [0, 1].

        Returns:
            Confidence score in [0, 1].
        """

        blended = (validation_score + validation_result.confidence_score) / 2.0
        return min(max(blended, 0.0), 1.0)

    def _derive_reward(
        self,
        validation_result: ValidationResult,
        validation_score: float,
        confidence_score: float,
    ) -> float:
        """Compute deterministic reward using `RewardService`.

        Args:
            validation_result: Validation result for one question.
            validation_score: Derived validation score in [0, 1].
            confidence_score: Derived confidence score in [0, 1].

        Returns:
            Reward in [0, 1], capped below 0.2 for invalid questions.
        """

        reward = self._reward_service.compute_reward(
            validation_score=validation_score,
            confidence_score=confidence_score,
            mastery_delta=0.0,
        )
        if not validation_result.is_valid:
            return min(reward, 0.19)
        return reward

    def _log_performance_snapshot(
        self,
        blueprint: ExamBlueprint,
        stage_label: str,
        user_id: str,
    ) -> None:
        """Log historical performance snapshot for top topic and difficulties.

        Args:
            blueprint: Blueprint used to resolve relevant topics and levels.
            stage_label: Label describing snapshot timing.
            user_id: User identifier.
        """

        average_confidence = self._feedback_service.get_average_confidence(user_id=user_id)
        LOGGER.info(
            "Performance snapshot (%s): average_confidence=%.3f",
            stage_label,
            average_confidence,
        )

        topic_name = self._top_topic_name(blueprint.topic_weights)
        if topic_name:
            topic_rate = self._feedback_service.get_topic_performance(topic_name, user_id=user_id)
            topic_confidence = self._feedback_service.get_topic_confidence(topic_name, user_id=user_id)
            LOGGER.info(
                "Performance snapshot (%s): topic='%s' success_rate=%.3f confidence=%.3f",
                stage_label,
                topic_name,
                topic_rate,
                topic_confidence,
            )

        for level in sorted(blueprint.difficulty_distribution):
            difficulty_rate = self._feedback_service.get_difficulty_performance(level, user_id=user_id)
            difficulty_confidence = self._feedback_service.get_difficulty_confidence(level, user_id=user_id)
            LOGGER.info(
                "Performance snapshot (%s): difficulty_level=%s success_rate=%.3f confidence=%.3f",
                stage_label,
                level,
                difficulty_rate,
                difficulty_confidence,
            )

    def _log_validation_performance(
        self,
        questions: list[Question],
        stage_label: str,
        user_id: str,
    ) -> None:
        """Log performance rates for topics and difficulty levels in a batch.

        Args:
            questions: Evaluated question batch.
            stage_label: Label describing validation stage.
            user_id: User identifier.
        """

        average_confidence = self._feedback_service.get_average_confidence(user_id=user_id)
        LOGGER.info(
            "Validation performance (%s): average_confidence=%.3f",
            stage_label,
            average_confidence,
        )

        topics = sorted({question.topic.strip() for question in questions if question.topic.strip()})
        for topic in topics:
            topic_rate = self._feedback_service.get_topic_performance(topic, user_id=user_id)
            topic_confidence = self._feedback_service.get_topic_confidence(topic, user_id=user_id)
            LOGGER.info(
                "Validation performance (%s): topic='%s' success_rate=%.3f confidence=%.3f",
                stage_label,
                topic,
                topic_rate,
                topic_confidence,
            )

        difficulty_levels = sorted({int(question.difficulty_level) for question in questions})
        for level in difficulty_levels:
            difficulty_rate = self._feedback_service.get_difficulty_performance(level, user_id=user_id)
            difficulty_confidence = self._feedback_service.get_difficulty_confidence(level, user_id=user_id)
            LOGGER.info(
                "Validation performance (%s): difficulty_level=%s success_rate=%.3f confidence=%.3f",
                stage_label,
                level,
                difficulty_rate,
                difficulty_confidence,
            )

    @staticmethod
    def _top_topic_name(topic_weights: list[TopicWeight]) -> str:
        """Return highest-weight topic name.

        Args:
            topic_weights: Blueprint topic weights.

        Returns:
            Top-weight topic name or empty string.
        """

        if not topic_weights:
            return ""
        top_item = max(topic_weights, key=lambda item: item.weight_percentage)
        return top_item.topic_name.strip()

    @staticmethod
    def _dominant_difficulty_level(blueprint: ExamBlueprint) -> int | None:
        """Return difficulty level with highest configured question count.

        Args:
            blueprint: Blueprint containing difficulty distribution.

        Returns:
            Dominant difficulty level or `None` when distribution is empty.
        """

        if not blueprint.difficulty_distribution:
            return None
        sorted_items = sorted(
            blueprint.difficulty_distribution.items(),
            key=lambda item: (-item[1], item[0]),
        )
        return int(sorted_items[0][0])

    def _build_adaptive_topic_order(
        self,
        blueprint: ExamBlueprint,
        user_id: str,
        prioritized_topic: str,
    ) -> tuple[list[str], list[str], list[str], list[str]]:
        """Build mastery-aware topic ordering and weak/strong topic sets.

        Args:
            blueprint: Exam blueprint containing topic weights.
            user_id: User identifier.
            prioritized_topic: Adaptive-engine selected priority topic.

        Returns:
            Tuple of:
            - ordered topic list (highest priority first)
            - weak topic list
            - strong topic list
            - revisit topic list
        """

        lookup_count = max(len(blueprint.topic_weights), 1)
        observed_topics = {topic.lower() for topic in self._feedback_service.list_topics(user_id=user_id)}
        weak_clusters = {
            topic.lower() for topic in self._analytics_service.get_weak_topic_clusters(user_id=user_id)
        }
        strong_clusters = {
            topic.lower() for topic in self._analytics_service.get_strong_topic_clusters(user_id=user_id)
        }
        weak_known = {
            topic.lower()
            for topic in self._student_model.get_weak_topics(top_k=lookup_count, user_id=user_id)
        }
        strong_known = {
            topic.lower()
            for topic in self._student_model.get_strong_topics(top_k=lookup_count, user_id=user_id)
        }

        scored_topics: list[tuple[str, float]] = []
        weak_topics: list[str] = []
        strong_topics: list[str] = []
        revisit_topics: list[str] = []

        for topic_weight in blueprint.topic_weights:
            topic = topic_weight.topic_name.strip()
            if not topic:
                continue

            has_feedback = topic.lower() in observed_topics
            mastery = (
                self._student_model.get_effective_mastery(topic, user_id=user_id)
                if has_feedback
                else 0.50
            )
            original_weight = float(topic_weight.weight_percentage)
            adjusted_weight = original_weight
            reasons: list[str] = []
            should_revisit = (
                self._student_model.should_revisit_topic(topic, user_id=user_id)
                if has_feedback
                else False
            )

            if should_revisit:
                adjusted_weight *= 1.45
                weak_topics.append(topic)
                revisit_topics.append(topic)
                reasons.append("revisit_low_and_stale")
            elif (
                topic.lower() in weak_known
                or topic.lower() in weak_clusters
                or (has_feedback and mastery < 0.45)
            ):
                adjusted_weight *= 1.35
                weak_topics.append(topic)
                reasons.append("weak_topic_boost")

            if (
                topic.lower() in strong_known
                or topic.lower() in strong_clusters
                or (has_feedback and mastery > 0.75)
            ):
                adjusted_weight *= 0.75
                strong_topics.append(topic)
                reasons.append("strong_topic_reduce")

            if adjusted_weight != original_weight:
                LOGGER.info(
                    "Topic boost decision: topic='%s' mastery=%.3f original=%.2f adjusted=%.2f reason=%s",
                    topic,
                    mastery,
                    original_weight,
                    adjusted_weight,
                    ",".join(reasons),
                )

            LOGGER.info(
                "Topic selection rationale: topic='%s' mastery=%.3f selected_weight=%.2f feedback=%s",
                topic,
                mastery,
                adjusted_weight,
                has_feedback,
            )
            scored_topics.append((topic, adjusted_weight))

        ordered_topics = self._schedule_topics_for_exam(
            scored_topics=scored_topics,
            revisit_topics=revisit_topics,
            prioritized_topic=prioritized_topic,
        )
        weak_topics = list(dict.fromkeys(weak_topics))
        strong_topics = list(dict.fromkeys(strong_topics))
        revisit_topics = list(dict.fromkeys(revisit_topics))
        return ordered_topics, weak_topics, strong_topics, revisit_topics

    def _schedule_topics_for_exam(
        self,
        scored_topics: list[tuple[str, float]],
        revisit_topics: list[str],
        prioritized_topic: str,
    ) -> list[str]:
        """Schedule topics for exam generation with revisit priority.

        Args:
            scored_topics: Topic-weight tuples after mastery adjustments.
            revisit_topics: Topics marked for revisit priority.
            prioritized_topic: Adaptive-engine selected priority topic.

        Returns:
            Deterministically ordered topic list.
        """

        revisit_lookup = {topic.lower() for topic in revisit_topics}
        sorted_topics = sorted(
            scored_topics,
            key=lambda item: (
                item[0].lower() not in revisit_lookup,
                -item[1],
                item[0].lower(),
            ),
        )
        ordered_topics = [topic for topic, _ in sorted_topics]
        normalized_priority = prioritized_topic.strip().lower()
        if normalized_priority:
            for index, topic in enumerate(ordered_topics):
                if topic.strip().lower() == normalized_priority:
                    ordered_topics.insert(0, ordered_topics.pop(index))
                    break
        if revisit_topics:
            LOGGER.info(
                "Adaptive topic scheduling applied. revisit_topics=%s ordered_topics=%s",
                list(dict.fromkeys(revisit_topics)),
                ordered_topics,
            )
        return ordered_topics

    def _build_mastery_adapted_blueprint(
        self,
        blueprint: ExamBlueprint,
        weak_topics: list[str],
        strong_topics: list[str],
        user_id: str,
    ) -> ExamBlueprint:
        """Build a mastery-adapted blueprint with normalized topic weights.

        Args:
            blueprint: Original blueprint.
            weak_topics: Topics that should be emphasized.
            strong_topics: Topics that should be de-emphasized.
            user_id: User identifier.

        Returns:
            Adapted blueprint where `topic_weights` are rebalanced according to
            observed mastery.
        """

        observed_topics = {topic.lower() for topic in self._feedback_service.list_topics(user_id=user_id)}
        weak_lookup = {topic.lower() for topic in weak_topics}
        strong_lookup = {topic.lower() for topic in strong_topics}
        adjusted_rows: list[tuple[TopicWeight, float]] = []

        for topic_weight in blueprint.topic_weights:
            topic = topic_weight.topic_name.strip()
            has_feedback = topic.lower() in observed_topics
            mastery = (
                self._student_model.get_effective_mastery(topic, user_id=user_id)
                if has_feedback
                else 0.50
            )
            should_revisit = (
                self._student_model.should_revisit_topic(topic, user_id=user_id)
                if has_feedback
                else False
            )
            days_since_seen = self._feedback_service.get_topic_days_since_last_seen(
                topic,
                user_id=user_id,
            )
            adjusted_weight = float(topic_weight.weight_percentage)

            if should_revisit:
                adjusted_weight *= 1.45
                LOGGER.info(
                    "Topic boosted for revisit scheduling: topic='%s' effective_mastery=%.3f days_since_seen=%s",
                    topic,
                    mastery,
                    days_since_seen,
                )
            elif topic.lower() in weak_lookup or (has_feedback and mastery < 0.45):
                adjusted_weight *= 1.35
            if topic.lower() in strong_lookup or (has_feedback and mastery > 0.75):
                adjusted_weight *= 0.75
            adjusted_rows.append((topic_weight, adjusted_weight))

        total_adjusted = sum(weight for _, weight in adjusted_rows)
        if total_adjusted <= 0:
            return blueprint

        normalized_weights = [(weight / total_adjusted) * 100.0 for _, weight in adjusted_rows]
        normalized_weights[-1] += 100.0 - sum(normalized_weights)

        adapted_topic_weights = [
            TopicWeight(
                topic_name=topic_weight.topic_name,
                weight_percentage=normalized_weight,
                last_asked_year=topic_weight.last_asked_year,
            )
            for (topic_weight, _), normalized_weight in zip(adjusted_rows, normalized_weights)
        ]

        LOGGER.info(
            "Mastery-adapted topic weights applied. weak_topics=%s strong_topics=%s",
            weak_topics,
            strong_topics,
        )

        return ExamBlueprint(
            format=blueprint.format,
            subject=blueprint.subject,
            difficulty_distribution=dict(blueprint.difficulty_distribution),
            topic_weights=adapted_topic_weights,
            total_question_count=blueprint.total_question_count,
            must_include_topics=list(blueprint.must_include_topics),
        )

    def _augment_dynamic_rules_with_student_model(
        self,
        dynamic_rules: DynamicRules,
        weak_topics: list[str],
        strong_topics: list[str],
        average_confidence: float,
        weighted_difficulty_readiness: float,
        revisit_topics: list[str],
        difficulty_recommendation: int,
        learning_velocity: float,
        selected_topic: str,
        topic_exploration: bool,
        difficulty_exploration: bool,
    ) -> None:
        """Augment dynamic rules using student model outputs.

        Args:
            dynamic_rules: Mutable dynamic rule dictionary.
            weak_topics: Weak topic list.
            strong_topics: Strong topic list.
            average_confidence: Global confidence mean in [0, 1].
            weighted_difficulty_readiness: Weighted readiness score across
                blueprint difficulty targets.
            revisit_topics: Topics selected for low-mastery stale revisit.
            difficulty_recommendation: Analytics-driven difficulty suggestion.
            learning_velocity: User learning velocity estimate.
            selected_topic: Adaptive-engine selected topic.
            topic_exploration: Whether topic decision came from exploration.
            difficulty_exploration: Whether difficulty decision came from
                exploration.
        """

        existing_generation_rules: list[str] = []
        raw_generation_rules = dynamic_rules.get("generation_rules")
        if isinstance(raw_generation_rules, list):
            existing_generation_rules = [
                item.strip() for item in raw_generation_rules if isinstance(item, str) and item.strip()
            ]

        if weak_topics:
            existing_generation_rules.append(
                "focus_weak_topics etkin: zayıf konulardan daha fazla soru üret."
            )
        if revisit_topics:
            existing_generation_rules.append(
                "Revisit planı etkin: düşük mastery ve uzun süredir görülmeyen konuları önceliklendir."
            )
        if strong_topics:
            existing_generation_rules.append(
                "avoid_strong_topics etkin: güçlü konulardan daha az soru üret."
            )

        if average_confidence < 0.45 or weighted_difficulty_readiness < 0.45:
            existing_generation_rules.append(
                "Genel confidence düşük: nispeten daha kolay zorluk seviyelerini önceliklendir."
            )
        elif average_confidence > 0.75 and weighted_difficulty_readiness > 0.75:
            existing_generation_rules.append(
                "Genel confidence yüksek: nispeten daha zor zorluk seviyelerini artır."
            )

        existing_generation_rules.append(
            "Analytics difficulty recommendation: "
            f"{difficulty_recommendation}. difficulty_level seçimlerinde bu öneriyi merkez al."
        )
        if selected_topic.strip():
            existing_generation_rules.append(
                f"Adaptive topic recommendation: {selected_topic}. Soru kapsamında bu topic'i önceliklendir."
            )
        if topic_exploration or difficulty_exploration:
            existing_generation_rules.append(
                "Adaptive engine exploration modu aktif; farklı varyasyonları kontrollü şekilde dene."
            )
        else:
            existing_generation_rules.append(
                "Adaptive engine exploitation modu aktif; mevcut güçlü sinyallere sadık kal."
            )
        if learning_velocity < 0.0:
            existing_generation_rules.append(
                "Learning velocity negatif: difficulty seviyesini bir kademe daha muhafazakar seç."
            )
        elif learning_velocity > 0.08:
            existing_generation_rules.append(
                "Learning velocity pozitif: difficulty seviyesini öneri çevresinde kontrollü artır."
            )

        dynamic_rules["generation_rules"] = existing_generation_rules
        dynamic_rules["focus_weak_topics"] = bool(weak_topics)
        dynamic_rules["avoid_strong_topics"] = bool(strong_topics)

    def _weighted_difficulty_readiness(self, blueprint: ExamBlueprint, user_id: str) -> float:
        """Compute weighted difficulty readiness for blueprint distribution.

        Args:
            blueprint: Exam blueprint with difficulty distribution.
            user_id: User identifier.

        Returns:
            Weighted readiness score in [0, 1].
        """

        total_count = sum(blueprint.difficulty_distribution.values())
        if total_count <= 0:
            return 0.0

        weighted_total = 0.0
        for level, count in blueprint.difficulty_distribution.items():
            weighted_total += self._student_model.get_difficulty_readiness(level, user_id=user_id) * count
        return weighted_total / total_count

    @staticmethod
    def _extract_plan_topic(next_question_plan: dict[str, str | int | bool]) -> str:
        """Extract selected topic from adaptive plan payload.

        Args:
            next_question_plan: Adaptive decision plan payload.

        Returns:
            Normalized selected topic or empty string.
        """

        topic_value = next_question_plan.get("topic")
        if isinstance(topic_value, str):
            return topic_value.strip()
        return ""

    @staticmethod
    def _extract_plan_difficulty(next_question_plan: dict[str, str | int | bool]) -> int:
        """Extract selected difficulty from adaptive plan payload.

        Args:
            next_question_plan: Adaptive decision plan payload.

        Returns:
            Difficulty in range [1, 10].
        """

        difficulty_value = next_question_plan.get("difficulty")
        if isinstance(difficulty_value, int):
            return min(max(difficulty_value, 1), 10)
        return 5

    @staticmethod
    def _extract_plan_bool(next_question_plan: dict[str, str | int | bool], key: str) -> bool:
        """Extract boolean flag from adaptive plan payload.

        Args:
            next_question_plan: Adaptive decision plan payload.
            key: Target key.

        Returns:
            Boolean value if present; otherwise `False`.
        """

        raw_value = next_question_plan.get(key)
        if isinstance(raw_value, bool):
            return raw_value
        return False

    def _evaluate_blueprint_coverage(
        self,
        blueprint: ExamBlueprint,
        questions: list[Question],
    ) -> _CoverageSnapshot:
        """Evaluate deterministic coverage gaps against blueprint targets."""

        topic_display_names = self._build_topic_display_name_map(blueprint=blueprint)
        expected_topic_counts = self._expected_topic_counts_from_weights(blueprint=blueprint)
        actual_topic_counts: dict[str, int] = {}
        for question in questions:
            normalized_topic = self._normalize_topic_key(question.topic)
            if not normalized_topic:
                continue
            actual_topic_counts[normalized_topic] = actual_topic_counts.get(normalized_topic, 0) + 1

        expected_difficulty_counts = {
            int(level): int(count) for level, count in blueprint.difficulty_distribution.items()
        }
        actual_difficulty_counts: dict[int, int] = {}
        for question in questions:
            level = int(question.difficulty_level)
            actual_difficulty_counts[level] = actual_difficulty_counts.get(level, 0) + 1

        missing_topic_counts: dict[str, int] = {}
        excess_topic_counts: dict[str, int] = {}
        for topic_name, expected_count in expected_topic_counts.items():
            actual_count = actual_topic_counts.get(topic_name, 0)
            if actual_count < expected_count:
                missing_topic_counts[topic_name] = expected_count - actual_count
            elif actual_count > expected_count:
                excess_topic_counts[topic_name] = actual_count - expected_count

        for required_topic in blueprint.must_include_topics:
            normalized_topic = self._normalize_topic_key(required_topic)
            if not normalized_topic:
                continue
            actual_count = actual_topic_counts.get(normalized_topic, 0)
            if actual_count < 1:
                missing_topic_counts[normalized_topic] = max(
                    missing_topic_counts.get(normalized_topic, 0),
                    1 - actual_count,
                )

        missing_difficulty_counts: dict[int, int] = {}
        excess_difficulty_counts: dict[int, int] = {}
        for level, expected_count in expected_difficulty_counts.items():
            actual_count = actual_difficulty_counts.get(level, 0)
            if actual_count < expected_count:
                missing_difficulty_counts[level] = expected_count - actual_count
            elif actual_count > expected_count:
                excess_difficulty_counts[level] = actual_count - expected_count

        return _CoverageSnapshot(
            total_expected_count=blueprint.total_question_count,
            total_actual_count=len(questions),
            missing_total_count=max(blueprint.total_question_count - len(questions), 0),
            expected_topic_counts=expected_topic_counts,
            actual_topic_counts=actual_topic_counts,
            missing_topic_counts=missing_topic_counts,
            excess_topic_counts=excess_topic_counts,
            expected_difficulty_counts=expected_difficulty_counts,
            actual_difficulty_counts=actual_difficulty_counts,
            missing_difficulty_counts=missing_difficulty_counts,
            excess_difficulty_counts=excess_difficulty_counts,
            topic_display_names=topic_display_names,
        )

    def _expected_topic_counts_from_weights(self, blueprint: ExamBlueprint) -> dict[str, int]:
        """Convert weighted topic percentages into deterministic integer targets."""

        topic_weights: dict[str, float] = {}
        for topic_weight in blueprint.topic_weights:
            normalized_topic = self._normalize_topic_key(topic_weight.topic_name)
            if not normalized_topic:
                continue
            topic_weights[normalized_topic] = topic_weights.get(normalized_topic, 0.0) + float(
                topic_weight.weight_percentage
            )
        if not topic_weights:
            return {}

        total_expected = blueprint.total_question_count
        base_counts: dict[str, int] = {}
        remainders: list[tuple[float, str]] = []
        for topic_name in sorted(topic_weights):
            raw_target = (topic_weights[topic_name] * total_expected) / 100.0
            base_count = int(raw_target)
            base_counts[topic_name] = base_count
            remainders.append((raw_target - base_count, topic_name))

        remaining = max(total_expected - sum(base_counts.values()), 0)
        remainders.sort(key=lambda item: (-item[0], item[1]))
        for _, topic_name in remainders[:remaining]:
            base_counts[topic_name] = base_counts.get(topic_name, 0) + 1
        return base_counts

    def _log_coverage_gaps(self, snapshot: _CoverageSnapshot, stage_label: str) -> None:
        """Log coverage diagnostics and unmet blueprint targets."""

        expected_topics_display = self._humanize_topic_count_dict(
            topic_counts=snapshot.expected_topic_counts,
            topic_display_names=snapshot.topic_display_names,
        )
        actual_topics_display = self._humanize_topic_count_dict(
            topic_counts=snapshot.actual_topic_counts,
            topic_display_names=snapshot.topic_display_names,
        )
        missing_topics_display = self._humanize_topic_count_dict(
            topic_counts=snapshot.missing_topic_counts,
            topic_display_names=snapshot.topic_display_names,
        )
        excess_topics_display = self._humanize_topic_count_dict(
            topic_counts=snapshot.excess_topic_counts,
            topic_display_names=snapshot.topic_display_names,
        )
        LOGGER.info(
            (
                "Coverage snapshot (%s): expected_total=%s actual_total=%s missing_total=%s "
                "expected_topics=%s actual_topics=%s expected_difficulty=%s actual_difficulty=%s"
            ),
            stage_label,
            snapshot.total_expected_count,
            snapshot.total_actual_count,
            snapshot.missing_total_count,
            expected_topics_display,
            actual_topics_display,
            snapshot.expected_difficulty_counts,
            snapshot.actual_difficulty_counts,
        )
        if snapshot.missing_topic_counts or snapshot.missing_difficulty_counts:
            LOGGER.warning(
                "Coverage gaps (%s): missing_topics=%s missing_difficulty=%s",
                stage_label,
                missing_topics_display,
                snapshot.missing_difficulty_counts,
            )
        if snapshot.excess_topic_counts or snapshot.excess_difficulty_counts:
            LOGGER.info(
                "Coverage concentration (%s): excess_topics=%s excess_difficulty=%s",
                stage_label,
                excess_topics_display,
                snapshot.excess_difficulty_counts,
            )

    def _check_topic_weight_coverage_alignment(
        self,
        blueprint: ExamBlueprint,
        questions: list[Question],
    ) -> None:
        """Validate question-topic coverage against weighted blueprint targets."""

        coverage = self._evaluate_blueprint_coverage(blueprint=blueprint, questions=questions)
        if coverage.missing_topic_counts:
            missing_topics_display = self._humanize_topic_count_dict(
                topic_counts=coverage.missing_topic_counts,
                topic_display_names=coverage.topic_display_names,
            )
            expected_topics_display = self._humanize_topic_count_dict(
                topic_counts=coverage.expected_topic_counts,
                topic_display_names=coverage.topic_display_names,
            )
            actual_topics_display = self._humanize_topic_count_dict(
                topic_counts=coverage.actual_topic_counts,
                topic_display_names=coverage.topic_display_names,
            )
            LOGGER.error(
                (
                    "Topic weight coverage alignment failed. missing_topics=%s "
                    "expected_topics=%s actual_topics=%s"
                ),
                missing_topics_display,
                expected_topics_display,
                actual_topics_display,
            )
            raise ValueError(
                "Topic weight coverage alignment failed: generated questions under-cover expected topic weights."
            )

    @staticmethod
    def _normalize_topic_key(topic_name: str) -> str:
        """Return canonical topic key for robust coverage comparisons."""

        normalized = topic_name.strip().lower().replace("_", " ")
        normalized = _TOPIC_NON_ALNUM_RE.sub(" ", normalized)
        normalized = _TOPIC_MULTI_SPACE_RE.sub(" ", normalized).strip()
        if not normalized:
            return ""

        raw_tokens = [token for token in _TOPIC_TOKEN_RE.findall(normalized) if token]
        if not raw_tokens:
            return ""

        canonical_tokens: list[str] = []
        acronym_buffer: list[str] = []
        for token in raw_tokens:
            if len(token) == 1 and token.isalpha():
                acronym_buffer.append(token)
                continue
            if acronym_buffer:
                if len(acronym_buffer) >= 2:
                    canonical_tokens.append("".join(acronym_buffer))
                else:
                    canonical_tokens.extend(acronym_buffer)
                acronym_buffer = []
            canonical_tokens.append(token)

        if acronym_buffer:
            if len(acronym_buffer) >= 2:
                canonical_tokens.append("".join(acronym_buffer))
            else:
                canonical_tokens.extend(acronym_buffer)

        canonical_topic = " ".join(canonical_tokens).strip()
        if not canonical_topic:
            return ""
        return _CANONICAL_TOPIC_ALIAS_MAP.get(canonical_topic, canonical_topic)

    @classmethod
    def _humanize_topic_label(cls, raw_topic_name: str) -> str:
        """Build human-friendly topic label from raw topic name."""

        normalized = raw_topic_name.strip().replace("_", " ")
        normalized = _TOPIC_MULTI_SPACE_RE.sub(" ", normalized).strip()
        if not normalized:
            return ""

        raw_tokens = [token for token in _TOPIC_TOKEN_RE.findall(normalized.lower()) if token]
        if not raw_tokens:
            return normalized

        display_tokens: list[str] = []
        acronym_buffer: list[str] = []
        for token in raw_tokens:
            if len(token) == 1 and token.isalpha():
                acronym_buffer.append(token)
                continue
            if acronym_buffer:
                display_tokens.append("".join(acronym_buffer).upper())
                acronym_buffer = []
            if token in _ACRONYM_UPPER_TOKENS:
                display_tokens.append(token.upper())
            else:
                display_tokens.append(token.capitalize())
        if acronym_buffer:
            display_tokens.append("".join(acronym_buffer).upper())
        return " ".join(display_tokens)

    def _build_topic_display_name_map(self, blueprint: ExamBlueprint) -> dict[str, str]:
        """Build canonical-to-display topic label map for logs and prompts."""

        display_map: dict[str, str] = {}
        candidate_topics = [item.topic_name for item in blueprint.topic_weights]
        candidate_topics.extend(blueprint.must_include_topics)
        for raw_topic in candidate_topics:
            canonical_topic = self._normalize_topic_key(raw_topic)
            if not canonical_topic:
                continue
            human_topic = self._humanize_topic_label(raw_topic) or self._humanize_topic_label(canonical_topic)
            existing_label = display_map.get(canonical_topic)
            if existing_label is None:
                display_map[canonical_topic] = human_topic
                continue
            if self._prefer_topic_display_label(candidate=human_topic, current=existing_label):
                display_map[canonical_topic] = human_topic
        return display_map

    @staticmethod
    def _prefer_topic_display_label(candidate: str, current: str) -> bool:
        """Return whether candidate display label is more descriptive."""

        candidate_word_count = len(candidate.split())
        current_word_count = len(current.split())
        if candidate_word_count != current_word_count:
            return candidate_word_count > current_word_count
        return len(candidate) > len(current)

    def _humanize_topic_count_dict(
        self,
        topic_counts: dict[str, int],
        topic_display_names: dict[str, str],
    ) -> dict[str, int]:
        """Convert canonical-topic count dict into human-readable label dict."""

        humanized: dict[str, int] = {}
        for topic_key, count in topic_counts.items():
            display_label = topic_display_names.get(topic_key)
            if display_label is None:
                display_label = self._humanize_topic_label(topic_key)
            humanized[display_label] = humanized.get(display_label, 0) + int(count)
        return {label: humanized[label] for label in sorted(humanized)}

    def _check_question_count_alignment(self, blueprint: ExamBlueprint, questions: list[Question]) -> None:
        """Validate total generated question count against blueprint target.

        Args:
            blueprint: Exam blueprint defining expected question count.
            questions: Final generated question list.

        Raises:
            ValueError: If generated question count does not match blueprint.
        """

        expected_count = blueprint.total_question_count
        actual_count = len(questions)
        if actual_count != expected_count:
            LOGGER.error(
                "Question count alignment failed. expected=%s actual=%s",
                expected_count,
                actual_count,
            )
            raise ValueError(
                f"Question count alignment failed: expected {expected_count}, got {actual_count}."
            )

    def _check_difficulty_alignment(self, blueprint: ExamBlueprint, questions: list[Question]) -> None:
        """Validate generated difficulty distribution against blueprint.

        Args:
            blueprint: Exam blueprint defining target difficulty distribution.
            questions: Final generated question list.

        Raises:
            ValueError: If difficulty distribution does not match.
        """

        actual_distribution: dict[int, int] = {}
        for question in questions:
            level = int(question.difficulty_level)
            actual_distribution[level] = actual_distribution.get(level, 0) + 1

        expected_distribution = blueprint.difficulty_distribution
        if actual_distribution != expected_distribution:
            LOGGER.error(
                "Difficulty alignment failed. expected=%s actual=%s",
                expected_distribution,
                actual_distribution,
            )
            raise ValueError(
                "Difficulty distribution alignment failed: generated distribution does not match blueprint."
            )

    def _check_topic_alignment(self, blueprint: ExamBlueprint, questions: list[Question]) -> None:
        """Validate `must_include_topics` coverage in generated questions.

        Args:
            blueprint: Exam blueprint with mandatory topic requirements.
            questions: Final generated question list.

        Raises:
            ValueError: If mandatory topics are missing in generated questions.
        """

        if not blueprint.must_include_topics:
            return

        topic_display_names = self._build_topic_display_name_map(blueprint=blueprint)
        actual_topics_normalized: set[str] = set()
        for question in questions:
            normalized_topic = self._normalize_topic_key(question.topic)
            if normalized_topic:
                actual_topics_normalized.add(normalized_topic)
        expected_topics_normalized: set[str] = set()
        for topic in blueprint.must_include_topics:
            normalized_topic = self._normalize_topic_key(topic)
            if normalized_topic:
                expected_topics_normalized.add(normalized_topic)
        missing_topics = sorted(expected_topics_normalized - actual_topics_normalized)

        if missing_topics:
            expected_topics_display = sorted(
                {
                    topic_display_names.get(topic, self._humanize_topic_label(topic))
                    for topic in expected_topics_normalized
                }
            )
            actual_topics_display = sorted(
                {
                    topic_display_names.get(topic, self._humanize_topic_label(topic))
                    for topic in actual_topics_normalized
                }
            )
            missing_topics_display = sorted(
                topic_display_names.get(topic, self._humanize_topic_label(topic))
                for topic in missing_topics
            )
            LOGGER.error(
                "Topic alignment failed. expected_must_include=%s actual_topics=%s missing=%s",
                expected_topics_display,
                actual_topics_display,
                missing_topics_display,
            )
            raise ValueError(
                "Topic alignment failed: some must_include_topics are missing from generated questions."
            )

    @staticmethod
    def _split_by_quality(
        questions: list[Question],
        validations: list[ValidationResult],
    ) -> tuple[
        list[Question],
        list[tuple[Question, ValidationResult]],
        list[tuple[Question, ValidationResult]],
    ]:
        """Split questions by validity and confidence threshold.

        Args:
            questions: Questions aligned with validator outputs.
            validations: Validation results aligned with questions.

        Returns:
            Tuple containing:
            - confident valid questions
            - low-confidence `(question, validation)` pairs
            - invalid `(question, validation)` pairs

        Raises:
            ValueError: If input list lengths do not match.
        """

        if len(questions) != len(validations):
            raise ValueError("questions and validations must have the same length.")

        confident_valid_questions: list[Question] = []
        low_confidence_pairs: list[tuple[Question, ValidationResult]] = []
        invalid_pairs: list[tuple[Question, ValidationResult]] = []
        for question, validation in zip(questions, validations):
            if not validation.is_valid:
                invalid_pairs.append((question, validation))
            elif validation.confidence_score < _CONFIDENCE_THRESHOLD:
                low_confidence_pairs.append((question, validation))
            else:
                confident_valid_questions.append(question)
        return confident_valid_questions, low_confidence_pairs, invalid_pairs

    @staticmethod
    def _build_validation_outcomes(
        questions: list[Question],
        validations: list[ValidationResult],
        was_fixed: bool,
        origin: str,
    ) -> list[QuestionValidationOutcome]:
        """Build per-question validation outcomes from aligned inputs."""

        if len(questions) != len(validations):
            raise ValueError("questions and validations must have the same length.")

        outcomes: list[QuestionValidationOutcome] = []
        for question, validation in zip(questions, validations):
            passed_quality_gate = bool(
                validation.is_valid and validation.confidence_score >= _CONFIDENCE_THRESHOLD
            )
            outcomes.append(
                QuestionValidationOutcome(
                    question=question,
                    validation_result=validation,
                    was_fixed=was_fixed,
                    origin=origin,
                    passed_quality_gate=passed_quality_gate,
                )
            )
        return outcomes

    @staticmethod
    def _question_identity(question: Question) -> str:
        """Return normalized identity key for one question instance."""

        return question.question_text.strip().lower()
