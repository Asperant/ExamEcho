"""Exam-generation orchestration service for API-facing workflows."""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass

from src.memory import GenerationFeedback
from src.models.domain import ExamBlueprint, ExamFormat, Question, SubjectType
from src.observability import ObservabilityMetrics
from src.services.adaptive_engine import AdaptiveEngine
from src.services.blueprint_generator import BlueprintGenerator
from src.services.feedback_service import FeedbackService
from src.services.question_generator import (
    QuestionGenerationResult,
    QuestionGenerator,
    QuestionValidationOutcome,
)
from src.services.question_validator import ValidationResult
from src.services.reward_service import RewardService

LOGGER = logging.getLogger(__name__)


class ExamOrchestrationPartialOutputError(ValueError):
    """Raised when partial output is disallowed but generation remains incomplete."""


class ExamOrchestrationNoValidQuestionsError(ValueError):
    """Raised when generation returns no valid questions."""


@dataclass(slots=True)
class ExamOrchestrationResult:
    """Structured orchestration output for API response construction."""

    blueprint: ExamBlueprint
    questions: list[Question]
    generation_metadata_payload: dict[str, object]


class ExamOrchestrationService:
    """Application-service layer for end-to-end exam generation orchestration."""

    def __init__(
        self,
        blueprint_generator: BlueprintGenerator,
        question_generator: QuestionGenerator,
        feedback_service: FeedbackService,
        adaptive_engine: AdaptiveEngine,
        metrics_service: ObservabilityMetrics,
    ) -> None:
        self._blueprint_generator = blueprint_generator
        self._question_generator = question_generator
        self._feedback_service = feedback_service
        self._adaptive_engine = adaptive_engine
        self._metrics_service = metrics_service

    async def generate_exam(
        self,
        user_id: str,
        syllabus_text: str,
        requested_format: ExamFormat,
        subject: SubjectType,
    ) -> ExamOrchestrationResult:
        """Generate exam artifacts and enforce output-policy behavior."""

        generation_timeout_seconds = self._resolve_exam_generation_timeout_seconds()
        blueprint = await self._blueprint_generator.generate(
            syllabus_text=syllabus_text,
            requested_format=requested_format,
            requested_subject=subject,
        )
        generation_result: QuestionGenerationResult = await asyncio.wait_for(
            self._question_generator.generate_questions_with_result(
                blueprint=blueprint,
                user_id=user_id,
                source_context_text=syllabus_text,
                record_feedback=False,
                skip_validation=False,
            ),
            timeout=generation_timeout_seconds,
        )
        valid_questions: list[Question] = list(generation_result.questions)
        validation_outcomes: list[QuestionValidationOutcome] = list(generation_result.validation_outcomes)
        accepted_outcomes = [item for item in validation_outcomes if item.passed_quality_gate]
        rejected_outcomes = [item for item in validation_outcomes if not item.passed_quality_gate]
        LOGGER.info(
            (
                "Generation validation summary: returned_questions=%s validated_outcomes=%s "
                "accepted_outcomes=%s rejected_outcomes=%s fix_loop_attempted=%s "
                "regeneration_used=%s partial_output=%s"
            ),
            len(valid_questions),
            len(validation_outcomes),
            len(accepted_outcomes),
            len(rejected_outcomes),
            generation_result.fix_loop_attempted,
            generation_result.regeneration_used,
            generation_result.partial_output,
        )

        generation_metadata_payload = self._build_generation_metadata_payload(
            blueprint=blueprint,
            questions=valid_questions,
            partial_output_signal=generation_result.partial_output,
        )
        partial_output_mode_enabled = self._is_partial_output_mode_enabled()
        is_partial_output = bool(generation_metadata_payload["is_partial_output"])
        difficulty_distribution_aligned = bool(generation_metadata_payload["difficulty_distribution_aligned"])
        if is_partial_output or not difficulty_distribution_aligned:
            if not partial_output_mode_enabled:
                self._metrics_service.record_request(success=False)
                LOGGER.warning(
                    (
                        "Incomplete generation remained after internal recovery attempts. "
                        "recovery_attempted=%s fix_loop_attempted=%s generated=%s expected=%s"
                    ),
                    generation_result.regeneration_used,
                    generation_result.fix_loop_attempted,
                    generation_metadata_payload["generated_question_count"],
                    generation_metadata_payload["expected_question_count"],
                )
                raise ExamOrchestrationPartialOutputError(
                    (
                        "Incomplete exam generation output rejected because "
                        "EXAM_ALLOW_PARTIAL_OUTPUT is disabled. "
                        f"expected_question_count={generation_metadata_payload['expected_question_count']} "
                        f"generated_question_count={generation_metadata_payload['generated_question_count']} "
                        "difficulty_distribution_aligned="
                        f"{generation_metadata_payload['difficulty_distribution_aligned']} "
                        "missing_topic_counts="
                        f"{generation_metadata_payload['coverage_gap_summary']['missing_topic_counts']} "
                        "missing_difficulty_counts="
                        f"{generation_metadata_payload['coverage_gap_summary']['missing_difficulty_counts']} "
                        f"recovery_attempted={generation_result.regeneration_used}"
                    )
                )
            LOGGER.warning(
                (
                    "Returning explicit partial/incomplete output because "
                    "EXAM_ALLOW_PARTIAL_OUTPUT is enabled. "
                    "is_partial_output=%s expected_question_count=%s generated_question_count=%s "
                    "difficulty_distribution_aligned=%s missing_topic_counts=%s "
                    "missing_difficulty_counts=%s recovery_attempted=%s"
                ),
                generation_metadata_payload["is_partial_output"],
                generation_metadata_payload["expected_question_count"],
                generation_metadata_payload["generated_question_count"],
                generation_metadata_payload["difficulty_distribution_aligned"],
                generation_metadata_payload["coverage_gap_summary"]["missing_topic_counts"],
                generation_metadata_payload["coverage_gap_summary"]["missing_difficulty_counts"],
                generation_result.regeneration_used,
            )

        if validation_outcomes:
            self._process_validation_outcomes(
                user_id=user_id,
                subject=blueprint.subject,
                validation_outcomes=validation_outcomes,
            )
        else:
            LOGGER.warning(
                (
                    "No validation outcomes were returned by generation flow. "
                    "Skipping feedback persistence and policy updates."
                )
            )

        if not valid_questions:
            self._metrics_service.record_request(success=False)
            raise ExamOrchestrationNoValidQuestionsError(
                "Üretilen hiçbir soru kalite kontrol testini geçemedi"
            )

        self._metrics_service.record_request(
            success=(
                not is_partial_output
                and difficulty_distribution_aligned
            )
        )
        return ExamOrchestrationResult(
            blueprint=blueprint,
            questions=valid_questions,
            generation_metadata_payload=generation_metadata_payload,
        )

    def record_failed_request(self) -> None:
        """Record failed request metric for API-exception paths."""

        self._metrics_service.record_request(success=False)

    def _process_validation_outcomes(
        self,
        user_id: str,
        subject: SubjectType,
        validation_outcomes: list[QuestionValidationOutcome],
    ) -> None:
        """Persist feedback and propagate reward loop from validation outcomes."""

        reward_service = RewardService()
        for outcome in validation_outcomes:
            question = outcome.question
            validation_result = outcome.validation_result
            api_reward, validation_score, confidence_score = self._compute_reward_from_validation(
                reward_service=reward_service,
                validation_result=validation_result,
                was_fixed=outcome.was_fixed,
            )
            feedback_entry = GenerationFeedback(
                user_id=user_id,
                subject=subject,
                topic=question.topic,
                difficulty_level=int(question.difficulty_level),
                is_valid=validation_result.is_valid,
                was_fixed=outcome.was_fixed,
                validation_score=validation_score,
                confidence_score=confidence_score,
                reward=api_reward,
            )
            generation_feedback: GenerationFeedback = self._feedback_service.record_feedback(
                feedback=feedback_entry,
            )
            final_reward = generation_feedback.reward if generation_feedback.reward is not None else api_reward
            self._adaptive_engine.apply_reward_feedback(
                user_id=user_id,
                reward=final_reward,
            )
            self._metrics_service.record_reward(final_reward)
            LOGGER.info(
                (
                    "Reward loop processed from real validation: user_id='%s' topic='%s' "
                    "difficulty=%s is_valid=%s was_fixed=%s origin='%s' "
                    "validation_score=%.4f confidence_score=%.4f reward=%.4f"
                ),
                user_id,
                question.topic,
                int(question.difficulty_level),
                validation_result.is_valid,
                outcome.was_fixed,
                outcome.origin,
                validation_score,
                confidence_score,
                final_reward,
            )

    @staticmethod
    def _derive_validation_score(validation_result: ValidationResult, was_fixed: bool) -> float:
        """Derive normalized validation score from real validation output."""

        if not validation_result.is_valid:
            return 0.10
        if was_fixed:
            return 0.60
        return 0.90

    @staticmethod
    def _derive_confidence_score(validation_result: ValidationResult, validation_score: float) -> float:
        """Blend validator confidence with derived validation score."""

        blended = (validation_score + validation_result.confidence_score) / 2.0
        return min(max(blended, 0.0), 1.0)

    def _compute_reward_from_validation(
        self,
        reward_service: RewardService,
        validation_result: ValidationResult,
        was_fixed: bool,
    ) -> tuple[float, float, float]:
        """Compute reward from real validation signals."""

        validation_score = self._derive_validation_score(
            validation_result=validation_result,
            was_fixed=was_fixed,
        )
        confidence_score = self._derive_confidence_score(
            validation_result=validation_result,
            validation_score=validation_score,
        )
        reward = reward_service.compute_reward(
            validation_score=validation_score,
            confidence_score=confidence_score,
            mastery_delta=0.0,
        )
        if not validation_result.is_valid:
            reward = min(reward, 0.19)
        return reward, validation_score, confidence_score

    @staticmethod
    def _resolve_exam_generation_timeout_seconds() -> float:
        """Resolve API-level wall-clock timeout for one exam-generation request."""

        raw_value = os.getenv("EXAM_GENERATION_TIMEOUT_SECONDS", "900").strip()
        try:
            parsed = float(raw_value)
        except ValueError:
            LOGGER.warning(
                "Invalid EXAM_GENERATION_TIMEOUT_SECONDS='%s'. Falling back to 900.0s.",
                raw_value,
            )
            return 900.0
        if parsed <= 0:
            LOGGER.warning(
                "EXAM_GENERATION_TIMEOUT_SECONDS must be > 0. Falling back to 900.0s."
            )
            return 900.0
        return parsed

    @staticmethod
    def _is_partial_output_mode_enabled() -> bool:
        """Return whether partial-output response mode is explicitly enabled."""

        raw_value = os.getenv("EXAM_ALLOW_PARTIAL_OUTPUT", "false").strip().lower()
        return raw_value in {"1", "true", "yes", "on"}

    @staticmethod
    def _normalize_topic_key(topic_name: str) -> str:
        """Return deterministic normalized topic key."""

        return " ".join(topic_name.strip().lower().split())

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

    def _build_generation_metadata_payload(
        self,
        blueprint: ExamBlueprint,
        questions: list[Question],
        partial_output_signal: bool,
    ) -> dict[str, object]:
        """Build truthful generation metadata payload from blueprint and output questions."""

        expected_question_count = blueprint.total_question_count
        generated_question_count = len(questions)
        is_partial_output = partial_output_signal or generated_question_count < expected_question_count

        expected_difficulty_counts = {
            int(level): int(count) for level, count in blueprint.difficulty_distribution.items()
        }
        actual_difficulty_counts: dict[int, int] = {}
        for question in questions:
            level = int(question.difficulty_level)
            actual_difficulty_counts[level] = actual_difficulty_counts.get(level, 0) + 1
        difficulty_distribution_aligned = actual_difficulty_counts == expected_difficulty_counts

        expected_topic_counts = self._expected_topic_counts_from_weights(blueprint=blueprint)
        actual_topic_counts: dict[str, int] = {}
        for question in questions:
            normalized_topic = self._normalize_topic_key(question.topic)
            if not normalized_topic:
                continue
            actual_topic_counts[normalized_topic] = actual_topic_counts.get(normalized_topic, 0) + 1

        missing_topic_counts: dict[str, int] = {}
        for topic_name, expected_count in expected_topic_counts.items():
            actual_count = actual_topic_counts.get(topic_name, 0)
            if actual_count < expected_count:
                missing_topic_counts[topic_name] = expected_count - actual_count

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
        for level, expected_count in expected_difficulty_counts.items():
            actual_count = actual_difficulty_counts.get(level, 0)
            if actual_count < expected_count:
                missing_difficulty_counts[level] = expected_count - actual_count

        coverage_gap_summary: dict[str, object] = {
            "missing_total_count": max(expected_question_count - generated_question_count, 0),
            "expected_topic_counts": expected_topic_counts,
            "actual_topic_counts": actual_topic_counts,
            "missing_topic_counts": missing_topic_counts,
            "expected_difficulty_counts": expected_difficulty_counts,
            "actual_difficulty_counts": actual_difficulty_counts,
            "missing_difficulty_counts": missing_difficulty_counts,
        }
        return {
            "is_partial_output": is_partial_output,
            "expected_question_count": expected_question_count,
            "generated_question_count": generated_question_count,
            "difficulty_distribution_aligned": difficulty_distribution_aligned,
            "coverage_gap_summary": coverage_gap_summary,
        }
