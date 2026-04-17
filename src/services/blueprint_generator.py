"""Exam blueprint generation service built on top of the LLM provider interface."""

from __future__ import annotations

import json
import logging
import os
import re

from src.dto import BlueprintDTO
from src.core.llm_interface import BaseLLMProvider
from src.mappers import map_blueprint
from src.models.domain import ExamBlueprint, ExamFormat, SubjectType
from src.orchestration import LLMOrchestrator
from src.prompts.blueprint_prompt import build_blueprint_prompt

LOGGER = logging.getLogger(__name__)
_MAX_BLUEPRINT_REPAIR_ATTEMPTS = 3
_DEFAULT_QUESTION_COUNT = 10
_DEFAULT_BLUEPRINT_ORCHESTRATOR_RETRIES = 2
_TARGET_COUNT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:hedef soru say[ıi]s[ıi]|target question count)\s*[:=]\s*([1-9][0-9]*)", re.IGNORECASE),
    re.compile(r"(?:question count|soru say[ıi]s[ıi])\s*[:=]\s*([1-9][0-9]*)", re.IGNORECASE),
)
_TOPIC_SANITIZE_PATTERN = re.compile(r"[^\wçğıöşüÇĞİÖŞÜ]+", re.UNICODE)
_DEFAULT_SUBJECT_TOPICS: dict[SubjectType, list[str]] = {
    SubjectType.SOFTWARE: [
        "software_engineering_fundamentals",
        "requirements_analysis",
        "uml",
        "software_design_principles",
        "testing",
    ],
    SubjectType.MATHEMATICS: [
        "temel_kavramlar",
        "cebir",
        "analiz",
        "problem_cozme",
    ],
    SubjectType.TURKISH: [
        "dil_bilgisi",
        "anlam_bilgisi",
        "paragraf",
    ],
    SubjectType.SCIENCE: [
        "temel_bilim_kavramlari",
        "fen_okuryazarligi",
        "deney_ve_yorumlama",
    ],
    SubjectType.HISTORY: [
        "kronoloji",
        "neden_sonuc_iliskisi",
        "yorumlama",
    ],
    SubjectType.GENERAL: [
        "genel_kapsam",
        "kavramsal_bilgi",
        "uygulama",
    ],
}


class BlueprintGenerationError(Exception):
    """Raised when exam blueprint generation fails."""


class BlueprintGenerator:
    """Service responsible for generating `ExamBlueprint` objects from syllabus text."""

    def __init__(self, llm_provider: BaseLLMProvider) -> None:
        """Initialize service dependencies.

        Args:
            llm_provider: Provider implementing structured output generation.
        """

        self._orchestrator = LLMOrchestrator(
            llm_provider=llm_provider,
            max_retries=self._resolve_orchestrator_max_retries(),
        )

    async def generate(
        self,
        syllabus_text: str,
        requested_format: ExamFormat,
        requested_subject: SubjectType,
    ) -> ExamBlueprint:
        """Generate an exam blueprint from syllabus content.

        Args:
            syllabus_text: Raw syllabus, course notes, or curriculum content.
            requested_format: Requested exam format.
            requested_subject: Requested exam subject domain.

        Returns:
            A validated `ExamBlueprint` instance.

        Raises:
            BlueprintGenerationError: If underlying LLM generation fails.
        """

        prompt_payload = build_blueprint_prompt(
            syllabus_text=syllabus_text,
            requested_format=requested_format,
            requested_subject=requested_subject,
        )

        current_prompt = prompt_payload.prompt
        last_error: ValueError | RuntimeError | None = None
        last_blueprint_candidate: BlueprintDTO | None = None

        for attempt in range(1, _MAX_BLUEPRINT_REPAIR_ATTEMPTS + 1):
            try:
                blueprint_dto = await self._orchestrator.call(
                    prompt=current_prompt,
                    system_instruction=prompt_payload.system_instruction,
                    response_model=BlueprintDTO,
                    fallback_model=None,
                    call_purpose=f"blueprint_generation_attempt_{attempt}",
                )
                last_blueprint_candidate = blueprint_dto
                mapped_blueprint = map_blueprint(dto=blueprint_dto)
                self._validate_requested_axes(
                    blueprint=mapped_blueprint,
                    requested_format=requested_format,
                    requested_subject=requested_subject,
                )
                return mapped_blueprint
            except (ValueError, RuntimeError) as exc:
                last_error = exc
                LOGGER.warning(
                    (
                        "Blueprint validation/normalization failed on attempt %s/%s. "
                        "format='%s' subject='%s' error='%s'"
                    ),
                    attempt,
                    _MAX_BLUEPRINT_REPAIR_ATTEMPTS,
                    requested_format.value,
                    requested_subject.value,
                    str(exc),
                )
                if attempt >= _MAX_BLUEPRINT_REPAIR_ATTEMPTS:
                    break
                current_prompt = self._build_repair_prompt(
                    base_prompt=prompt_payload.prompt,
                    validation_error=str(exc),
                    last_candidate=last_blueprint_candidate,
                )

        LOGGER.error(
            "Blueprint generation root error detail: %s",
            str(last_error),
        )
        fallback_candidate = self._build_deterministic_fallback_candidate(
            syllabus_text=syllabus_text,
            requested_format=requested_format,
            requested_subject=requested_subject,
            last_candidate=last_blueprint_candidate,
        )
        try:
            fallback_blueprint = map_blueprint(dto=fallback_candidate)
            self._validate_requested_axes(
                blueprint=fallback_blueprint,
                requested_format=requested_format,
                requested_subject=requested_subject,
            )
            LOGGER.warning(
                (
                    "Deterministik blueprint fallback uygulandı. "
                    "format='%s' subject='%s' total_question_count=%s"
                ),
                requested_format.value,
                requested_subject.value,
                fallback_blueprint.total_question_count,
            )
            return fallback_blueprint
        except (ValueError, RuntimeError) as fallback_error:
            LOGGER.error(
                "Blueprint generation failed for format '%s' and subject '%s'.",
                requested_format.value,
                requested_subject.value,
            )
            raise BlueprintGenerationError(
                "İstenen format/alan için geçerli sınav planı üretilemedi. "
                f"format='{requested_format.value}', subject='{requested_subject.value}'."
            ) from fallback_error

    @staticmethod
    def _validate_requested_axes(
        blueprint: ExamBlueprint,
        requested_format: ExamFormat,
        requested_subject: SubjectType,
    ) -> None:
        """Ensure blueprint respects requested format/subject exactly."""

        if blueprint.format != requested_format:
            raise ValueError(
                "Generated format does not match requested_format. "
                f"generated={blueprint.format.value} requested={requested_format.value}"
            )
        if blueprint.subject != requested_subject:
            raise ValueError(
                "Generated subject does not match requested_subject. "
                f"generated={blueprint.subject.value} requested={requested_subject.value}"
            )

    @staticmethod
    def _build_repair_prompt(
        base_prompt: str,
        validation_error: str,
        last_candidate: BlueprintDTO | None,
    ) -> str:
        """Build a correction prompt for invalid blueprint candidates."""

        candidate_json = "{}"
        if last_candidate is not None:
            candidate_json = json.dumps(
                last_candidate.model_dump(mode="json"),
                ensure_ascii=False,
                indent=2,
            )
        return (
            f"{base_prompt}\n\n"
            "ÖNCEKİ ÇIKTI GEÇERSİZDİ. Aşağıdaki hatayı düzeltip şemaya birebir uyan "
            "TEK BİR JSON nesnesi üret:\n"
            f"hata: {validation_error}\n\n"
            "Geçersiz aday JSON:\n"
            f"{candidate_json}\n\n"
            "Düzeltme kuralları:\n"
            "- difficulty_distribution içindeki tüm değerler 1 veya daha büyük olmalı.\n"
            "- difficulty_distribution değer toplamı total_question_count ile aynı olmalı.\n"
            "- format ve subject istenen değerlerle birebir aynı olmalı.\n"
            "- Sadece JSON döndür; açıklama yazma."
        )

    def _build_deterministic_fallback_candidate(
        self,
        syllabus_text: str,
        requested_format: ExamFormat,
        requested_subject: SubjectType,
        last_candidate: BlueprintDTO | None,
    ) -> BlueprintDTO:
        """Build deterministic fallback candidate when LLM output stays invalid."""

        total_question_count = self._resolve_total_question_count(
            syllabus_text=syllabus_text,
            last_candidate=last_candidate,
        )
        topics = self._resolve_topic_candidates(
            syllabus_text=syllabus_text,
            requested_subject=requested_subject,
            last_candidate=last_candidate,
        )
        topic_weights = self._build_topic_weight_payload(topics=topics)
        must_include_topics = topics[: min(3, len(topics))]

        return BlueprintDTO(
            format=requested_format.value,
            subject=requested_subject.value,
            difficulty_distribution=self._build_default_difficulty_distribution(
                total_question_count=total_question_count
            ),
            topic_weights=topic_weights,
            total_question_count=total_question_count,
            must_include_topics=must_include_topics,
        )

    @staticmethod
    def _resolve_total_question_count(
        syllabus_text: str,
        last_candidate: BlueprintDTO | None,
    ) -> int:
        """Resolve question count from syllabus hints and previous candidate."""

        for pattern in _TARGET_COUNT_PATTERNS:
            match = pattern.search(syllabus_text)
            if match is None:
                continue
            try:
                parsed_value = int(match.group(1))
            except ValueError:
                continue
            if parsed_value > 0:
                return parsed_value

        if last_candidate is not None and last_candidate.total_question_count is not None:
            try:
                parsed_last_total = int(last_candidate.total_question_count)
            except (TypeError, ValueError):
                parsed_last_total = 0
            if parsed_last_total > 0:
                return parsed_last_total

        return _DEFAULT_QUESTION_COUNT

    @staticmethod
    def _normalize_topic_label(raw_text: str) -> str:
        """Normalize raw topic text into canonical snake-case label."""

        cleaned = raw_text.strip().lower()
        if not cleaned:
            return ""
        if cleaned.startswith("hedef soru say") or cleaned.startswith("target question count"):
            return ""
        normalized = _TOPIC_SANITIZE_PATTERN.sub("_", cleaned).strip("_")
        if len(normalized) < 3:
            return ""
        return normalized[:80]

    def _resolve_topic_candidates(
        self,
        syllabus_text: str,
        requested_subject: SubjectType,
        last_candidate: BlueprintDTO | None,
    ) -> list[str]:
        """Build robust topic list from previous candidate and syllabus text."""

        topic_candidates: list[str] = []
        seen: set[str] = set()
        default_subject_topics = list(
            _DEFAULT_SUBJECT_TOPICS.get(
                requested_subject,
                _DEFAULT_SUBJECT_TOPICS[SubjectType.GENERAL],
            )
        )
        allowed_topic_pool: set[str] = {self._normalize_topic_label(topic) for topic in default_subject_topics}

        def push_topic(raw_topic: str | None) -> None:
            if raw_topic is None:
                return
            normalized = self._normalize_topic_label(raw_topic)
            if not normalized or normalized in seen:
                return
            seen.add(normalized)
            topic_candidates.append(normalized)

        for token in re.split(r"[\n,;|]+", syllabus_text):
            normalized = self._normalize_topic_label(token)
            if not normalized:
                continue
            allowed_topic_pool.add(normalized)
            push_topic(normalized)

        if last_candidate is not None:
            for item in last_candidate.must_include_topics or []:
                normalized = self._normalize_topic_label(item)
                if normalized and normalized in allowed_topic_pool:
                    push_topic(normalized)
            if isinstance(last_candidate.topic_weights, list):
                for item in last_candidate.topic_weights:
                    normalized = self._normalize_topic_label(item.topic_name)
                    if normalized and normalized in allowed_topic_pool:
                        push_topic(normalized)

        if not topic_candidates:
            for topic in default_subject_topics:
                push_topic(topic)
        elif len(topic_candidates) < min(5, len(default_subject_topics)):
            for topic in default_subject_topics:
                push_topic(topic)
                if len(topic_candidates) >= min(5, len(default_subject_topics)):
                    break

        return topic_candidates[:8]

    @staticmethod
    def _build_topic_weight_payload(topics: list[str]) -> list[dict[str, str | float | None]]:
        """Create topic weight payload summing to 100.0 exactly."""

        if not topics:
            topics = ["genel_kapsam"]

        base_value = round(100.0 / len(topics), 6)
        weights = [base_value for _ in topics]
        correction = 100.0 - sum(weights)
        weights[-1] = round(weights[-1] + correction, 6)

        return [
            {
                "topic_name": topic,
                "weight_percentage": weights[index],
                "last_asked_year": None,
            }
            for index, topic in enumerate(topics)
        ]

    @staticmethod
    def _build_default_difficulty_distribution(total_question_count: int) -> dict[str, int]:
        """Build deterministic positive distribution whose sum equals total count."""

        total = max(int(total_question_count), 1)
        if total == 1:
            return {"5": 1}

        seed_levels = [3, 6, 8]
        active_levels = seed_levels[: min(total, len(seed_levels))]
        distribution: dict[str, int] = {str(level): 1 for level in active_levels}
        remaining = total - len(active_levels)

        cycle_order = [6, 3, 8]
        cycle_index = 0
        while remaining > 0:
            level = cycle_order[cycle_index % len(cycle_order)]
            key = str(level)
            if key in distribution:
                distribution[key] += 1
                remaining -= 1
            cycle_index += 1

        return distribution

    @staticmethod
    def _resolve_orchestrator_max_retries() -> int:
        """Resolve orchestrator retry count from environment."""

        raw_value = os.getenv(
            "BLUEPRINT_LLM_MAX_RETRIES",
            str(_DEFAULT_BLUEPRINT_ORCHESTRATOR_RETRIES),
        ).strip()
        try:
            parsed = int(raw_value)
        except ValueError:
            LOGGER.warning(
                "Invalid BLUEPRINT_LLM_MAX_RETRIES='%s'. Falling back to %s.",
                raw_value,
                _DEFAULT_BLUEPRINT_ORCHESTRATOR_RETRIES,
            )
            return _DEFAULT_BLUEPRINT_ORCHESTRATOR_RETRIES
        if parsed < 0:
            LOGGER.warning(
                "Negative BLUEPRINT_LLM_MAX_RETRIES='%s'. Falling back to %s.",
                raw_value,
                _DEFAULT_BLUEPRINT_ORCHESTRATOR_RETRIES,
            )
            return _DEFAULT_BLUEPRINT_ORCHESTRATOR_RETRIES
        return parsed
