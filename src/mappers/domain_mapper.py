"""Mapper functions that convert loose DTO payloads into strict domain models."""

from __future__ import annotations

import json
import logging
import re
from math import isclose
from typing import Any, Mapping

from src.core.exceptions import SemanticValidationError
from src.dto.models import BlueprintDTO, QuestionDTO, QuestionSkeletonDTO, TopicWeightDTO
from src.models.domain import (
    BloomTaxonomyLevel,
    ExamBlueprint,
    ExamFormat,
    Question,
    QuestionSkeleton,
    QuestionType,
    SubjectType,
    TopicWeight,
)

LOGGER = logging.getLogger(__name__)
_DIFFICULTY_LABEL_MAP: dict[str, int] = {
    "easy": 3,
    "medium": 6,
    "hard": 9,
}
_PLACEHOLDER_TOKENS: set[str] = {"...", "…", "n/a", "na", "tbd", "placeholder"}
_SURROUNDING_QUOTE_CHARS: str = "\"'`“”‘’«»‹›"
_MINOR_TRAILING_PUNCTUATION_RE = re.compile(r"[.,;:!?]+$")
_CHOICE_LABEL_ANSWER_RE = re.compile(
    r"^(?:option|choice|şık|secenek)?\s*([a-z])[\).:\-]?$",
    re.IGNORECASE,
)
_CHOICE_NUMERIC_ANSWER_RE = re.compile(r"^([1-9][0-9]*)[\).:\-]?$")


def map_blueprint(dto: BlueprintDTO) -> ExamBlueprint:
    """Map `BlueprintDTO` into validated `ExamBlueprint`.

    Args:
        dto: Loose blueprint DTO parsed from LLM output.

    Returns:
        Strictly validated domain blueprint.

    Raises:
        ValueError: If required DTO fields are missing or malformed.
    """

    format_value = _require_non_empty_str(dto.format, field_name="format")
    subject_value = _require_non_empty_str(dto.subject, field_name="subject")
    difficulty_distribution_value = dto.difficulty_distribution
    topic_weights_value = dto.topic_weights
    total_question_count_value = dto.total_question_count

    if difficulty_distribution_value is None:
        raise ValueError("difficulty_distribution is required.")
    if topic_weights_value is None:
        raise ValueError("topic_weights is required.")
    if total_question_count_value is None:
        raise ValueError("total_question_count is required.")

    difficulty_distribution, difficulty_labels_normalized = _normalize_difficulty_distribution(
        distribution=difficulty_distribution_value
    )
    topic_weights, topic_weights_dict_normalized = _normalize_topic_weights(
        topic_weights_value=topic_weights_value
    )
    topic_weights, topic_weights_reconciled, old_topic_weight_total, new_topic_weight_total = (
        _reconcile_topic_weights(topic_weights=topic_weights)
    )
    if topic_weights_dict_normalized or difficulty_labels_normalized:
        LOGGER.info(
            (
                "Blueprint normalization applied. "
                "topic_weights_dict_normalized=%s difficulty_labels_normalized=%s"
            ),
            topic_weights_dict_normalized,
            difficulty_labels_normalized,
        )
    else:
        LOGGER.debug(
            (
                "Blueprint normalization not required. "
                "topic_weights_dict_normalized=%s difficulty_labels_normalized=%s"
            ),
            topic_weights_dict_normalized,
            difficulty_labels_normalized,
        )

    LOGGER.info(
        (
            "Topic weight reconciliation status: topic_weights_reconciled=%s "
            "old_topic_weight_total=%.6f new_topic_weight_total=%.6f item_count=%s"
        ),
        topic_weights_reconciled,
        old_topic_weight_total,
        new_topic_weight_total,
        len(topic_weights),
    )

    parsed_total_question_count = _to_int(
        total_question_count_value,
        field_name="total_question_count",
    )
    distribution_total = sum(difficulty_distribution.values())
    if distribution_total != parsed_total_question_count:
        raise ValueError(
            "difficulty_distribution total must equal total_question_count. "
            f"distribution_total={distribution_total} total_question_count={parsed_total_question_count}"
        )

    must_include_topics = _normalize_str_list(dto.must_include_topics, default_empty=True)

    return ExamBlueprint(
        format=_to_exam_format(format_value),
        subject=_to_subject_type(subject_value),
        difficulty_distribution=difficulty_distribution,
        topic_weights=topic_weights,
        total_question_count=parsed_total_question_count,
        must_include_topics=must_include_topics,
    )


def _reconcile_topic_weights(
    topic_weights: list[TopicWeight],
) -> tuple[list[TopicWeight], bool, float, float]:
    """Reconcile topic weight totals to exactly 100 using proportional scaling.

    Rules:
    - Keep item count and topic names unchanged.
    - Scale all `weight_percentage` values proportionally.
    - Apply rounding residual to last item so total becomes exactly 100.

    Args:
        topic_weights: Pre-normalized topic weights.

    Returns:
        Tuple of:
        - reconciled topic weight list
        - reconciliation-applied flag
        - old total
        - new total

    Raises:
        ValueError: If reconciliation cannot be applied safely.
    """

    if not topic_weights:
        raise ValueError("topic_weights must not be empty.")

    old_total = float(sum(item.weight_percentage for item in topic_weights))
    if isclose(old_total, 100.0, rel_tol=0.0, abs_tol=1e-9):
        return topic_weights, False, old_total, old_total

    if old_total <= 0.0:
        raise ValueError("topic_weights total must be greater than 0 for reconciliation.")

    scaled_values: list[float] = []
    item_count = len(topic_weights)
    for index, item in enumerate(topic_weights):
        raw_scaled = (float(item.weight_percentage) / old_total) * 100.0
        if index < item_count - 1:
            scaled_values.append(round(raw_scaled, 6))
            continue

        residual = 100.0 - sum(scaled_values)
        residual_rounded = round(residual, 6)
        if residual_rounded < 0.0 and abs(residual_rounded) <= 1e-6:
            residual_rounded = 0.0
        if residual_rounded < 0.0:
            raise ValueError("topic_weights reconciliation produced a negative residual weight.")
        scaled_values.append(residual_rounded)

    correction = 100.0 - sum(scaled_values)
    scaled_values[-1] = round(scaled_values[-1] + correction, 6)
    if scaled_values[-1] < 0.0 and abs(scaled_values[-1]) <= 1e-6:
        scaled_values[-1] = 0.0
    if scaled_values[-1] < 0.0:
        raise ValueError("topic_weights reconciliation produced a negative final weight.")

    reconciled_weights = [
        TopicWeight(
            topic_name=item.topic_name,
            weight_percentage=scaled_values[index],
            last_asked_year=item.last_asked_year,
        )
        for index, item in enumerate(topic_weights)
    ]
    new_total = float(sum(item.weight_percentage for item in reconciled_weights))
    return reconciled_weights, True, old_total, new_total


def _normalize_topic_weights(
    topic_weights_value: list[TopicWeightDTO] | dict[str, float | int | str],
) -> tuple[list[TopicWeight], bool]:
    """Normalize topic weight payloads into `TopicWeight` list format.

    Args:
        topic_weights_value: Raw topic_weights payload from DTO.

    Returns:
        Tuple of mapped topic weight list and dict-normalization flag.

    Raises:
        ValueError: If values are malformed.
    """

    if isinstance(topic_weights_value, list):
        mapped_list = [
            TopicWeight(
                topic_name=_require_non_empty_str(item.topic_name, field_name="topic_weights.topic_name"),
                weight_percentage=_to_float(
                    item.weight_percentage,
                    field_name="topic_weights.weight_percentage",
                ),
                last_asked_year=(
                    _to_int(item.last_asked_year, field_name="topic_weights.last_asked_year")
                    if item.last_asked_year is not None
                    else None
                ),
            )
            for item in topic_weights_value
        ]
        return mapped_list, False

    if not isinstance(topic_weights_value, Mapping):
        raise ValueError("topic_weights must be a list or a dict.")

    mapped_from_dict: list[TopicWeight] = []
    for topic_name, weight_value in topic_weights_value.items():
        normalized_topic_name = _require_non_empty_str(topic_name, field_name="topic_weights.topic_name")
        mapped_from_dict.append(
            TopicWeight(
                topic_name=normalized_topic_name,
                weight_percentage=_to_float(
                    weight_value,
                    field_name=f"topic_weights['{normalized_topic_name}']",
                ),
                last_asked_year=None,
            )
        )
    return mapped_from_dict, True


def _normalize_difficulty_distribution(
    distribution: dict[str | int, int | str],
) -> tuple[dict[int, int], bool]:
    """Normalize difficulty distribution keys with label tolerance.

    Supported label mapping:
    - `easy` -> 3
    - `medium` -> 6
    - `hard` -> 9

    Args:
        distribution: Raw difficulty distribution from DTO.

    Returns:
        Tuple of normalized distribution and label-normalization flag.

    Raises:
        ValueError: If keys are neither integer-like nor supported labels.
    """

    normalized_distribution: dict[int, int] = {}
    difficulty_labels_normalized = False

    for raw_level, raw_count in distribution.items():
        level, was_label = _normalize_difficulty_key(raw_level)
        count = _to_int(raw_count, field_name="difficulty_distribution.value")
        if count <= 0:
            raise ValueError(
                "difficulty_distribution values must be greater than 0. "
                f"level={level} value={count}"
            )
        normalized_distribution[level] = normalized_distribution.get(level, 0) + count
        if was_label:
            difficulty_labels_normalized = True

    return normalized_distribution, difficulty_labels_normalized


def _normalize_difficulty_key(raw_key: str | int) -> tuple[int, bool]:
    """Normalize one difficulty key into integer level.

    Args:
        raw_key: Raw key from `difficulty_distribution`.

    Returns:
        Tuple of normalized integer key and whether label normalization was used.

    Raises:
        ValueError: If key cannot be normalized.
    """

    if isinstance(raw_key, int):
        if raw_key < 1 or raw_key > 10:
            raise ValueError("difficulty_distribution.key must be between 1 and 10.")
        return raw_key, False

    normalized_key = raw_key.strip()
    if not normalized_key:
        raise ValueError("difficulty_distribution.key must not be empty.")

    label_key = normalized_key.lower()
    mapped_level = _DIFFICULTY_LABEL_MAP.get(label_key)
    if mapped_level is not None:
        return mapped_level, True

    try:
        numeric_level = int(normalized_key)
    except ValueError as exc:
        raise ValueError(
            f"difficulty_distribution.key must be integer-like or one of {tuple(_DIFFICULTY_LABEL_MAP.keys())}."
        ) from exc
    if numeric_level < 1 or numeric_level > 10:
        raise ValueError("difficulty_distribution.key must be between 1 and 10.")
    return numeric_level, False


def map_question(
    dto: QuestionDTO,
    fallback_topic: str | None = None,
    fallback_difficulty_level: int | None = None,
    mapped_index: int | None = None,
) -> Question:
    """Map `QuestionDTO` into validated `Question`.

    Args:
        dto: Loose question DTO parsed from LLM output.
        fallback_topic: Optional fallback topic passed from caller context.
        fallback_difficulty_level: Optional fallback difficulty level passed
            from caller context.
        mapped_index: Optional source index for mapping logs.

    Returns:
        Strictly validated domain question.

    Raises:
        ValueError: If required DTO fields are missing or malformed.
    """

    question_text = _require_non_empty_str(dto.question_text, field_name="question_text")
    used_options_alias = False
    used_explanation_as_solution_steps = False
    used_question_type_fallback = False
    used_topic_fallback = False
    used_difficulty_fallback = False

    dto_choices = dto.choices
    if dto_choices is None and dto.options is not None:
        dto_choices = dto.options
        used_options_alias = True

    if dto.question_type is None or not dto.question_type.strip():
        used_question_type_fallback = True
        question_type = QuestionType.TEST if dto_choices is not None else QuestionType.CLASSIC
    else:
        question_type = _to_question_type(_require_non_empty_str(dto.question_type, field_name="question_type"))

    correct_answer = _require_non_empty_str(dto.correct_answer, field_name="correct_answer")
    if dto.topic is not None and dto.topic.strip():
        topic = _require_non_empty_str(dto.topic, field_name="topic")
    else:
        if fallback_topic is None or not fallback_topic.strip():
            raise ValueError("topic is required and fallback_topic is not provided.")
        topic = _require_non_empty_str(fallback_topic, field_name="fallback_topic")
        used_topic_fallback = True

    if dto.difficulty_level is None:
        if fallback_difficulty_level is None:
            raise ValueError("difficulty_level is required and fallback_difficulty_level is not provided.")
        difficulty_level = _to_int(fallback_difficulty_level, field_name="fallback_difficulty_level")
        used_difficulty_fallback = True
    else:
        difficulty_level = _to_int(dto.difficulty_level, field_name="difficulty_level")
    if difficulty_level < 1 or difficulty_level > 10:
        raise SemanticValidationError(
            f"Invalid semantic difficulty_level={difficulty_level}. Expected range is 1..10."
        )

    if dto.bloom_taxonomy_level is None or not dto.bloom_taxonomy_level.strip():
        bloom_taxonomy_level = BloomTaxonomyLevel.UNDERSTAND
    else:
        bloom_taxonomy_level = _to_bloom_taxonomy_level(
            _require_non_empty_str(dto.bloom_taxonomy_level, field_name="bloom_taxonomy_level"),
        )
    has_red_herring = _to_bool(dto.has_red_herring, field_name="has_red_herring") if dto.has_red_herring is not None else False

    solution_steps = _normalize_mixed_str_list(
        dto.solution_steps,
        default_empty=True,
        field_name="solution_steps",
        preferred_keys=("text", "description", "step", "value"),
    )
    if not solution_steps and dto.explanation is not None and dto.explanation.strip():
        solution_steps = [_require_non_empty_str(dto.explanation, field_name="explanation")]
        used_explanation_as_solution_steps = True
    constraints = _normalize_mixed_str_list(
        dto.constraints,
        default_empty=True,
        field_name="constraints",
        preferred_keys=("constraint_name", "text", "description", "value", "name"),
    )
    red_herrings = _normalize_mixed_str_list(
        dto.red_herrings,
        default_empty=True,
        field_name="red_herrings",
        preferred_keys=("text", "description", "value", "name"),
    )
    target_topics = _normalize_mixed_str_list(
        dto.target_topics,
        default_empty=True,
        field_name="target_topics",
        preferred_keys=("topic_name", "text", "description", "value", "name"),
    )

    if has_red_herring and not red_herrings:
        raise ValueError("red_herrings must not be empty when has_red_herring is True.")

    if question_type == QuestionType.TEST:
        if dto_choices is None or len(dto_choices) < 2:
            raise ValueError("TEST questions must provide at least two choices.")
        choices = _normalize_mixed_str_list(
            dto_choices,
            default_empty=False,
            field_name="choices",
            preferred_keys=("text", "label", "description", "value", "name"),
        )
        if len(choices) < 2:
            raise ValueError("TEST questions must provide at least two non-empty choices.")
        if correct_answer not in choices:
            normalized_correct_answer = _normalize_answer_choice_match_key(correct_answer)
            normalized_choice_keys = [
                _normalize_answer_choice_match_key(choice)
                for choice in choices
            ]
            normalized_match_indexes = [
                index
                for index, choice_key in enumerate(normalized_choice_keys)
                if choice_key == normalized_correct_answer
            ]
            if len(normalized_match_indexes) == 1:
                matched_index = normalized_match_indexes[0]
                aligned_answer = choices[matched_index]
                LOGGER.info(
                    (
                        "TEST answer-choice alignment normalized by superficial formatting. "
                        "mapped_question_index=%s original_correct_answer='%s' aligned_correct_answer='%s'"
                    ),
                    mapped_index,
                    correct_answer,
                    aligned_answer,
                )
                correct_answer = aligned_answer
            elif len(normalized_match_indexes) > 1:
                LOGGER.warning(
                    (
                        "TEST answer-choice alignment ambiguous after normalization. "
                        "mapped_question_index=%s correct_answer='%s' choices=%s"
                    ),
                    mapped_index,
                    correct_answer,
                    choices,
                )
                raise SemanticValidationError(
                    "TEST questions have ambiguous normalized choice matches for correct_answer."
                )
            else:
                label_choice_index = _resolve_choice_label_index(
                    answer_text=correct_answer,
                    choice_count=len(choices),
                )
                if label_choice_index is not None:
                    aligned_answer = choices[label_choice_index]
                    LOGGER.info(
                        (
                            "TEST answer-choice alignment normalized by option label index. "
                            "mapped_question_index=%s original_correct_answer='%s' aligned_correct_answer='%s'"
                        ),
                        mapped_index,
                        correct_answer,
                        aligned_answer,
                    )
                    correct_answer = aligned_answer
                else:
                    LOGGER.warning(
                        (
                            "TEST answer-choice alignment failed. mapped_question_index=%s "
                            "correct_answer='%s' normalized_correct_answer='%s' "
                            "choices=%s normalized_choices=%s"
                        ),
                        mapped_index,
                        correct_answer,
                        normalized_correct_answer,
                        choices,
                        normalized_choice_keys,
                    )
                    raise SemanticValidationError(
                        "TEST questions must provide correct_answer that exists in choices "
                        "(exact or safely normalized match)."
                    )
    elif question_type == QuestionType.CODE:
        if dto_choices is not None:
            normalized_code_choices = _normalize_mixed_str_list(
                dto_choices,
                default_empty=True,
                field_name="choices",
                preferred_keys=("text", "label", "description", "value", "name"),
            )
            if normalized_code_choices:
                raise ValueError("CODE questions must not include choices.")
        choices = None
    else:
        choices = (
            _normalize_mixed_str_list(
                dto_choices,
                default_empty=True,
                field_name="choices",
                preferred_keys=("text", "label", "description", "value", "name"),
            )
            if dto_choices is not None
            else None
        )

    question_field_normalization_applied = any(
        [
            used_options_alias,
            used_explanation_as_solution_steps,
            used_question_type_fallback,
            used_topic_fallback,
            used_difficulty_fallback,
        ]
    )
    LOGGER.info(
        (
            "Question field normalization status: question_field_normalization_applied=%s "
            "used_options_alias=%s used_explanation_as_solution_steps=%s "
            "used_question_type_fallback=%s used_topic_fallback=%s "
            "used_difficulty_fallback=%s mapped_question_index=%s"
        ),
        question_field_normalization_applied,
        used_options_alias,
        used_explanation_as_solution_steps,
        used_question_type_fallback,
        used_topic_fallback,
        used_difficulty_fallback,
        mapped_index,
    )

    return Question(
        question_text=question_text,
        question_type=question_type,
        correct_answer=correct_answer,
        choices=choices,
        topic=topic,
        parameters=dto.parameters or {},
        solution_steps=solution_steps,
        difficulty_level=difficulty_level,
        bloom_taxonomy_level=bloom_taxonomy_level,
        red_herrings=red_herrings,
        constraints=constraints,
        target_topics=target_topics,
        has_red_herring=has_red_herring,
    )


def _require_non_empty_str(value: str | None, field_name: str) -> str:
    """Validate and normalize required string values.

    Args:
        value: Candidate string value.
        field_name: Logical field name for error context.

    Returns:
        Normalized non-empty string.

    Raises:
        ValueError: If value is missing or blank.
    """

    if value is None or not value.strip():
        raise ValueError(f"{field_name} is required and must be non-empty.")
    normalized = value.strip()
    if _is_placeholder_text(normalized):
        raise ValueError(f"{field_name} contains placeholder text and is invalid.")
    return normalized


def _normalize_str_list(values: list[str] | None, default_empty: bool) -> list[str]:
    """Normalize string list inputs.

    Args:
        values: Candidate string list.
        default_empty: Whether to return `[]` when input is `None`.

    Returns:
        Normalized list of non-empty strings.

    Raises:
        ValueError: If the list contains blank items.
    """

    if values is None:
        return [] if default_empty else []

    normalized = [value.strip() for value in values]
    if any(not value for value in normalized):
        raise ValueError("String list fields must not contain empty values.")
    if any(_is_placeholder_text(value) for value in normalized):
        raise ValueError("String list fields must not contain placeholder values.")
    return normalized


def _resolve_choice_label_index(answer_text: str, choice_count: int) -> int | None:
    """Resolve `correct_answer` label (A/B/C or 1/2/3) into zero-based index."""

    if choice_count <= 0:
        return None

    normalized = answer_text.strip()
    if not normalized:
        return None
    normalized = _MINOR_TRAILING_PUNCTUATION_RE.sub("", normalized).strip()
    normalized = normalized.strip(_SURROUNDING_QUOTE_CHARS).strip()
    if not normalized:
        return None

    alpha_match = _CHOICE_LABEL_ANSWER_RE.fullmatch(normalized)
    if alpha_match is not None:
        label = alpha_match.group(1).lower()
        index = ord(label) - ord("a")
        if 0 <= index < choice_count:
            return index
        return None

    numeric_match = _CHOICE_NUMERIC_ANSWER_RE.fullmatch(normalized)
    if numeric_match is not None:
        index = int(numeric_match.group(1)) - 1
        if 0 <= index < choice_count:
            return index
        return None

    return None


def _normalize_mixed_str_list(
    values: list[str | dict[str, Any]] | dict[str, Any] | str | None,
    default_empty: bool,
    field_name: str,
    preferred_keys: tuple[str, ...],
) -> list[str]:
    """Normalize string/object list payloads into plain non-empty strings."""

    if values is None:
        return [] if default_empty else []

    if isinstance(values, str):
        normalized_values: list[str | dict[str, Any]] = [values]
    elif isinstance(values, Mapping):
        if field_name == "constraints":
            normalized_values = [{str(key): value} for key, value in values.items()]
        else:
            normalized_values = [dict(values)]
    else:
        normalized_values = values

    normalized: list[str] = []
    for item in normalized_values:
        if isinstance(item, str):
            candidate = item.strip()
            if not candidate:
                raise ValueError(f"{field_name} must not contain empty strings.")
            if _is_placeholder_text(candidate):
                raise ValueError(f"{field_name} must not contain placeholder values.")
            normalized.append(candidate)
            continue

        if isinstance(item, Mapping):
            extracted = _extract_text_from_mapping(item, preferred_keys=preferred_keys)
            if extracted is None and field_name == "constraints":
                extracted = _stringify_constraints_mapping(item)
            if extracted is None:
                extracted = _stringify_mapping_payload(item)
            if extracted is None:
                raise ValueError(f"{field_name} contains an object without readable text value.")
            if _is_placeholder_text(extracted):
                raise ValueError(f"{field_name} must not contain placeholder values.")
            normalized.append(extracted)
            continue

        raise ValueError(f"{field_name} contains unsupported item type: {type(item).__name__}.")

    return normalized


def _stringify_constraints_mapping(payload: Mapping[str, Any]) -> str | None:
    """Convert constraints mapping payload into human-readable constraint text."""

    if not payload:
        return None

    parts: list[str] = []
    for key in sorted(payload.keys()):
        raw_key = str(key).strip()
        if not raw_key:
            continue

        value = payload.get(key)
        if value is True or value is None:
            parts.append(raw_key)
            continue
        if isinstance(value, bool):
            parts.append(raw_key if value else f"{raw_key}: false")
            continue
        if isinstance(value, str):
            normalized_value = value.strip()
            if not normalized_value:
                parts.append(raw_key)
                continue
            if normalized_value.lower() in {"true", "required", "mandatory", "yes"}:
                parts.append(raw_key)
            else:
                parts.append(f"{raw_key}: {normalized_value}")
            continue
        if isinstance(value, (int, float)):
            parts.append(f"{raw_key}: {value}")
            continue
        if isinstance(value, list):
            normalized_items = [str(item).strip() for item in value if str(item).strip()]
            if normalized_items:
                parts.append(f"{raw_key}: {', '.join(normalized_items)}")
            else:
                parts.append(raw_key)
            continue
        if isinstance(value, Mapping):
            nested_text = json.dumps(value, ensure_ascii=True, sort_keys=True)
            parts.append(f"{raw_key}: {nested_text}")
            continue

        normalized_fallback = str(value).strip() if value is not None else ""
        if normalized_fallback:
            parts.append(f"{raw_key}: {normalized_fallback}")
        else:
            parts.append(raw_key)

    if not parts:
        return None
    return "; ".join(parts)


def _extract_text_from_mapping(
    payload: Mapping[str, Any],
    preferred_keys: tuple[str, ...],
) -> str | None:
    """Extract best-effort text value from mapping payload."""

    for key in preferred_keys:
        raw = payload.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()

    for raw in payload.values():
        if isinstance(raw, str) and raw.strip():
            return raw.strip()

    return None


def _stringify_mapping_payload(payload: Mapping[str, Any]) -> str | None:
    """Convert mapping payload into deterministic readable text.

    This fallback is used when preferred text keys are missing and mapping
    values are structured/scalar (for example: `{\"max_lines_of_code\": 2}`).
    """

    if not payload:
        return None

    parts: list[str] = []
    for key in sorted(payload.keys()):
        value = payload.get(key)
        if isinstance(value, str):
            candidate = value.strip()
            if candidate:
                parts.append(f"{key}: {candidate}")
            continue
        if isinstance(value, (int, float, bool)):
            parts.append(f"{key}: {value}")
            continue
        if isinstance(value, list):
            normalized_items = [str(item).strip() for item in value if str(item).strip()]
            if normalized_items:
                parts.append(f"{key}: {', '.join(normalized_items)}")
            continue
        if isinstance(value, Mapping):
            nested_text = json.dumps(value, ensure_ascii=True, sort_keys=True)
            parts.append(f"{key}: {nested_text}")
            continue

        if value is not None:
            normalized_value = str(value).strip()
            if normalized_value:
                parts.append(f"{key}: {normalized_value}")

    if not parts:
        fallback_text = json.dumps(dict(payload), ensure_ascii=True, sort_keys=True)
        return fallback_text.strip() or None

    return "; ".join(parts)


def _is_placeholder_text(value: str) -> bool:
    """Return whether text is a known placeholder token."""

    normalized = " ".join(value.strip().split()).lower()
    if not normalized:
        return True
    return normalized in _PLACEHOLDER_TOKENS


def _normalize_answer_choice_match_key(value: str) -> str:
    """Build a safe normalized key for answer-choice alignment checks."""

    normalized = " ".join(value.strip().split())
    normalized = normalized.strip(_SURROUNDING_QUOTE_CHARS)
    normalized = " ".join(normalized.split())
    normalized = _MINOR_TRAILING_PUNCTUATION_RE.sub("", normalized).strip()
    normalized = normalized.strip(_SURROUNDING_QUOTE_CHARS)
    return normalized.casefold()


def _to_int(value: int | str | None, field_name: str) -> int:
    """Convert mixed integer-like values into `int`.

    Args:
        value: Candidate integer value.
        field_name: Logical field name for error context.

    Returns:
        Converted integer value.

    Raises:
        ValueError: If conversion fails.
    """

    if value is None:
        raise ValueError(f"{field_name} is required.")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return int(value.strip())
        except ValueError as exc:
            raise ValueError(f"{field_name} must be an integer.") from exc
    raise ValueError(f"{field_name} must be an integer.")


def _to_float(value: float | int | str | None, field_name: str) -> float:
    """Convert mixed numeric-like values into `float`.

    Args:
        value: Candidate numeric value.
        field_name: Logical field name for error context.

    Returns:
        Converted float value.

    Raises:
        ValueError: If conversion fails.
    """

    if value is None:
        raise ValueError(f"{field_name} is required.")
    if isinstance(value, float):
        return value
    if isinstance(value, int):
        return float(value)
    if isinstance(value, str) and value.strip():
        try:
            return float(value.strip())
        except ValueError as exc:
            raise ValueError(f"{field_name} must be numeric.") from exc
    raise ValueError(f"{field_name} must be numeric.")


def _to_bool(value: bool | str | None, field_name: str) -> bool:
    """Convert mixed boolean-like values into `bool`.

    Args:
        value: Candidate boolean value.
        field_name: Logical field name for error context.

    Returns:
        Converted boolean value.

    Raises:
        ValueError: If conversion fails.
    """

    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
    raise ValueError(f"{field_name} must be a boolean.")


def _to_exam_format(value: str) -> ExamFormat:
    """Convert string value into `ExamFormat`.

    Args:
        value: Candidate exam format.

    Returns:
        Converted `ExamFormat` value.

    Raises:
        ValueError: If conversion fails.
    """

    normalized = value.strip().lower()
    try:
        return ExamFormat(normalized)
    except ValueError as exc:
        raise ValueError(f"Unsupported exam format: {value}") from exc


def _to_question_type(value: str) -> QuestionType:
    """Convert string value into `QuestionType`.

    Args:
        value: Candidate question type.

    Returns:
        Converted `QuestionType` value.

    Raises:
        ValueError: If conversion fails.
    """

    normalized = value.strip().upper()
    try:
        return QuestionType(normalized)
    except ValueError as exc:
        raise ValueError(f"Unsupported question_type: {value}") from exc


def _to_subject_type(value: str) -> SubjectType:
    """Convert string value into `SubjectType`.

    Args:
        value: Candidate subject value.

    Returns:
        Converted `SubjectType` value.

    Raises:
        ValueError: If conversion fails.
    """

    normalized = value.strip().upper()
    try:
        return SubjectType(normalized)
    except ValueError as exc:
        raise ValueError(f"Unsupported subject: {value}") from exc


def _to_bloom_taxonomy_level(value: str) -> BloomTaxonomyLevel:
    """Convert string value into `BloomTaxonomyLevel`.

    Args:
        value: Candidate bloom taxonomy value.

    Returns:
        Converted `BloomTaxonomyLevel` value.

    Raises:
        ValueError: If conversion fails.
    """

    normalized = value.strip().lower()
    try:
        return BloomTaxonomyLevel(normalized)
    except ValueError as exc:
        raise ValueError(f"Unsupported bloom_taxonomy_level: {value}") from exc


def map_skeleton(dto: QuestionSkeletonDTO) -> QuestionSkeleton:
    """Map `QuestionSkeletonDTO` into validated `QuestionSkeleton`.

    Args:
        dto: Loose question skeleton DTO parsed from LLM output.

    Returns:
        Strictly validated domain skeleton.

    Raises:
        ValueError: If required DTO fields are missing or malformed.
    """

    topic = _require_non_empty_str(dto.topic, field_name="topic")
    difficulty_level = _to_int(dto.difficulty_level, field_name="difficulty_level")
    question_type = _to_question_type(_require_non_empty_str(dto.question_type, field_name="question_type"))
    intent_seed = _require_non_empty_str(dto.intent_seed, field_name="intent_seed")

    return QuestionSkeleton(
        topic=topic,
        difficulty_level=difficulty_level,
        question_type=question_type,
        intent_seed=intent_seed,
    )
