"""Tolerant DTO models for absorbing imperfect LLM outputs."""

from __future__ import annotations

from typing import TypeAlias

from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import TypeAliasType

DtoJsonScalar: TypeAlias = str | int | float | bool | None
DtoJsonValue = TypeAliasType(
    "DtoJsonValue",
    "str | int | float | bool | None | list[DtoJsonValue] | dict[str, DtoJsonValue]",
)


class TopicWeightDTO(BaseModel):
    """Loose DTO representation of topic-weight metadata.

    Attributes:
        topic_name: Topic label provided by the LLM.
        weight_percentage: Relative topic weight candidate.
        last_asked_year: Last known asked year candidate.
    """

    model_config = ConfigDict(strict=False, extra="ignore")

    topic_name: str | None = None
    weight_percentage: float | int | str | None = None
    last_asked_year: int | str | None = None


class BlueprintDTO(BaseModel):
    """Loose DTO representation of `ExamBlueprint`.

    Attributes:
        format: Exam format candidate.
        subject: Subject domain candidate.
        difficulty_distribution: Difficulty-to-question-count mapping candidate.
        topic_weights: Topic-weight candidate records. Accepts both preferred
            list format and temporary dict format `{topic_name: weight}` for
            local-model tolerance.
        total_question_count: Total question count candidate.
        must_include_topics: Topics that must exist in generated exam.
    """

    model_config = ConfigDict(strict=False, extra="ignore")

    format: str | None = None
    subject: str | None = None
    difficulty_distribution: dict[str | int, int | str] | None = None
    topic_weights: list[TopicWeightDTO] | dict[str, float | int | str] | None = None
    total_question_count: int | str | None = None
    must_include_topics: list[str] | None = None


class QuestionDTO(BaseModel):
    """Loose DTO representation of `Question`.

    Attributes:
        question_text: Prompt text candidate.
        question_type: Question type candidate.
        correct_answer: Correct answer candidate.
        choices: Optional choices candidate for test questions.
        options: Alias-style options candidate sometimes used by local models.
        explanation: Free-text explanation candidate that can be converted into
            `solution_steps` when explicit step list is missing.
        topic: Main topic candidate.
        parameters: Optional parameter dictionary candidate.
        solution_steps: Solution steps candidate. Tolerates list/dict/string
            local-model variations.
        difficulty_level: Difficulty level candidate.
        bloom_taxonomy_level: Bloom taxonomy level candidate.
        red_herrings: Red-herring entries candidate. Tolerates list/dict/string
            local-model variations.
        constraints: Constraint entries candidate. Tolerates list/dict/string
            local-model variations.
        target_topics: Covered topic labels candidate. Tolerates list/dict/string
            local-model variations.
        has_red_herring: Red-herring flag candidate.
    """

    model_config = ConfigDict(strict=False, extra="ignore")

    question_text: str | None = None
    question_type: str | None = None
    correct_answer: str | None = None
    choices: list[str | dict[str, DtoJsonValue]] | None = None
    options: list[str | dict[str, DtoJsonValue]] | None = None
    explanation: str | None = None
    topic: str | None = None
    parameters: dict[str, DtoJsonValue] | None = None
    solution_steps: list[str | dict[str, DtoJsonValue]] | dict[str, DtoJsonValue] | str | None = None
    difficulty_level: int | str | None = None
    bloom_taxonomy_level: str | None = None
    red_herrings: list[str | dict[str, DtoJsonValue]] | dict[str, DtoJsonValue] | str | None = None
    constraints: list[str | dict[str, DtoJsonValue]] | dict[str, DtoJsonValue] | str | None = None
    target_topics: list[str | dict[str, DtoJsonValue]] | dict[str, DtoJsonValue] | str | None = None
    has_red_herring: bool | str | None = None


class QuestionListDTO(BaseModel):
    """Loose DTO wrapper for list-based question payloads.

    Attributes:
        questions: Question candidate records.
    """

    model_config = ConfigDict(strict=False, extra="ignore")

    questions: list[QuestionDTO | dict[str, DtoJsonValue] | str] | None = Field(default=None)


class ValidationResultDTO(BaseModel):
    """Loose DTO representation of validator output payloads.

    Attributes:
        is_valid: Validation outcome candidate.
        confidence_score: Confidence score candidate.
        reasoning: Reasoning candidate in string/list/dict form.
        suggested_fixes: Suggested fixes candidate in string-list/object-list form.
        validation_result: Optional nested validation result object.
        technical_consistency: Optional technical consistency notes.
        validity_reasons: Optional structured validity reasons payload.
    """

    model_config = ConfigDict(strict=False, extra="ignore")

    is_valid: bool | str | None = None
    confidence_score: float | int | str | None = None
    reasoning: str | list[str] | dict[str, object] | None = None
    suggested_fixes: list[str] | list[dict[str, object]] | None = None
    validation_result: dict[str, object] | None = None
    technical_consistency: list[str] | None = None
    validity_reasons: list[dict[str, object]] | list[str] | None = None


class QuestionSkeletonDTO(BaseModel):
    """Loose DTO representation of `QuestionSkeleton`.

    Attributes:
        topic: Topic candidate.
        difficulty_level: Difficulty level candidate.
        question_type: Question type candidate.
        intent_seed: Intent candidate.
    """

    model_config = ConfigDict(strict=False, extra="ignore")

    topic: str | None = None
    difficulty_level: int | str | None = None
    question_type: str | None = None
    intent_seed: str | None = None


class QuestionSkeletonListDTO(BaseModel):
    """Loose DTO wrapper for list-based skeleton payloads."""

    model_config = ConfigDict(strict=False, extra="ignore")

    skeletons: list[QuestionSkeletonDTO | dict[str, DtoJsonValue] | str] | None = Field(default=None)
    questions: list[QuestionDTO | dict[str, DtoJsonValue] | str] | None = Field(default=None)
