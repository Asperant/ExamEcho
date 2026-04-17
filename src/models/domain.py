"""Domain data models for the ExamEcho platform.

This module defines strict, validation-focused entities used by API, service,
and orchestration layers.
"""

from __future__ import annotations

from enum import Enum
from math import isclose
from typing import Annotated, ClassVar, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from typing_extensions import TypeAliasType

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Percentage = Annotated[float, Field(ge=0.0, le=100.0)]
DifficultyLevel = Annotated[int, Field(ge=1, le=10)]
ExamYear = Annotated[int, Field(ge=1900, le=2100)]
JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue = TypeAliasType(
    "JsonValue",
    "str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]",
)


class DomainModel(BaseModel):
    """Base class for strict domain models.

    Attributes:
        model_config (ConfigDict): Shared configuration that enforces strict
            typing and rejects undeclared fields.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(strict=True, extra="forbid")


class BloomTaxonomyLevel(str, Enum):
    """Bloom taxonomy levels for classifying cognitive complexity.

    Attributes:
        REMEMBER: Recall facts and basic concepts.
        UNDERSTAND: Explain ideas and concepts.
        APPLY: Use information in a new context.
        ANALYZE: Differentiate and connect ideas.
        EVALUATE: Justify decisions and critique solutions.
        CREATE: Generate new work or original solutions.
    """

    REMEMBER = "remember"
    UNDERSTAND = "understand"
    APPLY = "apply"
    ANALYZE = "analyze"
    EVALUATE = "evaluate"
    CREATE = "create"


class ExamFormat(str, Enum):
    """Supported exam composition formats.

    Attributes:
        TEST: Multiple-choice exam structure.
        CLASSIC: Open-ended/classic exam structure.
        MIXED: Hybrid structure with both test and classic questions.
        CODING: Programming/coding-focused exam structure.
        FILL_IN_THE_BLANK: Fill-in-the-blank exam structure.
    """

    TEST = "test"
    CLASSIC = "classic"
    MIXED = "mixed"
    CODING = "coding"
    FILL_IN_THE_BLANK = "fill_in_the_blank"


class SubjectType(str, Enum):
    """Supported subject domains for subject-agnostic exam generation.

    Attributes:
        SOFTWARE: Software engineering and computer science focused domain.
        MATHEMATICS: Mathematics focused domain.
        TURKISH: Turkish language and literature focused domain.
        SCIENCE: General science focused domain.
        HISTORY: History focused domain.
        GENERAL: Generic multi-domain fallback.
    """

    SOFTWARE = "SOFTWARE"
    MATHEMATICS = "MATHEMATICS"
    TURKISH = "TURKISH"
    SCIENCE = "SCIENCE"
    HISTORY = "HISTORY"
    GENERAL = "GENERAL"


class QuestionType(str, Enum):
    """Supported question types.

    Attributes:
        TEST: Multiple-choice question type.
        CLASSIC: Open-ended/classic question type.
        CODE: Coding/programming question type.
        FILL_BLANK: Fill-in-the-blank question type.
    """

    TEST = "TEST"
    CLASSIC = "CLASSIC"
    CODE = "CODE"
    FILL_BLANK = "FILL_BLANK"


class TopicWeight(DomainModel):
    """Probability metadata for a topic within an exam blueprint.

    Attributes:
        topic_name (str): Human-readable topic name.
        weight_percentage (float): Relative weight in range [0, 100].
        last_asked_year (int | None): Most recent known year where this topic
            appeared in an exam. `None` means unknown.
    """

    topic_name: NonEmptyStr = Field(..., description="Topic display name.")
    weight_percentage: Percentage = Field(
        ...,
        description="Topic likelihood/weight percentage.",
    )
    last_asked_year: ExamYear | None = Field(
        default=None,
        description="Most recent exam year for this topic.",
    )


class Question(DomainModel):
    """Represents a single generated question.

    Attributes:
        question_text (str): Main prompt shown to the student.
        question_type (QuestionType): Canonical question type category.
        correct_answer (str): Expected correct answer in non-empty text form.
        choices (list[str] | None): Optional answer choices used only for
            `QuestionType.TEST` questions.
        topic (str): Primary topic label associated with the question.
        parameters (dict[str, JsonValue]): Structured JSON-compatible parameter
            map for rendering, reproducibility, or downstream tooling.
        solution_steps (list[str]): Ordered solution explanation steps.
        difficulty_level (int): Difficulty score in range [1, 10].
        bloom_taxonomy_level (BloomTaxonomyLevel): Cognitive level label.
        red_herrings (list[str]): Trap parameters intentionally not required for
            the real solution path.
        constraints (list[str]): Mandatory constraints for solving the question.
        target_topics (list[str]): Topics covered by this question for
            cross-pollination and coverage tracking.
        has_red_herring (bool): Flag that indicates whether the question has
            at least one red herring element.
    """

    question_text: NonEmptyStr = Field(..., description="Question prompt text.")
    question_type: QuestionType = Field(..., description="Type of question.")
    correct_answer: NonEmptyStr = Field(..., description="Expected correct answer.")
    choices: list[str] | None = Field(
        default=None,
        description="Optional answer choices used for TEST questions.",
    )
    topic: NonEmptyStr = Field(..., description="Primary topic of the question.")
    parameters: dict[str, JsonValue] = Field(
        default_factory=dict,
        description="Optional JSON-compatible parameters for the question.",
    )
    solution_steps: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Ordered solution steps.",
    )
    difficulty_level: DifficultyLevel = Field(
        ...,
        description="Difficulty score from 1 (easiest) to 10 (hardest).",
    )
    bloom_taxonomy_level: BloomTaxonomyLevel = Field(
        ...,
        description="Bloom taxonomy level for the question.",
    )
    red_herrings: list[str] = Field(
        default_factory=list,
        description="Trap parameters that should not be used in the solution.",
    )
    constraints: list[str] = Field(
        default_factory=list,
        description="Mandatory constraints required by the question.",
    )
    target_topics: list[str] = Field(
        default_factory=list,
        description="Topics targeted by this question.",
    )
    has_red_herring: bool = Field(
        ...,
        description="Whether this question intentionally includes red herrings.",
    )

    @model_validator(mode="after")
    def validate_choices_for_question_type(self) -> Question:
        """Validate `choices` usage based on the question type.

        Returns:
            The validated model instance.

        Raises:
            ValueError: If `choices` does not match the `question_type` rules.
        """

        if self.question_type == QuestionType.TEST:
            if self.choices is None or len(self.choices) < 2:
                msg = "TEST questions must include at least two choices"
                raise ValueError(msg)
        elif self.choices is not None:
            msg = "choices can only be provided for TEST questions"
            raise ValueError(msg)

        return self


class ExamBlueprint(DomainModel):
    """Template model that defines how an exam should be generated.

    Attributes:
        format (ExamFormat): Selected exam format strategy.
        subject (SubjectType): Subject domain for the target exam.
        difficulty_distribution (dict[int, int]): Mapping from difficulty level
            to number of questions.
        topic_weights (list[TopicWeight]): Weighted list of topics that drives
            content coverage.
        total_question_count (int): Total number of questions in the exam.
        must_include_topics (list[str]): Topics that must be represented in the
            generated exam.
    """

    format: ExamFormat = Field(..., description="Requested exam format.")
    subject: SubjectType = Field(..., description="Requested exam subject domain.")
    difficulty_distribution: dict[int, int] = Field(
        ...,
        min_length=1,
        description="Question count distribution keyed by difficulty level.",
    )
    topic_weights: list[TopicWeight] = Field(
        ...,
        min_length=1,
        description="Non-empty list of weighted topics.",
    )
    total_question_count: int = Field(
        ...,
        gt=0,
        description="Total number of questions to generate.",
    )
    must_include_topics: list[str] = Field(
        default_factory=list,
        description="Topics that must appear in the generated exam.",
    )

    @model_validator(mode="after")
    def validate_distribution_and_topic_totals(self) -> ExamBlueprint:
        """Validate aggregate consistency constraints.

        Returns:
            The validated model instance.

        Raises:
            ValueError: If distribution totals are inconsistent.
        """

        if any(level < 1 or level > 10 for level in self.difficulty_distribution):
            msg = "difficulty_distribution keys must be between 1 and 10"
            raise ValueError(msg)

        if any(count <= 0 for count in self.difficulty_distribution.values()):
            msg = "difficulty_distribution values must be greater than 0"
            raise ValueError(msg)

        total_from_distribution = int(sum(self.difficulty_distribution.values()))
        if total_from_distribution != self.total_question_count:
            msg = "difficulty_distribution total must equal total_question_count"
            raise ValueError(msg)

        topic_total = float(sum(item.weight_percentage for item in self.topic_weights))
        if not isclose(topic_total, 100.0, rel_tol=0.0, abs_tol=1e-6):
            msg = "topic_weights weight_percentage values must sum to 100"
            raise ValueError(msg)

        return self


class QuestionSkeleton(DomainModel):
    """Represents a lightweight question skeleton used for two-stage generation.

    Attributes:
        topic (str): Primary topic label.
        difficulty_level (int): Difficulty score from 1 to 10.
        question_type (QuestionType): Target question type.
        intent_seed (str): Short intent or stem seed describing what the question will ask.
    """

    topic: NonEmptyStr = Field(..., description="Primary topic label.")
    difficulty_level: DifficultyLevel = Field(..., description="Difficulty score from 1 to 10.")
    question_type: QuestionType = Field(..., description="Target question type.")
    intent_seed: NonEmptyStr = Field(..., description="Short intent or stem seed.")
