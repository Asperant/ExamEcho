"""Unit tests for domain mapper normalization behavior."""

from __future__ import annotations

import pytest

from src.dto import QuestionDTO
from src.mappers import map_question
from src.models.domain import QuestionType


def test_question_dto_accepts_dict_shaped_constraints() -> None:
    """QuestionDTO should tolerate dict-shaped constraints payloads."""

    dto = QuestionDTO(
        question_text="Which UML diagram captures actor interactions?",
        question_type="TEST",
        correct_answer="Use Case Diagram",
        choices=["Use Case Diagram", "Class Diagram", "Activity Diagram", "Sequence Diagram"],
        topic="UML",
        parameters={},
        solution_steps=["Pick the diagram used for actors and system use cases."],
        constraints={"Must use UML terminology": True},
        red_herrings=[],
        target_topics=["UML"],
        difficulty_level=5,
        bloom_taxonomy_level="understand",
        has_red_herring=False,
    )

    assert isinstance(dto.constraints, dict)
    assert dto.constraints.get("Must use UML terminology") is True


def test_map_question_normalizes_dict_and_string_constraints() -> None:
    """Mapper should normalize tolerant constraints shapes into list[str]."""

    dict_dto = QuestionDTO(
        question_text="What is the goal of requirements analysis?",
        question_type="TEST",
        correct_answer="To define and clarify stakeholder needs",
        choices=[
            "To define and clarify stakeholder needs",
            "To optimize regex runtime complexity",
            "To enforce Python syntax rules",
            "To benchmark sorting algorithms",
        ],
        topic="Requirements Analysis",
        parameters={},
        solution_steps="Identify the analysis objective.",
        constraints={
            "Use software engineering terminology": True,
            "Tie answer to stakeholder needs": "required",
        },
        red_herrings={},
        target_topics="Requirements Analysis",
        difficulty_level=5,
        bloom_taxonomy_level="understand",
        has_red_herring=False,
    )

    dict_question = map_question(dict_dto)
    assert dict_question.constraints == [
        "Tie answer to stakeholder needs",
        "Use software engineering terminology",
    ]
    assert dict_question.solution_steps == ["Identify the analysis objective."]
    assert dict_question.target_topics == ["Requirements Analysis"]

    string_dto = QuestionDTO(
        question_text="Why is version control important in teams?",
        question_type="TEST",
        correct_answer="It enables collaborative change tracking",
        choices=[
            "It enables collaborative change tracking",
            "It replaces all testing",
            "It avoids requirements gathering",
            "It removes the need for code reviews",
        ],
        topic="Version Control",
        parameters={},
        solution_steps=["Relate version history to collaboration."],
        constraints="Must mention collaborative development context",
        red_herrings=[],
        target_topics=["Version Control"],
        difficulty_level=5,
        bloom_taxonomy_level="understand",
        has_red_herring=False,
    )

    string_question = map_question(string_dto)
    assert string_question.constraints == ["Must mention collaborative development context"]


def test_map_question_allows_superficial_test_answer_choice_mismatch() -> None:
    """TEST mapping should align superficial answer/choice formatting differences."""

    dto = QuestionDTO(
        question_text="UML'de nesneler arası mesaj sırasını hangi diyagram gösterir?",
        question_type="TEST",
        correct_answer=' "Sequence Diagram." ',
        choices=[
            "Use Case Diagram",
            "Sequence Diagram",
            "Class Diagram",
            "Activity Diagram",
        ],
        topic="UML",
        parameters={},
        solution_steps=["Mesaj sırasını gösteren diyagram Sequence Diagram'dır."],
        constraints=[],
        red_herrings=[],
        target_topics=["UML"],
        difficulty_level=5,
        bloom_taxonomy_level="understand",
        has_red_herring=False,
    )

    question = map_question(dto)
    assert question.question_type == QuestionType.TEST
    assert question.correct_answer == "Sequence Diagram"
    assert question.choices is not None
    assert "Sequence Diagram" in question.choices


def test_map_question_rejects_test_answer_when_no_safe_choice_alignment() -> None:
    """TEST mapping should reject clearly unmatched correct answers."""

    dto = QuestionDTO(
        question_text="Factory Method pattern hangi problemi çözer?",
        question_type="TEST",
        correct_answer="Observer Pattern",
        choices=[
            "Factory Method",
            "Singleton",
            "Decorator",
            "Command",
        ],
        topic="Design Patterns",
        parameters={},
        solution_steps=["Factory Method nesne oluşturma sorumluluğunu alt sınıflara devreder."],
        constraints=[],
        red_herrings=[],
        target_topics=["Design Patterns"],
        difficulty_level=5,
        bloom_taxonomy_level="understand",
        has_red_herring=False,
    )

    with pytest.raises(
        ValueError,
        match=r"exact or safely normalized match",
    ):
        map_question(dto)
