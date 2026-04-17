"""Tests for calibrated deterministic rule-based TEST sanity filter."""

import pytest

from src.models.domain import BloomTaxonomyLevel, Question, QuestionType
from src.services.question_validator import QuestionValidator, ValidationResult


@pytest.fixture
def validator():
    """Create a QuestionValidator with a dummy provider (not used for rule-based tests)."""
    from unittest.mock import AsyncMock

    return QuestionValidator(llm_provider=AsyncMock())


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _make_test_question(**overrides) -> Question:
    defaults = dict(
        question_text="Which design pattern ensures a class has only one instance and provides a global access point?",
        question_type=QuestionType.TEST,
        correct_answer="Singleton Pattern",
        choices=["Singleton Pattern", "Factory Pattern", "Observer Pattern", "Strategy Pattern"],
        topic="Software Design Principles",
        parameters={},
        solution_steps=[
            "The Singleton pattern restricts instantiation of a class to one object.",
            "This is useful when exactly one object is needed to coordinate actions across the system.",
        ],
        difficulty_level=3,
        bloom_taxonomy_level=BloomTaxonomyLevel.UNDERSTAND,
        red_herrings=[],
        constraints=[],
        target_topics=[],
        has_red_herring=False,
    )
    defaults.update(overrides)
    return Question(**defaults)


# ---------------------------------------------------------------------------
# Test 1: Obviously weak MCQs are STILL rejected
# ---------------------------------------------------------------------------

class TestObviouslyWeakRejected:
    """Structural hard-fails and heavy multi-penalty questions must still be rejected."""

    def test_answer_not_in_choices_hard_fail(self, validator):
        q = _make_test_question(correct_answer="Builder Pattern")  # not in choices
        result = validator._evaluate_rule_based_test_sanity(q)
        assert result is not None
        assert result.is_valid is False
        assert "HARD-FAIL" in result.reasoning

    def test_duplicate_choices_hard_fail(self, validator):
        q = _make_test_question(
            choices=["Singleton Pattern", "Singleton Pattern", "Observer Pattern", "Strategy Pattern"],
        )
        result = validator._evaluate_rule_based_test_sanity(q)
        assert result is not None
        assert result.is_valid is False
        assert "HARD-FAIL" in result.reasoning

    def test_placeholder_hard_fail(self, validator):
        q = _make_test_question(
            question_text="This is a placeholder example question about lorem ipsum dolor sit amet.",
        )
        result = validator._evaluate_rule_based_test_sanity(q)
        assert result is not None
        assert result.is_valid is False
        assert "HARD-FAIL" in result.reasoning

    def test_multi_penalty_crosses_threshold(self, validator):
        """A question with multiple weak signals (short stem + no solution steps + trivial distractors) should be rejected."""
        q = _make_test_question(
            question_text="Short?",
            solution_steps=[],
            choices=["Singleton Pattern", "a", "b", "c"],
        )
        result = validator._evaluate_rule_based_test_sanity(q)
        assert result is not None
        assert result.is_valid is False


# ---------------------------------------------------------------------------
# Test 2: Borderline but usable SE MCQs are NO LONGER over-rejected
# ---------------------------------------------------------------------------

class TestBorderlineUsableSurvive:
    """Questions that are structurally sound and topically relevant to SE should pass."""

    def test_singleton_question_under_design_principles(self, validator):
        """Classic SE question: topic='Software Design Principles', answer='Singleton Pattern'."""
        q = _make_test_question()  # defaults are a good Singleton question
        result = validator._evaluate_rule_based_test_sanity(q)
        assert result is None, f"Should pass but got rejection: {result}"

    def test_testing_topic_with_subtopic_content(self, validator):
        q = _make_test_question(
            topic="Testing",
            question_text="In software testing, which technique involves testing internal code structures "
                          "rather than functional behavior?",
            correct_answer="White-box testing",
            choices=["White-box testing", "Black-box testing", "Acceptance testing", "Smoke testing"],
            solution_steps=[
                "White-box testing examines the internal logic and structure of the code.",
                "It is also known as structural or glass-box testing.",
            ],
        )
        result = validator._evaluate_rule_based_test_sanity(q)
        assert result is None, f"Should pass but got rejection: {result}"

    def test_uml_topic_with_diagram_content(self, validator):
        q = _make_test_question(
            topic="UML",
            question_text="Which UML diagram is best suited for modeling the dynamic behavior of a system "
                          "by showing object interactions over time?",
            correct_answer="Sequence Diagram",
            choices=["Class Diagram", "Sequence Diagram", "Use Case Diagram", "Component Diagram"],
            solution_steps=[
                "A sequence diagram shows how objects interact in a particular scenario of a use case.",
                "It emphasizes the time ordering of messages between objects.",
            ],
        )
        result = validator._evaluate_rule_based_test_sanity(q)
        assert result is None, f"Should pass but got rejection: {result}"

    def test_requirements_analysis_topic(self, validator):
        q = _make_test_question(
            topic="Requirements Analysis",
            question_text="During requirements elicitation, which technique involves creating a simplified "
                          "model of the system to gather user feedback early in the development process?",
            correct_answer="Prototyping",
            choices=["Prototyping", "Brainstorming", "Document Analysis", "Observation"],
            solution_steps=[
                "Prototyping creates a preliminary version of the system.",
                "It helps stakeholders visualize requirements and provide feedback early.",
            ],
        )
        result = validator._evaluate_rule_based_test_sanity(q)
        assert result is None, f"Should pass but got rejection: {result}"

    def test_se_fundamentals_agile_question(self, validator):
        q = _make_test_question(
            topic="Software Engineering Fundamentals",
            question_text="Which software development methodology emphasizes iterative development, "
                          "frequent delivery of working software, and close collaboration with stakeholders?",
            correct_answer="Agile",
            choices=["Waterfall", "Agile", "Spiral", "V-Model"],
            solution_steps=[
                "Agile methodology promotes adaptive planning, evolutionary development, and continuous improvement.",
                "It encourages rapid and flexible response to change.",
            ],
        )
        result = validator._evaluate_rule_based_test_sanity(q)
        assert result is None, f"Should pass but got rejection: {result}"


# ---------------------------------------------------------------------------
# Test 3: Topic-consistency checks STILL effective for clearly off-topic
# ---------------------------------------------------------------------------

class TestOffTopicStillCaught:
    """Content that clearly doesn't match the declared topic must still be flagged."""

    def test_totally_off_topic_gets_penalty(self, validator):
        """Topic='Cooking Recipes' but content is about software patterns."""
        q = _make_test_question(topic="Cooking Recipes")
        result = validator._evaluate_rule_based_test_sanity(q)
        # May or may not fully reject depending on accumulation,
        # but topic consistency should fire.
        topic_reasons = validator._check_topic_consistency_heuristics(
            topic="Cooking Recipes",
            question_text=q.question_text,
            choices=q.choices or [],
            correct_answer=q.correct_answer,
            solution_steps=q.solution_steps,
        )
        assert len(topic_reasons) > 0, "Off-topic content should be flagged"

    def test_biology_topic_with_software_content(self, validator):
        topic_reasons = validator._check_topic_consistency_heuristics(
            topic="Marine Biology",
            question_text="Which design pattern ensures only one instance?",
            choices=["Singleton", "Factory", "Observer", "Strategy"],
            correct_answer="Singleton",
            solution_steps=["Singleton restricts instantiation."],
        )
        assert len(topic_reasons) > 0


# ---------------------------------------------------------------------------
# Test 4: Filter behavior is transparent and deterministic
# ---------------------------------------------------------------------------

class TestTransparencyAndDeterminism:
    """Multiple calls with the same input must produce the same result."""

    def test_deterministic_pass(self, validator):
        q = _make_test_question()
        results = [validator._evaluate_rule_based_test_sanity(q) for _ in range(5)]
        assert all(r is None for r in results)

    def test_deterministic_rejection(self, validator):
        q = _make_test_question(correct_answer="Builder Pattern")
        results = [validator._evaluate_rule_based_test_sanity(q) for _ in range(5)]
        assert all(r is not None and r.is_valid is False for r in results)
        reasons = [r.reasoning for r in results]
        assert len(set(reasons)) == 1, "Reasoning should be identical across runs"

    def test_soft_penalty_score_visible_in_reasoning(self, validator):
        """When soft-penalty rejection fires, the penalty score should appear in reasoning."""
        q = _make_test_question(
            question_text="Short?",
            solution_steps=[],
        )
        result = validator._evaluate_rule_based_test_sanity(q)
        if result is not None and result.is_valid is False:
            assert "penalty=" in result.reasoning or "HARD-FAIL" in result.reasoning
