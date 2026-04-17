import pytest
from unittest.mock import AsyncMock, patch
import asyncio

from src.models.domain import Question, QuestionType
from src.services.question_validator import QuestionValidator, ValidationResult
from src.orchestration.llm_orchestrator import LLMOrchestrator

@pytest.fixture
def mock_llm_provider():
    return AsyncMock()

@pytest.fixture
def question_validator(mock_llm_provider):
    return QuestionValidator(llm_provider=mock_llm_provider)

@pytest.mark.asyncio
async def test_malformed_json_caught_as_validator_failed(question_validator):
    # Mock LLM to throw ValueError simulating pydantic parsing fail
    question_validator._orchestrator.call = AsyncMock(side_effect=ValueError("Malformed JSON dictionary"))
    
    q = Question(
        question_text="Simple short question not passing deterministic strong logic because it's too short.",
        question_type=QuestionType.TEST,
        correct_answer="Yes",
        choices=["Yes", "No"],
        topic="Math",
        difficulty_level=1,
        bloom_taxonomy_level="remember",
        has_red_herring=False
    )
    
    result = await question_validator.evaluate_question(q)
    
    # Should not be 'is_valid=False' with semantic reasoning. 
    # Should be validator_failed=True
    assert result.is_valid is False
    assert result.validator_failed is True
    assert "LLM Validator runtime/parse failure:" in result.reasoning

@pytest.mark.asyncio
async def test_deterministic_strong_question_survives(question_validator):
    # Mock LLM to throw ValueError
    question_validator._orchestrator.call = AsyncMock(side_effect=ValueError("Malformed JSON dictionary..."))
    
    # A strong question that bypasses LLM
    q = Question(
        question_text="Here is a very long, highly structural question. ```python\nprint('hello')\n``` What does this code print? It has more than enough length and specificity.",
        question_type=QuestionType.TEST,
        correct_answer="hello",
        choices=["hello", "world", "bye"],
        topic="Software",
        difficulty_level=3,
        bloom_taxonomy_level="understand",
        has_red_herring=False
    )
    
    result = await question_validator.evaluate_question(q)
    
    # Due to strong pass, it doesn't even hit the orchestrator!
    assert result.is_valid is True
    assert result.validator_unverified is True
    assert result.confidence_score == 1.0
    question_validator._orchestrator.call.assert_not_called()

@pytest.mark.asyncio
async def test_bad_question_rejected(question_validator):
    q = Question(
        question_text="Short.",
        question_type=QuestionType.TEST,
        correct_answer="True",
        choices=["True", "True"], # DUPLICATED CHOICES, deterministic rejection
        topic="Software",
        difficulty_level=3,
        bloom_taxonomy_level="understand",
        has_red_herring=False
    )
    
    result = await question_validator.evaluate_question(q)
    
    assert result.is_valid is False
    assert "rejected the question" in result.reasoning
    assert "must be unique" in result.reasoning.lower()

def test_validator_retry_policy_applied(mock_llm_provider):
    validator = QuestionValidator(llm_provider=mock_llm_provider)
    assert validator._orchestrator._max_retries == 2
