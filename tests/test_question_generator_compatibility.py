import pytest
from unittest.mock import AsyncMock, patch

from src.models.domain import ExamBlueprint, ExamFormat, SubjectType, TopicWeight
from src.dto import QuestionDTO, QuestionSkeletonDTO, QuestionSkeletonListDTO
from src.services.question_generator import QuestionGenerator, QuestionGenerationError

@pytest.fixture
def mock_blueprint():
    return ExamBlueprint(
        format=ExamFormat.TEST,
        subject=SubjectType.SOFTWARE,
        difficulty_distribution={3: 1},
        topic_weights=[TopicWeight(topic_name="Python", weight_percentage=100.0)],
        total_question_count=1
    )

@pytest.fixture
def question_generator():
    gen = QuestionGenerator(
        llm_provider=AsyncMock(),
        vector_store=AsyncMock(),
        analytics=AsyncMock(),
        feedback_svc=AsyncMock(),
        reward_svc=AsyncMock()
    )
    # mock _evaluate_questions to instantly pass
    gen._evaluate_questions = AsyncMock(return_value=[])
    gen._split_by_quality = lambda q, v: (q, [], [])
    return gen

@pytest.mark.asyncio
async def test_valid_skeletons_response(question_generator, mock_blueprint):
    # Mock LLM to return valid Skeletons first, then a single valid Question completion
    async def mock_call(*args, **kwargs):
        call_purpose = kwargs.get("call_purpose", "")
        if call_purpose == "skeleton_generation":
            return QuestionSkeletonListDTO(skeletons=[
                QuestionSkeletonDTO(topic="Python", difficulty_level=3, question_type="TEST", intent_seed="variables")
            ])
        elif call_purpose.startswith("completion_slot"):
            return QuestionDTO(
                question_text="What is a variable?",
                question_type="TEST",
                correct_answer="A storage unit.",
                choices=["A storage unit.", "Wrong"],
                topic="Python",
                difficulty_level=3,
                bloom_taxonomy_level="remember",
                has_red_herring=False
            )
        raise ValueError("Unexpected call")
        
    question_generator._orchestrator.call = AsyncMock(side_effect=mock_call)
    
    result = await question_generator.generate_questions_with_result(
        user_id="user_1",
        blueprint=mock_blueprint,
        skip_validation=True
    )
    assert len(result.questions) == 1
    assert result.questions[0].question_text == "What is a variable?"

@pytest.mark.asyncio
async def test_legacy_questions_fallback(question_generator, mock_blueprint):
    # Mock LLM to return NO skeletons, but returns questions payload
    async def mock_call(*args, **kwargs):
        call_purpose = kwargs.get("call_purpose", "")
        if call_purpose == "skeleton_generation":
            return QuestionSkeletonListDTO(
                skeletons=None,
                questions=[
                    QuestionDTO(
                        question_text="Legacy question",
                        question_type="TEST",
                        correct_answer="Old Answer",
                        choices=["Old Answer", "Old Wrong"],
                        topic="Python",
                        difficulty_level=3,
                        bloom_taxonomy_level="remember",
                        has_red_herring=False
                    )
                ]
            )
        raise ValueError("Unexpected call")
        
    question_generator._orchestrator.call = AsyncMock(side_effect=mock_call)
    
    result = await question_generator.generate_questions_with_result(
        user_id="user_1",
        blueprint=mock_blueprint,
        skip_validation=True
    )
    assert len(result.questions) == 1
    assert result.questions[0].question_text == "Legacy question"

@pytest.mark.asyncio
async def test_total_failure_controlled_error(question_generator, mock_blueprint):
    # Mock LLM to return completely garbled response without skeletons or questions
    async def mock_call(*args, **kwargs):
        return QuestionSkeletonListDTO(skeletons=None, questions=None)
        
    question_generator._orchestrator.call = AsyncMock(side_effect=mock_call)
    question_generator._orchestrator.get_last_raw_response_text = lambda: '{"random": true}'
    
    with pytest.raises(QuestionGenerationError) as exc_info:
        await question_generator.generate_questions_with_result(
            user_id="user_1",
            blueprint=mock_blueprint,
            skip_validation=True
        )
        
    assert "No valid generation payloads found" in str(exc_info.value)
    # Check context fields are properly propagated
    ctx = exc_info.value.context
    assert ctx["skeleton_missing"] is True
    assert ctx["legacy_fallback_attempted"] is False
    assert "random" in ctx["found_keys"]
