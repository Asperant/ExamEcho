"""Deterministic mock implementation of the LLM provider interface."""

from __future__ import annotations

from pydantic import ValidationError

from src.core.llm_interface import BaseLLMProvider, ProviderCapabilities, T


class MockLLMProvider(BaseLLMProvider):
    """Mock provider that returns deterministic structured payloads."""

    @property
    def capabilities(self) -> ProviderCapabilities:
        """Return mock-provider capability metadata."""

        return ProviderCapabilities(structured_json=True, streaming=False)

    async def generate_structured_output(
        self,
        prompt: str,
        system_instruction: str | None,
        response_model: type[T],
    ) -> T:
        """Return deterministic outputs for known pipeline models.

        Args:
            prompt: Input prompt text.
            system_instruction: Optional system instruction text.
            response_model: Requested Pydantic output model.

        Returns:
            Parsed deterministic model instance.

        Raises:
            ValueError: If requested response model is unsupported.
            RuntimeError: If deterministic payload cannot be validated.
        """

        _ = prompt
        _ = system_instruction

        payload = self._payload_for_model(response_model=response_model)

        try:
            return response_model.model_validate(payload)
        except ValidationError as exc:
            raise RuntimeError(
                f"Mock payload could not be validated for model '{response_model.__name__}'."
            ) from exc

    @staticmethod
    def _payload_for_model(response_model: type[T]) -> dict[str, object]:
        """Build deterministic payload by response model name.

        Args:
            response_model: Requested response model class.

        Returns:
            Deterministic payload dictionary.

        Raises:
            ValueError: If model is unknown to mock provider.
        """

        model_name = response_model.__name__

        if model_name == "BlueprintDTO":
            return {
                "format": "test",
                "subject": "GENERAL",
                "difficulty_distribution": {5: 1},
                "topic_weights": [
                    {
                        "topic_name": "general_concepts",
                        "weight_percentage": 100.0,
                        "last_asked_year": 2025,
                    }
                ],
                "total_question_count": 1,
                "must_include_topics": ["general_concepts"],
            }

        if model_name == "QuestionListDTO":
            return {
                "questions": [
                    {
                        "question_text": "Temel kavramı kısa şekilde açıklayın.",
                        "question_type": "CLASSIC",
                        "correct_answer": "Temel kavramın öz tanımı.",
                        "topic": "general_concepts",
                        "parameters": {},
                        "solution_steps": ["Ana kavramı tanımla", "Kısa örnek ver"],
                        "difficulty_level": 5,
                        "bloom_taxonomy_level": "understand",
                        "red_herrings": [],
                        "constraints": ["Kısa ve net cevap"],
                        "target_topics": ["general_concepts"],
                        "has_red_herring": False,
                    }
                ]
            }

        if model_name == "ValidationResult":
            return {
                "is_valid": True,
                "reasoning": "Soru çözülebilir ve tutarlı.",
                "suggested_fixes": [],
                "confidence_score": 0.95,
            }

        raise ValueError(f"MockLLMProvider does not support response model '{model_name}'.")
