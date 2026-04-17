"""Base contracts and defaults for subject-aware behavior injection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, TypeAlias

from src.models.domain import ExamBlueprint

DynamicRuleValue: TypeAlias = str | list[str] | bool
DynamicRules: TypeAlias = dict[str, DynamicRuleValue]


class PerformanceProvider(Protocol):
    """Protocol for memory providers used by adaptive subject strategies."""

    def get_topic_performance(self, topic: str, user_id: str) -> float:
        """Return topic validation success rate in [0, 1]."""

    def get_difficulty_performance(self, level: int, user_id: str) -> float:
        """Return difficulty validation success rate in [0, 1]."""


class BaseSubjectStrategy(ABC):
    """Abstract strategy for subject-specific generation and validation behavior."""

    @abstractmethod
    def build_generation_rules(self) -> list[str]:
        """Return subject-specific rules for question generation prompts.

        Returns:
            Ordered generation rules that should be merged into prompt rules.
        """

    @abstractmethod
    def build_validation_rules(self) -> list[str]:
        """Return subject-specific rules for question validation prompts.

        Returns:
            Ordered validation rules for critic prompts.
        """

    @abstractmethod
    def build_retrieval_query_fragment(self) -> str:
        """Return a subject-specific semantic retrieval query fragment.

        Returns:
            Query fragment that guides vector similarity retrieval.
        """

    @abstractmethod
    def build_prompt_style(self) -> str:
        """Return style guidance injected into system instructions.

        Returns:
            Short style description for deterministic prompt tone.
        """

    @abstractmethod
    def adapt_to_context(
        self,
        blueprint: ExamBlueprint,
        performance_provider: PerformanceProvider | None = None,
        user_id: str | None = None,
    ) -> DynamicRules:
        """Derive dynamic behavior rules from runtime blueprint context.

        Args:
            blueprint: Blueprint containing weighted topics and target metadata.
            performance_provider: Optional feedback provider for historical
                performance-aware adaptations.
            user_id: Optional user identifier for user-scoped performance data.

        Returns:
            Dynamic rules dictionary for prompt and retrieval adaptation.
        """


class GeneralSubjectStrategy(BaseSubjectStrategy):
    """Fallback strategy for subjects without dedicated implementations."""

    def build_generation_rules(self) -> list[str]:
        """Build generic generation rules.

        Returns:
            Generic generation constraints.
        """

        return [
            "Sorular konu kapsamına sadık, teknik olarak tutarlı ve ölçülebilir olmalı.",
            "Gereksiz karmaşıklık ekleme; net ve değerlendirilebilir soru üret.",
        ]

    def build_validation_rules(self) -> list[str]:
        """Build generic validation rules.

        Returns:
            Generic critic constraints.
        """

        return [
            "Soru ile correct_answer birbiriyle teknik olarak uyumlu olmalı.",
            "solution_steps adımları uygulanabilir ve sonucu destekler olmalı.",
        ]

    def build_retrieval_query_fragment(self) -> str:
        """Build generic retrieval fragment.

        Returns:
            Generic semantic retrieval hint.
        """

        return "general exam topics"

    def build_prompt_style(self) -> str:
        """Build generic style hint.

        Returns:
            Prompt style guidance.
        """

        return "Açık, ölçülebilir ve teknik doğruluğu yüksek bir üslup kullan."

    def adapt_to_context(
        self,
        blueprint: ExamBlueprint,
        performance_provider: PerformanceProvider | None = None,
        user_id: str | None = None,
    ) -> DynamicRules:
        """Build generic adaptive rules from blueprint context.

        Args:
            blueprint: Runtime blueprint context.
            performance_provider: Optional feedback provider.
            user_id: Optional user identifier.

        Returns:
            Baseline dynamic rule dictionary.
        """

        del blueprint
        del performance_provider
        del user_id
        return {
            "generation_rules": [],
            "validation_rules": [],
            "retrieval_query_fragment": "",
            "prompt_style": "",
            "focus_weak_topics": False,
            "avoid_strong_topics": False,
        }
