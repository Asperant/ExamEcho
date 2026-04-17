"""Subject strategy implementation for mathematics-oriented exams."""

from __future__ import annotations

from src.models.domain import ExamBlueprint, TopicWeight
from src.subjects.base_strategy import BaseSubjectStrategy, DynamicRules, PerformanceProvider

_CALCULATION_KEYWORDS: tuple[str, ...] = (
    "calculus",
    "integral",
    "derivative",
    "equation",
    "matrix",
    "probability",
    "trigonometry",
    "numerical",
    "hesap",
    "işlem",
    "aritmetik",
    "lineer cebir",
)
_THEORY_KEYWORDS: tuple[str, ...] = (
    "theorem",
    "proof",
    "axiom",
    "definition",
    "concept",
    "ispat",
    "teorem",
    "tanım",
    "teori",
)


class MathematicsSubjectStrategy(BaseSubjectStrategy):
    """Strategy that emphasizes step-by-step reasoning and arithmetic correctness."""

    def build_generation_rules(self) -> list[str]:
        """Build mathematics-focused generation rules.

        Returns:
            Mathematics-specific prompt rules.
        """

        return [
            "İşlem doğruluğunu ölçen, sonucu açıkça doğrulanabilir sorular üret.",
            "Red herring kullanımını minimumda tut; yalnızca pedagojik değer taşıyorsa ekle.",
        ]

    def build_validation_rules(self) -> list[str]:
        """Build mathematics-focused validation rules.

        Returns:
            Mathematics-specific critic rules.
        """

        return [
            "Aritmetik veya cebirsel tutarsızlık varsa is_valid=False döndür.",
            "solution_steps adımları sırayla ilerlemiyor veya atlama yapıyorsa is_valid=False döndür.",
            "Gereksiz red herring sorunun çözümünü bulanıklaştırıyorsa is_valid=False döndür.",
        ]

    def build_retrieval_query_fragment(self) -> str:
        """Build mathematics-focused retrieval query fragment.

        Returns:
            Mathematics semantic retrieval phrase.
        """

        return "mathematics ; theorem-based problem solving ; calculation accuracy ; step-by-step solutions"

    def build_prompt_style(self) -> str:
        """Build mathematics-focused prompt style.

        Returns:
            Style hint for mathematics prompts.
        """

        return "Net, adım adım ve işlem doğruluğunu merkeze alan bir üslup kullan."

    def adapt_to_context(
        self,
        blueprint: ExamBlueprint,
        performance_provider: PerformanceProvider | None = None,
        user_id: str | None = None,
    ) -> DynamicRules:
        """Adapt mathematics behavior according to weighted topic profile.

        Args:
            blueprint: Runtime blueprint with weighted topics.
            performance_provider: Optional feedback provider.
            user_id: Optional user identifier.

        Returns:
            Dynamic mathematics rules for prompt and retrieval injection.
        """

        calculation_weight = self._weighted_keyword_score(
            topic_weights=blueprint.topic_weights,
            keywords=_CALCULATION_KEYWORDS,
        )
        theory_weight = self._weighted_keyword_score(
            topic_weights=blueprint.topic_weights,
            keywords=_THEORY_KEYWORDS,
        )

        generation_rules: list[str] = []
        validation_rules: list[str] = []
        retrieval_fragments: list[str] = []
        prompt_style = ""

        if calculation_weight >= theory_weight:
            generation_rules.append("Adım adım çözüm zorunlu olacak şekilde soru üret.")
            validation_rules.append(
                "Çözüm adımları eksik, atlamalı veya hesap doğruluğu zayıfsa is_valid=False döndür."
            )
            retrieval_fragments.append("computational mathematics ; worked examples ; step-by-step solving")
            prompt_style = "Detaylı işlem adımlarını açıkça gösteren bir üslup kullan."
        else:
            generation_rules.append("Teori odaklı sorularda gerekçeli explanation zorunlu olsun.")
            validation_rules.append(
                "Teorik sorularda açıklama/gerekçe kısmı yetersizse is_valid=False döndür."
            )
            retrieval_fragments.append("mathematical theory ; theorem explanation ; conceptual reasoning")
            prompt_style = "Kavramsal açıklamayı ve mantıksal tutarlılığı öne çıkaran bir üslup kullan."

        performance_rules = self._build_performance_rules(
            blueprint=blueprint,
            performance_provider=performance_provider,
            user_id=user_id,
        )
        generation_rules.extend(performance_rules["generation_rules"])
        validation_rules.extend(performance_rules["validation_rules"])
        focus_weak_topics = bool(performance_rules["focus_weak_topics"])
        avoid_strong_topics = bool(performance_rules["avoid_strong_topics"])

        return {
            "generation_rules": generation_rules,
            "validation_rules": validation_rules,
            "retrieval_query_fragment": " ; ".join(retrieval_fragments),
            "prompt_style": prompt_style,
            "focus_weak_topics": focus_weak_topics,
            "avoid_strong_topics": avoid_strong_topics,
        }

    def _build_performance_rules(
        self,
        blueprint: ExamBlueprint,
        performance_provider: PerformanceProvider | None,
        user_id: str | None,
    ) -> dict[str, list[str] | bool]:
        """Build dynamic rules using historical performance feedback.

        Args:
            blueprint: Runtime blueprint context.
            performance_provider: Optional feedback provider.
            user_id: Optional user identifier.

        Returns:
            Dictionary containing generation and validation rule lists.
        """

        if performance_provider is None or user_id is None or not user_id.strip():
            return {
                "generation_rules": [],
                "validation_rules": [],
                "focus_weak_topics": False,
                "avoid_strong_topics": False,
            }
        topic_attempt_getter = getattr(performance_provider, "get_topic_attempt_count", None)
        if callable(topic_attempt_getter):
            candidate_topics = [
                item.topic_name.strip()
                for item in blueprint.topic_weights
                if item.topic_name.strip()
            ]
            has_history = any(topic_attempt_getter(topic, user_id) > 0 for topic in candidate_topics)
            if not has_history:
                return {
                    "generation_rules": [],
                    "validation_rules": [],
                    "focus_weak_topics": False,
                    "avoid_strong_topics": False,
                }

        primary_topic = self._top_topic_name(topic_weights=blueprint.topic_weights)
        primary_topic_success = (
            performance_provider.get_topic_performance(primary_topic, user_id) if primary_topic else 0.0
        )
        low_topic, low_topic_success = self._lowest_performance_topic(
            topic_weights=blueprint.topic_weights,
            performance_provider=performance_provider,
            user_id=user_id,
        )
        high_topic, high_topic_success = self._highest_performance_topic(
            topic_weights=blueprint.topic_weights,
            performance_provider=performance_provider,
            user_id=user_id,
        )
        weighted_difficulty_success = self._weighted_difficulty_success(
            difficulty_distribution=blueprint.difficulty_distribution,
            performance_provider=performance_provider,
            user_id=user_id,
        )

        generation_rules: list[str] = []
        validation_rules: list[str] = []

        if primary_topic and primary_topic_success < 0.6:
            generation_rules.append(
                f"Geçmiş topic başarı oranı düşük ({primary_topic}). Ara adımları açık kontrol noktalarıyla zorunlu kıl."
            )
            validation_rules.append(
                "Topic başarı oranı düşük alanlarda ara adım denetimi yoksa is_valid=False döndür."
            )

        if low_topic and high_topic and low_topic != high_topic:
            generation_rules.append(
                f"Düşük performanslı topic ({low_topic}) için daha fazla soru üret; "
                f"yüksek performanslı topic ({high_topic}) için soru sayısını azalt."
            )

        if weighted_difficulty_success < 0.6:
            generation_rules.append(
                "Geçmiş difficulty başarısı düşük. Soruları daha deterministik çözüm yolu ile tasarla."
            )
            validation_rules.append(
                "Difficulty başarısı düşük seviyelerde sonuç kontrolü doğrulanamıyorsa is_valid=False döndür."
            )

        return {
            "generation_rules": generation_rules,
            "validation_rules": validation_rules,
            "focus_weak_topics": bool(low_topic) and low_topic_success < 0.6,
            "avoid_strong_topics": bool(high_topic) and high_topic_success >= 0.75,
        }

    @staticmethod
    def _lowest_performance_topic(
        topic_weights: list[TopicWeight],
        performance_provider: PerformanceProvider,
        user_id: str,
    ) -> tuple[str, float]:
        """Return lowest-performing topic and success rate.

        Args:
            topic_weights: Blueprint topic weights.
            performance_provider: Feedback performance provider.
            user_id: User identifier.

        Returns:
            Tuple of topic name and success rate.
        """

        candidates = [item.topic_name.strip() for item in topic_weights if item.topic_name.strip()]
        if not candidates:
            return ("", 0.0)

        topic_rates = [
            (topic, performance_provider.get_topic_performance(topic, user_id))
            for topic in candidates
        ]
        return min(topic_rates, key=lambda item: item[1])

    @staticmethod
    def _highest_performance_topic(
        topic_weights: list[TopicWeight],
        performance_provider: PerformanceProvider,
        user_id: str,
    ) -> tuple[str, float]:
        """Return highest-performing topic and success rate.

        Args:
            topic_weights: Blueprint topic weights.
            performance_provider: Feedback performance provider.
            user_id: User identifier.

        Returns:
            Tuple of topic name and success rate.
        """

        candidates = [item.topic_name.strip() for item in topic_weights if item.topic_name.strip()]
        if not candidates:
            return ("", 0.0)

        topic_rates = [
            (topic, performance_provider.get_topic_performance(topic, user_id))
            for topic in candidates
        ]
        return max(topic_rates, key=lambda item: item[1])

    @staticmethod
    def _top_topic_name(topic_weights: list[TopicWeight]) -> str:
        """Return highest-weight topic name.

        Args:
            topic_weights: Blueprint topic weights.

        Returns:
            Top-weight topic name or empty string.
        """

        if not topic_weights:
            return ""
        top_item = max(topic_weights, key=lambda item: item.weight_percentage)
        return top_item.topic_name.strip()

    @staticmethod
    def _weighted_difficulty_success(
        difficulty_distribution: dict[int, int],
        performance_provider: PerformanceProvider,
        user_id: str,
    ) -> float:
        """Compute weighted success score across target difficulty distribution.

        Args:
            difficulty_distribution: Difficulty count mapping.
            performance_provider: Feedback performance provider.
            user_id: User identifier.

        Returns:
            Weighted success rate in [0, 1].
        """

        total_count = sum(difficulty_distribution.values())
        if total_count <= 0:
            return 0.0

        weighted_total = 0.0
        for level, count in difficulty_distribution.items():
            weighted_total += performance_provider.get_difficulty_performance(level, user_id) * count
        return weighted_total / total_count

    @staticmethod
    def _weighted_keyword_score(topic_weights: list[TopicWeight], keywords: tuple[str, ...]) -> float:
        """Compute keyword-matched topic-weight score.

        Args:
            topic_weights: Blueprint topic-weight entries.
            keywords: Keyword set used for matching.

        Returns:
            Sum of matched topic weights.
        """

        total = 0.0
        for item in topic_weights:
            topic_name = item.topic_name.strip().lower()
            if any(keyword in topic_name for keyword in keywords):
                total += float(item.weight_percentage)
        return total
