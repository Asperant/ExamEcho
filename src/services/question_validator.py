"""Question validation service that acts as a critic agent."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field

from src.core.llm_interface import BaseLLMProvider
from src.dto import ValidationResultDTO
from src.models.domain import Question, QuestionType, SubjectType
from src.orchestration import LLMOrchestrator
from src.prompts.validator_prompt import build_validator_prompt
from src.subjects import DynamicRules
from src.subjects.registry import get_subject_strategy

LOGGER = logging.getLogger(__name__)
_REASONING_PRIORITY_KEYS: tuple[str, ...] = ("valid_reason", "text", "description")
_NESTED_REASONING_KEYS: tuple[str, ...] = ("reasoning", "comments", "valid_reason")
_NESTED_CONFIDENCE_KEYS: tuple[str, ...] = ("confidence_score", "confidence", "score")
_NESTED_FIX_KEYS: tuple[str, ...] = ("suggested_fixes", "fixes")
_SUGGESTED_FIX_OBJECT_KEYS: tuple[str, ...] = ("description", "text", "fixes_description")
_TOKEN_RE = re.compile(r"[A-Za-z0-9ÇĞİÖŞÜçğıöşü]+")
_PLACEHOLDER_PATTERNS: tuple[str, ...] = (
    "lorem ipsum",
    "placeholder",
    "todo",
    "tbd",
    "n/a",
    "örnek soru",
    "example question",
    "xxx",
    "???",
)
_LOW_INFORMATION_STEM_PATTERNS: tuple[str, ...] = (
    "which of the following",
    "aşağıdakilerden hangisi",
    "hangisi doğrudur",
    "hangisi yanlıştır",
    "what is the correct answer",
)
_GENERIC_SOLUTION_STEP_PATTERNS: tuple[str, ...] = (
    "doğru cevabı seç",
    "choose the correct",
    "select the correct",
    "identify the correct",
    "soruyu çöz",
)
_TRIVIAL_DISTRACTOR_PATTERNS: tuple[str, ...] = (
    "all of the above",
    "none of the above",
    "both a and b",
    "hepsi",
    "hiçbiri",
    "none",
    "all",
    "a",
    "b",
    "c",
    "d",
)
_STOPWORD_TOKENS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "or",
        "for",
        "with",
        "that",
        "this",
        "which",
        "what",
        "is",
        "are",
        "to",
        "of",
        "in",
        "on",
        "bir",
        "ve",
        "ile",
        "için",
        "olan",
        "olarak",
        "hangi",
        "hangisi",
        "nedir",
        "doğru",
        "yanlış",
        "seçenek",
        "soru",
    }
)

# --- Weighted penalty scoring constants ---
_HARD_FAIL_PENALTY: float = 10.0
_SOFT_PENALTY_REJECTION_THRESHOLD: float = 1.60

# Broad SE topic aliases: when a declared topic matches one of these keys,
# the associated token sets are considered topic-relevant for consistency checks.
_BROAD_TOPIC_ALIAS_TOKENS: dict[str, frozenset[str]] = {
    "software design principles": frozenset({
        "design", "pattern", "patterns", "solid", "principle", "principles",
        "singleton", "factory", "observer", "strategy", "decorator",
        "abstraction", "encapsulation", "inheritance", "polymorphism",
        "coupling", "cohesion", "modularity", "dependency", "inversion",
        "interface", "segregation", "responsibility", "open", "closed",
        "liskov", "substitution", "dry", "kiss", "yagni", "mvc", "mvvm",
        "adapter", "facade", "proxy", "composite", "builder", "prototype",
        "template", "method", "state", "command", "mediator", "iterator",
        "clean", "code", "architecture", "refactoring", "smell",
    }),
    "software engineering fundamentals": frozenset({
        "software", "engineering", "sdlc", "lifecycle", "agile", "scrum",
        "waterfall", "spiral", "kanban", "devops", "cicd", "deployment",
        "version", "control", "git", "repository", "documentation",
        "maintenance", "quality", "assurance", "process", "methodology",
        "requirement", "specification", "stakeholder", "iteration",
        "increment", "prototype", "model", "development", "team",
        "project", "management", "risk", "planning", "estimation",
    }),
    "testing": frozenset({
        "test", "testing", "unit", "integration", "system", "acceptance",
        "regression", "smoke", "coverage", "assertion", "mock", "stub",
        "spy", "tdd", "bdd", "whitebox", "blackbox", "boundary",
        "equivalence", "partition", "mutation", "performance", "load",
        "stress", "selenium", "pytest", "junit", "testcase", "fixture",
        "bug", "defect", "debug", "debugging", "qa", "verification",
        "validation",
    }),
    "requirements analysis": frozenset({
        "requirement", "requirements", "analysis", "functional",
        "nonfunctional", "specification", "stakeholder", "usecase",
        "user", "story", "scenario", "priority", "traceability",
        "elicitation", "gathering", "interview", "survey", "prototype",
        "feasibility", "scope", "constraint", "assumption", "srs",
    }),
    "uml": frozenset({
        "uml", "diagram", "class", "sequence", "usecase", "activity",
        "state", "component", "deployment", "object", "collaboration",
        "interaction", "association", "aggregation", "composition",
        "generalization", "dependency", "multiplicity", "notation",
        "actor", "lifeline", "message", "transition", "guard",
    }),
}


class ValidationResult(BaseModel):
    """Structured validation output for a generated question.

    Attributes:
        is_valid: Whether the question is technically solvable and coherent.
        reasoning: Detailed explanation of the validation decision.
        suggested_fixes: Optional list of concrete correction suggestions.
        confidence_score: Validator confidence score in range [0, 1].
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    is_valid: bool
    reasoning: str = Field(..., min_length=1)
    suggested_fixes: list[str] = Field(
        default_factory=list,
        description="Optional actionable improvements for invalid questions.",
    )
    confidence_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Validator confidence score in [0, 1].",
    )
    validator_failed: bool = Field(
        default=False,
        description="Whether the LLM payload failed strict interpretation mapping.",
    )
    validator_unverified: bool = Field(
        default=False,
        description="Whether this question bypassed criticism via a strict fallback pass.",
    )


class QuestionValidator:
    """Critic agent that evaluates generated exam questions."""

    def __init__(self, llm_provider: BaseLLMProvider) -> None:
        """Initialize service dependencies.

        Args:
            llm_provider: Provider implementing structured output generation.
        """

        self._orchestrator = LLMOrchestrator(llm_provider=llm_provider, max_retries=2)

    async def evaluate_question(
        self,
        question: Question,
        subject: SubjectType = SubjectType.GENERAL,
        dynamic_rules: DynamicRules | None = None,
    ) -> ValidationResult:
        """Evaluate a single question for solvability and logical correctness.

        Args:
            question: Generated question to evaluate.
            subject: Subject domain used for subject-aware critic behavior.
            dynamic_rules: Optional context-adaptive dynamic rule dictionary.

        Returns:
            A structured `ValidationResult` produced by the critic agent.
        """

        if self._evaluate_rule_based_strong_pass(question):
            LOGGER.info("Question bypassed LLM validator via strong deterministic pass. topic='%s'", question.topic)
            return ValidationResult(
                is_valid=True,
                reasoning="Bypassed LLM validator via strong deterministic structural pass.",
                confidence_score=1.0,
                validator_unverified=True
            )

        deterministic_rejection = self._evaluate_rule_based_test_sanity(question=question)
        if deterministic_rejection is not None:
            LOGGER.warning(
                "Rule-based TEST sanity filter rejected question. topic='%s' reasons=%s",
                question.topic,
                deterministic_rejection.suggested_fixes,
            )
            return deterministic_rejection

        strategy = get_subject_strategy(subject)
        validation_rules = strategy.build_validation_rules() + self._dynamic_rule_list(
            dynamic_rules=dynamic_rules,
            key="validation_rules",
        )
        dynamic_prompt_style = self._dynamic_rule_text(dynamic_rules=dynamic_rules, key="prompt_style")
        prompt_style = dynamic_prompt_style or strategy.build_prompt_style()
        prompt_payload = build_validator_prompt(
            question=question,
            subject=subject,
            subject_validation_rules=validation_rules,
            prompt_style=prompt_style,
        )

        try:
            tolerant_result = await self._orchestrator.call(
                prompt=prompt_payload.prompt,
                system_instruction=prompt_payload.system_instruction,
                response_model=ValidationResultDTO,
                fallback_model=None,
            )
            return self._normalize_validation_result(tolerant_result)
        except (ValueError, RuntimeError) as exc:
            LOGGER.warning("LLM Validator parse failure intercepted: %s", exc)
            return ValidationResult(
                is_valid=False,
                reasoning=f"LLM Validator runtime/parse failure: {exc}",
                confidence_score=0.0,
                validator_failed=True,
                validator_unverified=True,
            )

    def _normalize_validation_result(self, dto: ValidationResultDTO) -> ValidationResult:
        """Normalize tolerant validator DTO into strict `ValidationResult`.

        Args:
            dto: Tolerant validation result DTO parsed from local LLM output.

        Returns:
            Strict `ValidationResult` instance.

        Raises:
            ValueError: If reasoning cannot be normalized to a non-empty string.
        """

        used_nested_validation_result = False
        used_reasoning_list_join = False
        used_reasoning_dict_extraction = False
        used_suggested_fix_object_flattening = False

        nested_payload = dto.validation_result if isinstance(dto.validation_result, dict) else None

        is_valid = self._normalize_bool(dto.is_valid)
        if is_valid is None and nested_payload is not None:
            nested_is_valid = self._normalize_bool(nested_payload.get("is_valid"))
            if nested_is_valid is None:
                nested_is_valid = self._normalize_bool(nested_payload.get("valid"))
            if nested_is_valid is not None:
                is_valid = nested_is_valid
                used_nested_validation_result = True
        if is_valid is None:
            is_valid = False

        reasoning, list_join_flag, dict_extract_flag = self._normalize_reasoning_value(dto.reasoning)
        used_reasoning_list_join = used_reasoning_list_join or list_join_flag
        used_reasoning_dict_extraction = used_reasoning_dict_extraction or dict_extract_flag

        if reasoning is None and nested_payload is not None:
            nested_reasoning, nested_list_join, nested_dict_extract = self._extract_reasoning_from_nested(
                nested_payload
            )
            if nested_reasoning is not None:
                reasoning = nested_reasoning
                used_nested_validation_result = True
                used_reasoning_list_join = used_reasoning_list_join or nested_list_join
                used_reasoning_dict_extraction = used_reasoning_dict_extraction or nested_dict_extract

        if reasoning is None:
            validity_reasoning, validity_dict_extract = self._reasoning_from_validity_reasons(dto.validity_reasons)
            if validity_reasoning is not None:
                reasoning = validity_reasoning
                used_reasoning_dict_extraction = used_reasoning_dict_extraction or validity_dict_extract

        if reasoning is None and dto.technical_consistency:
            technical_parts = [item.strip() for item in dto.technical_consistency if item.strip()]
            if technical_parts:
                reasoning = " ".join(technical_parts)
                used_reasoning_list_join = True

        if reasoning is None or not reasoning.strip():
            raise ValueError("Validation reasoning could not be normalized into a non-empty string.")

        suggested_fixes, flatten_flag = self._normalize_suggested_fixes(dto.suggested_fixes)
        used_suggested_fix_object_flattening = used_suggested_fix_object_flattening or flatten_flag
        if not suggested_fixes and nested_payload is not None:
            nested_fixes, nested_flatten_flag = self._extract_suggested_fixes_from_nested(nested_payload)
            if nested_fixes:
                suggested_fixes = nested_fixes
                used_suggested_fix_object_flattening = (
                    used_suggested_fix_object_flattening or nested_flatten_flag
                )
                used_nested_validation_result = True

        confidence_score = self._normalize_confidence_score(dto.confidence_score)
        if confidence_score is None and nested_payload is not None:
            confidence_score = self._extract_confidence_score_from_nested(nested_payload)
            if confidence_score is not None:
                used_nested_validation_result = True
        if confidence_score is None:
            confidence_score = 0.0
        confidence_score = min(max(confidence_score, 0.0), 1.0)

        validator_field_normalization_applied = any(
            [
                used_nested_validation_result,
                used_reasoning_list_join,
                used_reasoning_dict_extraction,
                used_suggested_fix_object_flattening,
            ]
        )
        LOGGER.info(
            (
                "Validator field normalization status: validator_field_normalization_applied=%s "
                "used_nested_validation_result=%s used_reasoning_list_join=%s "
                "used_reasoning_dict_extraction=%s used_suggested_fix_object_flattening=%s"
            ),
            validator_field_normalization_applied,
            used_nested_validation_result,
            used_reasoning_list_join,
            used_reasoning_dict_extraction,
            used_suggested_fix_object_flattening,
        )

        return ValidationResult(
            is_valid=is_valid,
            reasoning=reasoning.strip(),
            suggested_fixes=suggested_fixes,
            confidence_score=confidence_score,
        )

    def _evaluate_rule_based_strong_pass(self, question: Question) -> bool:
        """Evaluate if the question is deterministically strong enough to bypass validation."""
        if question.question_type != QuestionType.TEST:
            return False

        if not question.choices or len(question.choices) < 3:
            return False

        stem_len = len(question.question_text.strip())
        if stem_len < 50:
            return False
            
        has_code_block = "```" in question.question_text
        if not has_code_block and stem_len < 100:
            return False
            
        rejection = self._evaluate_rule_based_test_sanity(question)
        if rejection is not None:
            return False
            
        return True

    def _evaluate_rule_based_test_sanity(self, question: Question) -> ValidationResult | None:
        """Apply deterministic lightweight sanity checks for TEST questions.

        Uses a two-tier approach:
        - **Hard-fail checks** (structural): instant rejection regardless of score.
        - **Soft-penalty checks** (heuristic): accumulate weighted penalties;
          rejection occurs only when total penalty >= threshold.
        """

        if question.question_type != QuestionType.TEST:
            return None

        choices = question.choices or []
        normalized_choices = [self._normalize_text(choice) for choice in choices]
        normalized_answer = self._normalize_text(question.correct_answer)

        # --- Hard-fail structural checks (instant kill) ---
        hard_fail_reasons: list[str] = []

        if normalized_answer not in normalized_choices:
            hard_fail_reasons.append(
                "Correct answer must be one of the provided choices (exact normalized match)."
            )

        if len(normalized_choices) != len(set(normalized_choices)):
            hard_fail_reasons.append(
                "Choices must be unique; duplicated or near-duplicated options were detected."
            )

        placeholder_reasons = self._check_placeholder_and_low_information_patterns(
            question_text=question.question_text,
            choices=choices,
            correct_answer=question.correct_answer,
            solution_steps=question.solution_steps,
        )
        hard_fail_reasons.extend(placeholder_reasons)

        if hard_fail_reasons:
            deduplicated = list(dict.fromkeys(r.strip() for r in hard_fail_reasons if r.strip()))
            return ValidationResult(
                is_valid=False,
                reasoning="Rule-based TEST sanity filter HARD-FAIL: " + " ".join(deduplicated),
                suggested_fixes=deduplicated,
                confidence_score=1.0,
            )

        # --- Soft-penalty heuristic checks (accumulate score) ---
        soft_penalties: list[tuple[float, str]] = []

        for reason in self._check_minimum_stem_quality(question.question_text):
            soft_penalties.append((0.4, reason))

        for reason in self._check_minimum_solution_steps_quality(question.solution_steps):
            soft_penalties.append((0.3, reason))

        topic_warnings = self._check_topic_consistency_heuristics(
            topic=question.topic,
            question_text=question.question_text,
            choices=choices,
            correct_answer=question.correct_answer,
            solution_steps=question.solution_steps,
        )
        for reason in topic_warnings:
            soft_penalties.append((0.35, reason))

        answer_warnings = self._check_answer_support_heuristics(
            topic=question.topic,
            question_text=question.question_text,
            choices=choices,
            correct_answer=question.correct_answer,
        )
        for reason in answer_warnings:
            soft_penalties.append((0.35, reason))

        trivial_reasons = self._check_trivial_distractors(
            choices=choices,
            correct_answer=question.correct_answer,
        )
        for reason in trivial_reasons:
            soft_penalties.append((0.6, reason))

        if not soft_penalties:
            return None

        total_penalty = sum(weight for weight, _ in soft_penalties)
        penalty_reasons = [reason for _, reason in soft_penalties]
        deduplicated_reasons = list(dict.fromkeys(r.strip() for r in penalty_reasons if r.strip()))

        if total_penalty >= _SOFT_PENALTY_REJECTION_THRESHOLD:
            LOGGER.info(
                "Rule-based soft-penalty rejection: total_penalty=%.2f threshold=%.2f reasons=%s",
                total_penalty,
                _SOFT_PENALTY_REJECTION_THRESHOLD,
                deduplicated_reasons,
            )
            return ValidationResult(
                is_valid=False,
                reasoning=(
                    f"Rule-based TEST sanity filter rejected (penalty={total_penalty:.2f}): "
                    + " ".join(deduplicated_reasons)
                ),
                suggested_fixes=deduplicated_reasons,
                confidence_score=max(0.0, 1.0 - total_penalty),
            )

        # Below threshold: log warnings but do not reject.
        LOGGER.info(
            "Rule-based soft-penalty BELOW threshold (pass): total_penalty=%.2f threshold=%.2f warnings=%s",
            total_penalty,
            _SOFT_PENALTY_REJECTION_THRESHOLD,
            deduplicated_reasons,
        )
        return None

    def _check_minimum_stem_quality(self, question_text: str) -> list[str]:
        """Validate minimum information quality in question stem."""

        reasons: list[str] = []
        normalized_stem = self._normalize_text(question_text)
        stem_token_list = self._content_token_list(question_text)
        stem_tokens = set(stem_token_list)

        if len(normalized_stem) < 35 or len(stem_tokens) < 5:
            reasons.append(
                "Question stem is too short or too generic; include concrete academic context."
            )

        unique_ratio = self._unique_token_ratio(stem_token_list)
        if stem_token_list and unique_ratio < 0.55:
            reasons.append(
                "Question stem has low lexical variety; rephrase to reduce ambiguity and repetition."
            )

        if (
            any(pattern in normalized_stem for pattern in _LOW_INFORMATION_STEM_PATTERNS)
            and len(stem_tokens) < 9
        ):
            reasons.append(
                "Question stem is low-information/ambiguous; state a specific concept or scenario."
            )

        return reasons

    def _check_minimum_solution_steps_quality(self, solution_steps: list[str]) -> list[str]:
        """Validate minimum instructional quality in solution steps."""

        reasons: list[str] = []
        if not solution_steps:
            return ["Solution steps are missing; add concise reasoning for why the answer is correct."]

        cleaned_steps = [" ".join(step.strip().split()) for step in solution_steps if step.strip()]
        if not cleaned_steps:
            return ["Solution steps are empty; provide meaningful explanation steps."]

        total_length = sum(len(step) for step in cleaned_steps)
        if total_length < 35:
            reasons.append(
                "Solution steps are too brief; include concept-level justification."
            )

        if all(
            any(pattern in self._normalize_text(step) for pattern in _GENERIC_SOLUTION_STEP_PATTERNS)
            for step in cleaned_steps
        ):
            reasons.append(
                "Solution steps are generic and non-explanatory; add domain-specific rationale."
            )

        return reasons

    def _check_topic_consistency_heuristics(
        self,
        topic: str,
        question_text: str,
        choices: list[str],
        correct_answer: str,
        solution_steps: list[str],
    ) -> list[str]:
        """Detect obvious topic/answer mismatches using lexical overlap heuristics.

        Broad SE topics (design patterns, testing, etc.) get expanded alias
        token sets so that legitimate subtopics are not falsely flagged.
        """

        topic_norm = self._normalize_text(topic)
        topic_tokens = self._content_tokens(topic)
        joined_content = " ".join([question_text, *choices, correct_answer, *solution_steps])
        content_norm = self._normalize_text(joined_content)
        content_tokens = self._content_tokens(joined_content)

        if not topic_norm:
            return []
        # Direct substring match.
        if topic_norm in content_norm:
            return []
        # Direct token overlap.
        if topic_tokens and (topic_tokens & content_tokens):
            return []

        # Check broad SE topic alias tokens.
        for alias_key, alias_tokens in _BROAD_TOPIC_ALIAS_TOKENS.items():
            if alias_key in topic_norm or topic_norm in alias_key:
                if alias_tokens & content_tokens:
                    return []

        return ["Topic consistency heuristic failed; stem/options/answer do not align with the declared topic."]

    def _check_answer_support_heuristics(
        self,
        topic: str,
        question_text: str,
        choices: list[str],
        correct_answer: str,
    ) -> list[str]:
        """Check whether correct answer appears semantically grounded in the stem.

        For broad SE topics, the answer often names a specific technique/pattern
        that may not literally appear in the stem. We check alias token overlap
        before flagging.
        """

        reasons: list[str] = []
        answer_tokens = self._content_tokens(correct_answer)
        stem_tokens = self._content_tokens(question_text)
        topic_tokens = self._content_tokens(topic)
        all_choice_tokens = self._content_tokens(" ".join(choices))

        if not answer_tokens:
            reasons.append("Correct answer is low-information; provide a specific academic option.")
            return reasons

        answer_in_stem = bool(answer_tokens & stem_tokens)
        topic_in_stem = bool(topic_tokens & stem_tokens) if topic_tokens else False
        answer_in_choices = bool(answer_tokens & all_choice_tokens)

        if answer_in_stem or (topic_in_stem and answer_in_choices):
            return []

        # Check if answer tokens match any broad SE alias token set.
        topic_norm = self._normalize_text(topic)
        for alias_key, alias_tokens in _BROAD_TOPIC_ALIAS_TOKENS.items():
            if alias_key in topic_norm or topic_norm in alias_key:
                if answer_tokens & alias_tokens:
                    return []

        # Check if stem is long enough that answer not literally needing to appear is acceptable.
        if len(stem_tokens) >= 12 and answer_in_choices:
            return []

        reasons.append(
            "Correct answer is weakly supported by the stem; clarify the discriminating concept in question text."
        )
        return reasons

    def _check_trivial_distractors(self, choices: list[str], correct_answer: str) -> list[str]:
        """Reject TEST items with obviously trivial distractors."""

        if len(choices) < 3:
            return []

        normalized_correct = self._normalize_text(correct_answer)
        distractors = [choice for choice in choices if self._normalize_text(choice) != normalized_correct]
        if not distractors:
            return []

        trivial_count = 0
        for distractor in distractors:
            normalized = self._normalize_text(distractor)
            if len(normalized) <= 1:
                trivial_count += 1
                continue
            if normalized in _TRIVIAL_DISTRACTOR_PATTERNS:
                trivial_count += 1

        if trivial_count >= max(1, len(distractors) // 2):
            return ["Distractors are trivial/implausible; provide academically plausible alternatives."]
        return []

    def _check_placeholder_and_low_information_patterns(
        self,
        question_text: str,
        choices: list[str],
        correct_answer: str,
        solution_steps: list[str],
    ) -> list[str]:
        """Detect placeholders or low-information artifacts in question payload."""

        combined = " ".join([question_text, *choices, correct_answer, *solution_steps])
        normalized = self._normalize_text(combined)
        matched_patterns = [pattern for pattern in _PLACEHOLDER_PATTERNS if pattern in normalized]
        if not matched_patterns:
            return []
        return [
            "Placeholder/low-information markers detected: "
            + ", ".join(sorted(set(matched_patterns)))
            + "."
        ]

    @staticmethod
    def _normalize_text(value: str) -> str:
        """Normalize text for deterministic lexical checks."""

        lowered = value.strip().lower()
        collapsed = re.sub(r"\s+", " ", lowered)
        return re.sub(r"[^a-z0-9çğıöşü\s]", "", collapsed)

    @staticmethod
    def _content_tokens(value: str) -> set[str]:
        """Extract normalized content tokens excluding common stopwords."""

        return set(QuestionValidator._content_token_list(value))

    @staticmethod
    def _content_token_list(value: str) -> list[str]:
        """Extract normalized content token list excluding common stopwords."""

        tokens = [token.lower() for token in _TOKEN_RE.findall(value)]
        return [token for token in tokens if len(token) > 1 and token not in _STOPWORD_TOKENS]

    @staticmethod
    def _unique_token_ratio(tokens: list[str]) -> float:
        """Return unique-token ratio for lexical-variety checks."""

        token_count = len(tokens)
        if token_count <= 0:
            return 0.0
        return len(set(tokens)) / float(token_count)

    @staticmethod
    def _dynamic_rule_list(dynamic_rules: DynamicRules | None, key: str) -> list[str]:
        """Extract list-type dynamic rule entry.

        Args:
            dynamic_rules: Optional dynamic rule dictionary.
            key: Target dictionary key.

        Returns:
            Normalized list of rules.
        """

        if dynamic_rules is None:
            return []
        raw_value = dynamic_rules.get(key)
        if not isinstance(raw_value, list):
            return []

        normalized: list[str] = []
        for item in raw_value:
            if isinstance(item, str) and item.strip():
                normalized.append(item.strip())
        return normalized

    @staticmethod
    def _dynamic_rule_text(dynamic_rules: DynamicRules | None, key: str) -> str:
        """Extract string-type dynamic rule entry.

        Args:
            dynamic_rules: Optional dynamic rule dictionary.
            key: Target dictionary key.

        Returns:
            Normalized text value or empty string.
        """

        if dynamic_rules is None:
            return ""
        raw_value = dynamic_rules.get(key)
        if isinstance(raw_value, str):
            return raw_value.strip()
        return ""

    @staticmethod
    def _normalize_bool(value: object) -> bool | None:
        """Normalize bool-like payloads.

        Args:
            value: Candidate value.

        Returns:
            Normalized boolean value or `None` when conversion is not possible.
        """

        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"true", "1", "yes", "valid"}:
                return True
            if lowered in {"false", "0", "no", "invalid"}:
                return False
            return None
        if isinstance(value, int):
            if value == 1:
                return True
            if value == 0:
                return False
        return None

    @staticmethod
    def _normalize_confidence_score(value: object) -> float | None:
        """Normalize confidence payload into float.

        Args:
            value: Candidate value.

        Returns:
            Float value or `None` when conversion is not possible.
        """

        if isinstance(value, float):
            return value
        if isinstance(value, int):
            return float(value)
        if isinstance(value, str) and value.strip():
            try:
                return float(value.strip())
            except ValueError:
                return None
        return None

    def _extract_confidence_score_from_nested(self, nested_payload: dict[str, object]) -> float | None:
        """Extract confidence score from nested validation payload.

        Args:
            nested_payload: Nested validation payload.

        Returns:
            Normalized confidence score when available.
        """

        for key in _NESTED_CONFIDENCE_KEYS:
            if key in nested_payload:
                score = self._normalize_confidence_score(nested_payload.get(key))
                if score is not None:
                    return score
        return None

    def _normalize_reasoning_value(
        self,
        reasoning: str | list[str] | dict[str, object] | None,
    ) -> tuple[str | None, bool, bool]:
        """Normalize reasoning payload into one non-empty string.

        Args:
            reasoning: Candidate reasoning payload.

        Returns:
            Tuple of normalized reasoning, list-join flag, dict-extraction flag.
        """

        if isinstance(reasoning, str):
            normalized = reasoning.strip()
            return (normalized if normalized else None), False, False

        if isinstance(reasoning, list):
            joined = [item.strip() for item in reasoning if isinstance(item, str) and item.strip()]
            if not joined:
                return None, False, False
            return " ".join(joined), True, False

        if isinstance(reasoning, Mapping):
            extracted = self._extract_text_from_mapping(reasoning, _REASONING_PRIORITY_KEYS)
            if extracted is not None:
                return extracted, False, True
            return "Validator reasoning object did not include expected text fields.", False, True

        return None, False, False

    def _extract_reasoning_from_nested(self, nested_payload: dict[str, object]) -> tuple[str | None, bool, bool]:
        """Extract reasoning from nested `validation_result` payload.

        Args:
            nested_payload: Nested validation payload.

        Returns:
            Tuple of reasoning text, list-join flag, dict-extraction flag.
        """

        for key in _NESTED_REASONING_KEYS:
            if key not in nested_payload:
                continue
            candidate = self._coerce_reasoning_candidate(nested_payload.get(key))
            normalized, list_join, dict_extract = self._normalize_reasoning_value(candidate)
            if normalized is not None:
                return normalized, list_join, dict_extract
        return None, False, False

    @staticmethod
    def _coerce_reasoning_candidate(value: object) -> str | list[str] | dict[str, object] | None:
        """Coerce unknown object into supported reasoning candidate type.

        Args:
            value: Candidate object.

        Returns:
            Supported reasoning type or `None`.
        """

        if isinstance(value, str):
            return value
        if isinstance(value, list):
            extracted_items = [item.strip() for item in value if isinstance(item, str) and item.strip()]
            return extracted_items if extracted_items else None
        if isinstance(value, Mapping):
            return {str(key): item for key, item in value.items()}
        return None

    def _normalize_suggested_fixes(
        self,
        suggested_fixes: list[str] | list[dict[str, object]] | None,
    ) -> tuple[list[str], bool]:
        """Normalize suggested fixes payload into string list.

        Args:
            suggested_fixes: Candidate suggested fixes payload.

        Returns:
            Tuple of normalized fixes and object-flattening flag.
        """

        if suggested_fixes is None:
            return [], False

        normalized_fixes: list[str] = []
        used_object_flattening = False
        for item in suggested_fixes:
            if isinstance(item, str):
                stripped = item.strip()
                if stripped:
                    normalized_fixes.append(stripped)
                continue
            if isinstance(item, Mapping):
                extracted = self._extract_text_from_mapping(item, _SUGGESTED_FIX_OBJECT_KEYS)
                if extracted is not None:
                    normalized_fixes.append(extracted)
                    used_object_flattening = True
        return normalized_fixes, used_object_flattening

    def _extract_suggested_fixes_from_nested(self, nested_payload: dict[str, object]) -> tuple[list[str], bool]:
        """Extract suggested fixes from nested payload.

        Args:
            nested_payload: Nested validation payload.

        Returns:
            Tuple of suggested fixes and object-flattening flag.
        """

        for key in _NESTED_FIX_KEYS:
            if key not in nested_payload:
                continue
            nested_value = nested_payload.get(key)
            if isinstance(nested_value, list):
                normalized_fixes: list[str] = []
                used_object_flattening = False
                for item in nested_value:
                    if isinstance(item, str):
                        stripped = item.strip()
                        if stripped:
                            normalized_fixes.append(stripped)
                    elif isinstance(item, Mapping):
                        extracted = self._extract_text_from_mapping(item, _SUGGESTED_FIX_OBJECT_KEYS)
                        if extracted is not None:
                            normalized_fixes.append(extracted)
                            used_object_flattening = True
                if normalized_fixes:
                    return normalized_fixes, used_object_flattening
        return [], False

    def _reasoning_from_validity_reasons(
        self,
        validity_reasons: list[dict[str, object]] | list[str] | None,
    ) -> tuple[str | None, bool]:
        """Build reasoning text from `validity_reasons` payload.

        Args:
            validity_reasons: Candidate validity reasons payload.

        Returns:
            Tuple of reasoning text and dict-extraction flag.
        """

        if validity_reasons is None:
            return None, False

        if all(isinstance(item, str) for item in validity_reasons):
            parts = [item.strip() for item in validity_reasons if isinstance(item, str) and item.strip()]
            return (" ".join(parts), False) if parts else (None, False)

        extracted_parts: list[str] = []
        used_dict_extraction = False
        for item in validity_reasons:
            if isinstance(item, Mapping):
                extracted = self._extract_text_from_mapping(item, _REASONING_PRIORITY_KEYS)
                if extracted is not None:
                    extracted_parts.append(extracted)
                    used_dict_extraction = True
            elif isinstance(item, str):
                stripped = item.strip()
                if stripped:
                    extracted_parts.append(stripped)
        if not extracted_parts:
            return None, used_dict_extraction
        return " ".join(extracted_parts), used_dict_extraction

    @staticmethod
    def _extract_text_from_mapping(mapping_obj: Mapping[object, object], keys: tuple[str, ...]) -> str | None:
        """Extract first non-empty text value from mapping by key priority.

        Args:
            mapping_obj: Source mapping object.
            keys: Ordered priority keys.

        Returns:
            Extracted text or `None`.
        """

        for key in keys:
            raw_value = mapping_obj.get(key)
            if isinstance(raw_value, str):
                normalized = raw_value.strip()
                if normalized:
                    return normalized
        return None
