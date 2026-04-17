"""Prompt builder for question quality validation."""

from __future__ import annotations

from src.models.domain import Question, SubjectType
from src.prompts import PromptPayload, build_rule_block

_STRICT_JSON_TOP_RULE = (
    "IMPORTANT: You must ONLY return valid JSON. No explanations, no text outside JSON."
)
_NO_MARKDOWN_RULE = "Do not add markdown. Do not add ```json. Do not add commentary."
_STRICT_OUTPUT_FORMAT = (
    "Return EXACTLY this JSON structure:\n"
    "{\n"
    '  "is_valid": true,\n'
    '  "reasoning": "tek bir string açıklama",\n'
    '  "suggested_fixes": ["..."],\n'
    '  "confidence_score": 0.85\n'
    "}"
)


def _normalize_rules(rules: list[str] | None) -> list[str]:
    """Normalize optional rule list by stripping blanks.

    Args:
        rules: Optional rule list.

    Returns:
        Sanitized non-empty rules.
    """

    if not rules:
        return []
    return [rule.strip() for rule in rules if rule.strip()]


def _build_system_instruction(base_instruction: str, prompt_style: str | None) -> str:
    """Build system instruction with optional style guidance.

    Args:
        base_instruction: Base system instruction text.
        prompt_style: Optional subject-driven style guidance.

    Returns:
        Final system instruction.
    """

    _SYSTEM_JSON_SUFFIX = (
        "\n\nCRITICAL: You MUST return valid JSON only. "
        "Do not include explanations, markdown, or text outside JSON. "
        "Do not wrap your answer in ```json blocks."
    )

    style = (prompt_style or "").strip()
    base = base_instruction
    if style:
        base = f"{base} Üslup: {style}"
    return base + _SYSTEM_JSON_SUFFIX


def build_validator_prompt(
    question: Question,
    subject: SubjectType,
    subject_validation_rules: list[str] | None = None,
    prompt_style: str | None = None,
) -> PromptPayload:
    """Build prompts for `ValidationResult` generation.

    Args:
        question: Generated question instance to validate.
        subject: Subject domain used to contextualize validation behavior.
        subject_validation_rules: Subject-driven validation rules.
        prompt_style: Subject-driven style guidance.

    Returns:
        Prompt payload for structured critic evaluation.
    """

    base_system_instruction = (
        "Sen acımasız ve zeki bir akademik denetim asistanısın. "
        "Görevin, verilen soruyu bir öğrenci gibi çözmeye çalışıp teknik ve mantıksal "
        "tutarlılığı denetlemektir."
    )
    system_instruction = _build_system_instruction(
        base_instruction=base_system_instruction,
        prompt_style=prompt_style,
    )

    rules = [
        "Soru çözülemezse is_valid=False üret.",
        "Red herring yapısı soruyu bozuyorsa is_valid=False üret.",
        "reasoning alanı ZORUNLU ve tek bir string olmalı; list/dict üretme.",
        "suggested_fixes alanı string listesi olmalı; object listesi üretme.",
        "confidence_score alanını 0.0 ile 1.0 arasında üret.",
        "Yüksek teknik tutarlılıkta confidence_score yüksek, belirsizlikte düşük olmalı.",
        "validation_result, validity_reasons, technical_consistency, comments gibi nested alanlar üretme.",
        *_normalize_rules(subject_validation_rules),
        _NO_MARKDOWN_RULE,
    ]

    prompt = (
        f"{_STRICT_JSON_TOP_RULE}\n\n"
        "Görev: Aşağıdaki soruyu kalite kontrolünden geçir.\n\n"
        f"exam_subject: {subject.value}\n\n"
        "Kurallar:\n"
        f"{build_rule_block(rules)}\n\n"
        "question_json:\n"
        f"{question.model_dump_json(indent=2)}\n\n"
        f"{_STRICT_OUTPUT_FORMAT}"
    )

    return PromptPayload(system_instruction=system_instruction, prompt=prompt)
