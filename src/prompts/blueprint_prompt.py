"""Prompt builder for exam blueprint generation."""

from __future__ import annotations

from src.models.domain import ExamFormat, SubjectType
from src.prompts import PromptPayload, build_rule_block


def build_blueprint_prompt(
    syllabus_text: str,
    requested_format: ExamFormat,
    requested_subject: SubjectType,
) -> PromptPayload:
    """Build prompts for `ExamBlueprint` generation.

    Args:
        syllabus_text: Raw syllabus or curriculum text.
        requested_format: Requested exam format.
        requested_subject: Requested exam subject domain.

    Returns:
        Prompt payload for structured blueprint generation.
    """

    system_instruction = (
        "Sen acımasız ve deneyimli bir öğretim üyesisin. "
        "Yalnızca geçerli JSON üret ve verilen şemaya tam uy."
    )

    rules = [
        "format alanı zorunlu; requested_format ile birebir aynı olmalı.",
        "subject alanı zorunlu; requested_subject ile birebir aynı olmalı.",
        "topic_weights alanı zorunlu ve LISTE olmalı, dict olamaz.",
        "topic_weights içindeki her öğe şu alanları içermeli: topic_name, weight_percentage, last_asked_year (yoksa null).",
        "topic_weights.weight_percentage toplamı tam 100 olmalı.",
        "difficulty_distribution alanı zorunlu; key'ler 1..10 aralığında integer-string olmalı (\"3\", \"5\", \"8\" gibi).",
        "difficulty_distribution içinde easy/medium/hard kullanma.",
        "difficulty_distribution içindeki her değer pozitif tam sayı olmalı (0 veya negatif olamaz).",
        "difficulty_distribution değerlerinin toplamını total_question_count ile birebir eşitle.",
        "total_question_count alanı zorunlu ve pozitif tam sayı olmalı.",
        "must_include_topics alanını zorunlu üret; yoksa boş liste ver.",
        "Sadece JSON döndür. Markdown code fence kullanma. Açıklama metni ekleme.",
    ]

    json_example = (
        "{\n"
        '  "format": "test",\n'
        '  "subject": "SOFTWARE",\n'
        '  "difficulty_distribution": {\n'
        '    "3": 8,\n'
        '    "5": 12,\n'
        '    "8": 5\n'
        "  },\n"
        '  "topic_weights": [\n'
        "    {\n"
        '      "topic_name": "requirements_analysis",\n'
        '      "weight_percentage": 20,\n'
        '      "last_asked_year": null\n'
        "    }\n"
        "  ],\n"
        '  "total_question_count": 25,\n'
        '  "must_include_topics": []\n'
        "}"
    )

    prompt = (
        "Görev: Müfredat metninden sınav şablonu üret.\n\n"
        f"requested_format: {requested_format.value}\n\n"
        f"requested_subject: {requested_subject.value}\n\n"
        "Kurallar:\n"
        f"{build_rule_block(rules)}\n\n"
        "Örnek JSON formatı (yalnızca referans):\n"
        f"{json_example}\n\n"
        "syllabus_text:\n"
        f"{syllabus_text}"
    )

    return PromptPayload(system_instruction=system_instruction, prompt=prompt)
