"""Prompt builder for question set generation."""

from __future__ import annotations

import json

from src.models.domain import ExamBlueprint, Question, QuestionSkeleton
from src.prompts import PromptPayload, build_rule_block
from src.subjects import DynamicRules

_MANDATORY_FIELD_RULE = (
    "Her soru için zorunlu alanları üret: question_text, question_type, correct_answer, topic, "
    "difficulty_level, bloom_taxonomy_level, solution_steps, constraints, red_herrings, "
    "target_topics, has_red_herring."
)
_SCHEMA_ONLY_RULE = "Yanıtı yalnızca şema alanlarıyla üret, ek açıklama veya serbest metin ekleme."
_SUBJECT_ALIGNMENT_RULE = "Ürettiğin sorular exam_subject ile doğrudan uyumlu olmalı."
_FAST_MODE_CONTEXT_LIMIT = 1000
_STRICT_JSON_TOP_RULE = (
    "IMPORTANT: You must ONLY return valid JSON. No explanations, no text outside JSON."
)
_NO_MARKDOWN_RULE = "Do not add markdown. Do not add ```json. Do not add commentary."
_STRICT_OUTPUT_FORMAT = (
    "Return one valid JSON object with this schema. "
    "The object below shows ONE question item shape; "
    "repeat the same question object shape in the questions array until requested count is met.\n"
    "{\n"
    '  "questions": [\n'
    "    {\n"
    '      "question_text": "In object-oriented design, which principle hides implementation details behind a stable interface?",\n'
    '      "question_type": "TEST",\n'
    '      "choices": ["Encapsulation improves maintainability", "SQL is a markup language", "Inheritance always replaces composition", "Binary search works on unsorted arrays"],\n'
    '      "correct_answer": "Encapsulation improves maintainability",\n'
    '      "topic": "Object-Oriented Programming",\n'
    '      "parameters": {},\n'
    '      "solution_steps": ["Identify the principle that hides internal state and exposes controlled access.", "Choose the option that matches that principle."],\n'
    '      "constraints": ["Return technically correct software-engineering content only."],\n'
    '      "red_herrings": [],\n'
    '      "target_topics": ["Object-Oriented Programming"],\n'
    '      "difficulty_level": 5,\n'
    '      "bloom_taxonomy_level": "understand",\n'
    '      "has_red_herring": false\n'
    "    }\n"
    "  ]\n"
    "}"
)
_STRICT_SYLLABUS_ANCHOR_RULE = (
    "Treat syllabus/blueprint topics as the only allowed topic source. "
    "Do not generate questions outside provided syllabus topics."
)
_GENERIC_OFFTOPIC_FORBIDDEN_RULE = (
    "Do not generate generic programming, data structures, regex, Python syntax, "
    "JavaScript syntax, or unrelated coding questions unless those topics are explicitly present in the syllabus."
)
_CRITICAL_ANSWER_CHOICE_EXACT_MATCH_RULE = (
    "CRITICAL RULE: The value of 'correct_answer' MUST be an EXACT string match to one of the items "
    "in the 'choices' array. Do not use variations, formatting, or abbreviations. "
    "If the choices are ['A', 'B'], correct_answer must be exactly 'A' or 'B'."
)
_SOFTWARE_CRITICAL_MISSING_TOPICS: tuple[str, ...] = (
    "Requirements Analysis",
    "Testing",
    "Version Control",
    "Agile Methods",
    "UML Diagrams",
    "Software Maintenance",
)


def _question_structure_rules() -> list[str]:
    """Return reusable structural rules for all question-generation prompts.

    Returns:
        Common structural and consistency rules for `Question` outputs.
    """

    return [
        _MANDATORY_FIELD_RULE,
        "question_type=TEST ise choices zorunlu ve en az 2 seçenek olmalı.",
        _CRITICAL_ANSWER_CHOICE_EXACT_MATCH_RULE,
        "For TEST questions, choices must be a flat list of option strings, and correct_answer must be a single string copied exactly from one choice.",
        "If question_type is TEST, correct_answer must be an exact string copy of one choice.",
        "TEST sorularında correct_answer paraphrase olmamalı; choices içindeki metnin birebir kopyası olmalı.",
        "TEST sorularında seçenekler makul ve teknik olarak olası olmalı; yalnızca bir seçenek doğru olmalı.",
        "TEST için nested/grouped choices yasak: choices içinde liste-içinde-liste üretme.",
        "TEST için list-valued correct_answer yasak: correct_answer tek bir string olmalı.",
        "Answer key, grouped options, matching-question, multi-select payload formatları yasak.",
        "Schema desteklemiyorsa answer-key, grouped-options, matching veya multi-select yapısı üretme.",
        "choices alanındaki seçenekler anlamlı içerik olmalı; tek harf (A/B/C/D) döndürme.",
        "correct_answer, choices içindeki seçeneklerden biriyle birebir eşleşmeli.",
        "Topic etiketi her zaman blueprint/syllabus içindeki en yakın başlığın adı olmalı; alt kavramlar (ör. LSP/ISP/SOLID/design pattern) ilgili üst başlık altında normalize edilmelidir.",
        "Hiçbir alanda placeholder değer kullanma: '...', '…', 'N/A', 'TBD' yasak.",
        "question_type=CODE ise choices alanını gönderme.",
        "If question_type is CODE, choices alanını hiç gönderme; boş liste [] bile gönderme.",
        "Never output an empty correct_answer.",
        "has_red_herring=True ise red_herrings boş olamaz.",
        _STRICT_SYLLABUS_ANCHOR_RULE,
        _GENERIC_OFFTOPIC_FORBIDDEN_RULE,
    ]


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
        base_instruction: Base system instruction content.
        prompt_style: Optional subject-driven prompt style hint.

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


def _dynamic_rule_list(dynamic_rules: DynamicRules | None, key: str) -> list[str]:
    """Extract list-type dynamic rule entry.

    Args:
        dynamic_rules: Optional dynamic rule dictionary.
        key: Target dictionary key.

    Returns:
        Normalized list of string rules.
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


def _build_prompt_body(
    task_title: str,
    blueprint: ExamBlueprint,
    context_materials: str,
    rules: list[str],
    extra_sections: list[tuple[str, str]] | None = None,
    enforce_strict_json: bool = False,
) -> str:
    """Build a normalized question prompt body.

    Args:
        task_title: Prompt task title shown at the beginning.
        blueprint: Exam blueprint constraints.
        context_materials: Source material provided to the LLM.
        rules: Ordered rule list for deterministic behavior.
        extra_sections: Optional extra sections appended before `blueprint_json`.
        enforce_strict_json: Whether strict JSON-only header/footer blocks
            should be included.

    Returns:
        Fully formatted prompt text.
    """

    sections: list[str] = []
    if enforce_strict_json:
        sections.append(_STRICT_JSON_TOP_RULE)
    sections.extend(
        [
            f"Görev: {task_title}",
            f"exam_format: {blueprint.format.value}",
            f"exam_subject: {blueprint.subject.value}",
            "Kurallar:",
            build_rule_block(rules),
        ]
    )

    if extra_sections:
        for title, content in extra_sections:
            sections.append(f"{title}:")
            sections.append(content)

    sections.extend(
        [
            "blueprint_json:",
            blueprint.model_dump_json(indent=2),
            "context_materials:",
            context_materials,
        ]
    )
    if enforce_strict_json:
        sections.extend(
            [
                _NO_MARKDOWN_RULE,
                _STRICT_OUTPUT_FORMAT,
            ]
        )
    return "\n\n".join(sections) + "\n"


def _build_fast_mode_prompt(
    blueprint: ExamBlueprint,
    context_materials: str,
    subject_generation_rules: list[str] | None,
    dynamic_rules: DynamicRules | None,
    effective_question_count: int,
) -> str:
    """Build compact prompt optimized for local fast generation mode.

    Args:
        blueprint: Generated exam blueprint constraints.
        context_materials: Supporting content used while creating questions.
        subject_generation_rules: Subject-driven generation rules.
        dynamic_rules: Context-adaptive dynamic rule dictionary.
        effective_question_count: Effective question count for fast mode.

    Returns:
        Shortened prompt text for local timeout mitigation.
    """

    compact_blueprint = {
        "format": blueprint.format.value,
        "subject": blueprint.subject.value,
        "difficulty_distribution": blueprint.difficulty_distribution,
        "topic_weights": [
            {
                "topic_name": item.topic_name,
                "weight_percentage": item.weight_percentage,
            }
            for item in blueprint.topic_weights
        ],
        "total_question_count": effective_question_count,
    }
    trimmed_context = context_materials[:_FAST_MODE_CONTEXT_LIMIT]
    compact_rules = [
        f"Tam olarak {effective_question_count} soru üret.",
        _MANDATORY_FIELD_RULE,
        _CRITICAL_ANSWER_CHOICE_EXACT_MATCH_RULE,
        _STRICT_SYLLABUS_ANCHOR_RULE,
        _GENERIC_OFFTOPIC_FORBIDDEN_RULE,
        "For TEST questions, choices must be a flat list of option strings, and correct_answer must be a single string copied exactly from one choice.",
        "TEST için nested/grouped choices, answer-key, matching veya multi-select formatı üretme.",
        "question_type=TEST ise choices zorunlu ve en az 2 seçenek olmalı.",
        "If question_type is TEST, correct_answer must be an exact string copy of one choice.",
        "TEST sorularında correct_answer paraphrase olmamalı; choices içindeki metnin birebir kopyası olmalı.",
        "question_type=CODE ise choices gönderme.",
        "If question_type is CODE, choices alanını hiç gönderme; boş liste [] bile gönderme.",
        "Never output an empty correct_answer.",
        "has_red_herring=True ise red_herrings boş olamaz.",
        _SUBJECT_ALIGNMENT_RULE,
        *_normalize_rules(subject_generation_rules),
        *_normalize_rules(_dynamic_rule_list(dynamic_rules, key="generation_rules")),
        _NO_MARKDOWN_RULE,
    ]
    sections = [
        _STRICT_JSON_TOP_RULE,
        "Görev: Hızlı modda blueprint'e uygun soru üret.",
        f"exam_format: {blueprint.format.value}",
        f"exam_subject: {blueprint.subject.value}",
        "Kurallar:",
        build_rule_block(compact_rules),
        "blueprint_compact_json:",
        json.dumps(compact_blueprint, ensure_ascii=False, separators=(",", ":")),
        "context_materials_trimmed:",
        trimmed_context,
        _STRICT_OUTPUT_FORMAT,
    ]
    return "\n\n".join(sections) + "\n"


def _build_question_prompt_with_subject_behavior(
    blueprint: ExamBlueprint,
    context_materials: str,
    subject_generation_rules: list[str] | None,
    prompt_style: str | None,
    dynamic_rules: DynamicRules | None,
) -> PromptPayload:
    """Build prompts for `Question` generation with subject behavior injection.

    Args:
        blueprint: Generated exam blueprint constraints.
        context_materials: Supporting content used while creating questions.
        subject_generation_rules: Subject-driven generation rules.
        prompt_style: Subject-driven style guidance.
        dynamic_rules: Context-adaptive dynamic rule dictionary.

    Returns:
        Prompt payload for structured question generation.
    """

    base_system_instruction = (
        "Sen acımasız bir sınav hazırlayıcısısın. "
        "Seçilen difficulty_level ve bloom_taxonomy_level kurallarına tam sadık kal. "
        "Yanıtı yalnızca verilen şemaya uygun structured output olarak üret."
    )
    dynamic_prompt_style = _dynamic_rule_text(dynamic_rules, key="prompt_style")
    effective_prompt_style = dynamic_prompt_style or prompt_style
    system_instruction = _build_system_instruction(
        base_instruction=base_system_instruction,
        prompt_style=effective_prompt_style,
    )

    rules = [
        "Üretilen soru sayısı total_question_count ile birebir aynı olmalı.",
        "topic_weights ve difficulty_distribution kısıtlarına sadık kal.",
        "Syllabus/blueprint topic listesi dışına çıkma.",
        _STRICT_SYLLABUS_ANCHOR_RULE,
        _GENERIC_OFFTOPIC_FORBIDDEN_RULE,
        _SUBJECT_ALIGNMENT_RULE,
        *_normalize_rules(subject_generation_rules),
        *_normalize_rules(_dynamic_rule_list(dynamic_rules, key="generation_rules")),
        *_question_structure_rules(),
        "solution_steps alanı teknik olarak uygulanabilir, sıralı çözüm adımları içermeli.",
        _NO_MARKDOWN_RULE,
    ]
    prompt = _build_prompt_body(
        task_title="Blueprint ve bağlam metninden soru seti üret.",
        blueprint=blueprint,
        context_materials=context_materials,
        rules=rules,
        enforce_strict_json=True,
    )

    return PromptPayload(system_instruction=system_instruction, prompt=prompt)


def build_question_regeneration_prompt(
    blueprint: ExamBlueprint,
    context_materials: str,
    additional_count: int,
    subject_generation_rules: list[str] | None = None,
    prompt_style: str | None = None,
    dynamic_rules: DynamicRules | None = None,
    existing_question_texts: list[str] | None = None,
    missing_topic_targets: dict[str, int] | None = None,
    missing_difficulty_targets: dict[int, int] | None = None,
    prior_rejection_reasons: list[str] | None = None,
    target_batch_focus: str | None = None,
) -> PromptPayload:
    """Build prompts for partial regeneration of missing questions.

    Args:
        blueprint: Generated exam blueprint constraints.
        context_materials: Supporting content used while creating questions.
        additional_count: Number of additional questions to generate.
        subject_generation_rules: Subject-driven generation rules.
        prompt_style: Subject-driven style guidance.
        dynamic_rules: Context-adaptive dynamic rule dictionary.
        existing_question_texts: Question texts that are already generated and
            should not be repeated.
        missing_topic_targets: Remaining topic counts that should be prioritized.
        missing_difficulty_targets: Remaining difficulty counts that should be
            prioritized.
        prior_rejection_reasons: Explicit reasons from previously rejected
            questions that must not be repeated.
        target_batch_focus: Optional label describing targeted batch priority
            focus (e.g., missing difficulty first).

    Returns:
        Prompt payload for incremental structured question generation.
    """

    base_system_instruction = (
        "Sen acımasız bir sınav hazırlayıcısısın. "
        "Yanıtı yalnızca verilen şemaya uygun structured output olarak üret."
    )
    dynamic_prompt_style = _dynamic_rule_text(dynamic_rules, key="prompt_style")
    effective_prompt_style = dynamic_prompt_style or prompt_style
    system_instruction = _build_system_instruction(
        base_instruction=base_system_instruction,
        prompt_style=effective_prompt_style,
    )

    rules = [
        f"Tam olarak {additional_count} adet ek soru üret.",
        "generate N additional questions kuralına kesinlikle uy.",
        "Bu çağrı hedefli recovery batch çağrısıdır; batch_priority_focus alanına öncelikle uy.",
        "Öncelik sırası: 1) missing difficulty, 2) must-have missing topics, 3) remaining topic coverage.",
        "Mevcut sorularla birebir aynı question_text üretme.",
        "missing_topic_targets_json verildiyse yalnızca listedeki eksik topic hedeflerinden üret; off-topic substitution yapma.",
        "missing_difficulty_targets_json verildiyse yalnızca listedeki eksik difficulty seviyelerinden üret.",
        "Her sorunun difficulty_level değeri missing_difficulty_targets_json içindeki seviyelerden biri olmalı.",
        "difficulty_level değerini varsayılan olarak 5'e sabitleme; yalnızca istenen seviyeleri kullan.",
        _STRICT_SYLLABUS_ANCHOR_RULE,
        _GENERIC_OFFTOPIC_FORBIDDEN_RULE,
        "rejection_reasons_json verildiyse aynı yapısal hataları tekrar etme.",
        "Yapısal olarak geçersiz soru üretmek yerine daha az ama yapısal olarak geçerli soru üret.",
        _SUBJECT_ALIGNMENT_RULE,
        *_normalize_rules(subject_generation_rules),
        *_normalize_rules(_dynamic_rule_list(dynamic_rules, key="generation_rules")),
        *_question_structure_rules(),
        _SCHEMA_ONLY_RULE,
    ]
    normalized_existing_question_texts = [
        text.strip()
        for text in (existing_question_texts or [])
        if text and text.strip()
    ]
    extra_sections: list[tuple[str, str]] = [("additional_count", str(additional_count))]
    normalized_target_batch_focus = (target_batch_focus or "").strip()
    if normalized_target_batch_focus:
        extra_sections.append(("batch_priority_focus", normalized_target_batch_focus))
    if normalized_existing_question_texts:
        extra_sections.append(
            (
                "existing_question_texts_json",
                json.dumps(normalized_existing_question_texts, ensure_ascii=False, indent=2),
            )
        )
    normalized_missing_topic_targets = {
        topic.strip(): int(count)
        for topic, count in (missing_topic_targets or {}).items()
        if topic.strip() and int(count) > 0
    }
    if normalized_missing_topic_targets:
        extra_sections.append(
            (
                "missing_topic_targets_json",
                json.dumps(normalized_missing_topic_targets, ensure_ascii=False, indent=2),
            )
        )
        lower_topic_labels = {
            topic_label.strip().lower() for topic_label in normalized_missing_topic_targets
        }
        critical_labels_in_scope = [
            label
            for label in _SOFTWARE_CRITICAL_MISSING_TOPICS
            if label.lower() in lower_topic_labels
        ]
        if critical_labels_in_scope:
            extra_sections.append(
                (
                    "critical_missing_topics_exact_labels",
                    json.dumps(critical_labels_in_scope, ensure_ascii=False, indent=2),
                )
            )
            rules.append(
                "critical_missing_topics_exact_labels verildiyse bu etiketleri birebir kullan; "
                "yakın ama farklı off-topic topic ikameleri yapma."
            )
    normalized_missing_difficulty_targets = {
        int(level): int(count)
        for level, count in (missing_difficulty_targets or {}).items()
        if int(count) > 0
    }
    if normalized_missing_difficulty_targets:
        extra_sections.append(
            (
                "missing_difficulty_targets_json",
                json.dumps(normalized_missing_difficulty_targets, ensure_ascii=False, indent=2),
            )
        )
    if normalized_missing_topic_targets or normalized_missing_difficulty_targets:
        extra_sections.append(
            (
                "regeneration_target_batch_json",
                json.dumps(
                    {
                        "additional_count": additional_count,
                        "batch_priority_focus": normalized_target_batch_focus or "targeted_recovery",
                        "missing_topic_targets": normalized_missing_topic_targets,
                        "missing_difficulty_targets": normalized_missing_difficulty_targets,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
            )
        )
    normalized_rejection_reasons = [
        reason.strip()
        for reason in (prior_rejection_reasons or [])
        if reason and reason.strip()
    ]
    if normalized_rejection_reasons:
        extra_sections.append(
            (
                "rejection_reasons_json",
                json.dumps(normalized_rejection_reasons, ensure_ascii=False, indent=2),
            )
        )
    prompt = _build_prompt_body(
        task_title="Eksik soruları tamamla.",
        blueprint=blueprint,
        context_materials=context_materials,
        rules=rules,
        extra_sections=extra_sections,
        enforce_strict_json=True,
    )

    return PromptPayload(system_instruction=system_instruction, prompt=prompt)


def build_question_fix_prompt(
    blueprint: ExamBlueprint,
    context_materials: str,
    invalid_questions: list[Question],
    validation_reasons: list[str],
    suggested_fixes_list: list[list[str]],
    subject_generation_rules: list[str] | None = None,
    prompt_style: str | None = None,
    dynamic_rules: DynamicRules | None = None,
    missing_topic_targets: dict[str, int] | None = None,
    missing_difficulty_targets: dict[int, int] | None = None,
) -> PromptPayload:
    """Build prompts for fixing invalid generated questions.

    Args:
        blueprint: Generated exam blueprint constraints.
        context_materials: Supporting content used while creating questions.
        invalid_questions: Invalid questions that must be corrected.
        validation_reasons: Validation reasons aligned by index with questions.
        suggested_fixes_list: Suggested fix lists aligned by index with
            `invalid_questions`.
        subject_generation_rules: Subject-driven generation rules.
        prompt_style: Subject-driven style guidance.
        dynamic_rules: Context-adaptive dynamic rule dictionary.
        missing_topic_targets: Remaining topic counts that should be prioritized
            while fixing questions.
        missing_difficulty_targets: Remaining difficulty counts that should be
            prioritized while fixing questions.

    Returns:
        Prompt payload for structured question-fix generation.

    Raises:
        ValueError: If input lists are empty or misaligned.
    """

    if not invalid_questions:
        raise ValueError("invalid_questions must not be empty.")
    if len(invalid_questions) != len(validation_reasons):
        raise ValueError("validation_reasons length must match invalid_questions length.")
    if len(invalid_questions) != len(suggested_fixes_list):
        raise ValueError("suggested_fixes_list length must match invalid_questions length.")

    base_system_instruction = (
        "Sen acımasız bir sınav hazırlayıcısısın. "
        "Verilen hatalı soruları düzelt ve sadece düzeltilmiş sürümlerini üret. "
        "Yanıtı yalnızca verilen şemaya uygun structured output olarak üret."
    )
    dynamic_prompt_style = _dynamic_rule_text(dynamic_rules, key="prompt_style")
    effective_prompt_style = dynamic_prompt_style or prompt_style
    system_instruction = _build_system_instruction(
        base_instruction=base_system_instruction,
        prompt_style=effective_prompt_style,
    )

    rules = [
        f"Tam olarak {len(invalid_questions)} adet düzeltilmiş soru üret.",
        "validation_reason teknik hata açıklamasıdır.",
        "suggested_fixes uygulanması gereken düzeltmelerdir.",
        "validation_reason alanındaki mantıksal/teknik sorunu doğrudan düzelt.",
        "suggested_fixes alanındaki önerileri mümkün olduğunca uygula.",
        "Aynı yapısal hataları tekrar etme (özellikle choices/correct_answer ve empty correct_answer hataları).",
        "Sadece hatalı soruların düzeltilmiş sürümlerini üret.",
        "Yeni bağımsız soru yazma.",
        "Düzeltilmiş soru original question ile aynı intent'i korumalı.",
        "question_type değişmesin; sadece tutarlılık zorunluysa değiştir.",
        "topic mümkünse korunmalı.",
        "difficulty_level mümkünse korunmalı ve benzer seviyede kalmalı.",
        "missing_topic_targets_json verildiyse listedeki topic hedeflerini önceliklendir.",
        "missing_difficulty_targets_json verildiyse listedeki difficulty hedeflerini önceliklendir.",
        "Yapısal olarak geçersiz soru üretmek yerine daha az ama geçerli soru üret.",
        "constraints kaybolmamalı.",
        "red_herrings soruyu bozmayacak şekilde korunmalı veya düzeltilmeli.",
        _SUBJECT_ALIGNMENT_RULE,
        *_normalize_rules(subject_generation_rules),
        *_normalize_rules(_dynamic_rule_list(dynamic_rules, key="generation_rules")),
        *_question_structure_rules(),
        _SCHEMA_ONLY_RULE,
    ]

    invalid_bundle = [
        {
            "question": question.model_dump(mode="json"),
            "validation_reason": reason,
            "suggested_fixes": suggested_fixes,
        }
        for question, reason, suggested_fixes in zip(
            invalid_questions,
            validation_reasons,
            suggested_fixes_list,
        )
    ]

    extra_sections: list[tuple[str, str]] = [
        ("invalid_question_bundle", json.dumps(invalid_bundle, ensure_ascii=False, indent=2)),
    ]
    normalized_missing_topic_targets = {
        topic.strip(): int(count)
        for topic, count in (missing_topic_targets or {}).items()
        if topic.strip() and int(count) > 0
    }
    if normalized_missing_topic_targets:
        extra_sections.append(
            (
                "missing_topic_targets_json",
                json.dumps(normalized_missing_topic_targets, ensure_ascii=False, indent=2),
            )
        )
    normalized_missing_difficulty_targets = {
        int(level): int(count)
        for level, count in (missing_difficulty_targets or {}).items()
        if int(count) > 0
    }
    if normalized_missing_difficulty_targets:
        extra_sections.append(
            (
                "missing_difficulty_targets_json",
                json.dumps(normalized_missing_difficulty_targets, ensure_ascii=False, indent=2),
            )
        )

    prompt = _build_prompt_body(
        task_title="Hatalı soruları düzelt.",
        blueprint=blueprint,
        context_materials=context_materials,
        rules=rules,
        extra_sections=extra_sections,
        enforce_strict_json=True,
    )

    return PromptPayload(system_instruction=system_instruction, prompt=prompt)


def build_question_prompt(
    blueprint: ExamBlueprint,
    context_materials: str,
    subject_generation_rules: list[str] | None = None,
    prompt_style: str | None = None,
    dynamic_rules: DynamicRules | None = None,
    fast_mode: bool = False,
    effective_question_count: int | None = None,
) -> PromptPayload:
    """Build prompts for `Question` list generation.

    Args:
        blueprint: Generated exam blueprint constraints.
        context_materials: Supporting content used while creating questions.
        subject_generation_rules: Subject-driven generation rules.
        prompt_style: Subject-driven style guidance.
        dynamic_rules: Context-adaptive dynamic rule dictionary.
        fast_mode: Whether local fast mode prompt should be used.
        effective_question_count: Effective question count to enforce in fast mode.

    Returns:
        Prompt payload for structured question generation.
    """

    payload = _build_question_prompt_with_subject_behavior(
        blueprint=blueprint,
        context_materials=context_materials,
        subject_generation_rules=subject_generation_rules,
        prompt_style=prompt_style,
        dynamic_rules=dynamic_rules,
    )
    if not fast_mode:
        return payload

    count = effective_question_count if effective_question_count is not None else 1
    compact_prompt = _build_fast_mode_prompt(
        blueprint=blueprint,
        context_materials=context_materials,
        subject_generation_rules=subject_generation_rules,
        dynamic_rules=dynamic_rules,
        effective_question_count=count,
    )
    return PromptPayload(system_instruction=payload.system_instruction, prompt=compact_prompt)


def build_skeleton_prompt(
    blueprint: ExamBlueprint,
    context_materials: str,
    subject_generation_rules: list[str] | None = None,
    prompt_style: str | None = None,
    dynamic_rules: DynamicRules | None = None,
    effective_question_count: int | None = None,
) -> PromptPayload:
    """Build prompts for generating lightweight question skeletons.

    Args:
        blueprint: Generated exam blueprint constraints.
        context_materials: Supporting content used while creating questions.
        subject_generation_rules: Subject-driven generation rules.
        prompt_style: Subject-driven style guidance.
        dynamic_rules: Context-adaptive dynamic rule dictionary.
        effective_question_count: Optional count, overrides blueprint's total_question_count.

    Returns:
        Prompt payload for structured skeleton generation.
    """

    count = effective_question_count if effective_question_count is not None else blueprint.total_question_count
    base_system_instruction = (
        "Sen acımasız bir sınav hazırlayıcısısın. "
        "Soru hazırlama sürecinin ilk adımı olarak SADECE soru iskeletleri (skeleton) üretmelisin. "
        "Seçilen difficulty_level kurallarına tam sadık kal. "
        "Yanıtı yalnızca verilen şemaya uygun structured output olarak üret."
    )
    dynamic_prompt_style = _dynamic_rule_text(dynamic_rules, key="prompt_style")
    effective_prompt_style = dynamic_prompt_style or prompt_style
    system_instruction = _build_system_instruction(
        base_instruction=base_system_instruction,
        prompt_style=effective_prompt_style,
    )

    rules = [
        f"Tam olarak {count} adet soru iskeleti üret.",
        "Soru iskeleti oluştururken; topic, difficulty_level, question_type ve intent_seed zorunlu alanlardır.",
        "Skeleton topic alanı blueprint/syllabus topic başlıklarından biri olmalı; serbest yeni topic etiketi üretme.",
        "intent_seed sorunun ne hakkında olacağını (konu, senaryo veya kurgu) çok kısa anlatan bir yönergedir.",
        "Bu iskeletler daha sonra eksiksiz sorulara dönüştürülecek.",
        "DO NOT include choices, correct_answer, or solution_steps here. Only the skeleton fields.",
        "topic_weights ve difficulty_distribution kısıtlarına sadık kal.",
        "Syllabus/blueprint topic listesi dışına çıkma.",
        _STRICT_SYLLABUS_ANCHOR_RULE,
        _GENERIC_OFFTOPIC_FORBIDDEN_RULE,
        _SUBJECT_ALIGNMENT_RULE,
        *_normalize_rules(subject_generation_rules),
        *_normalize_rules(_dynamic_rule_list(dynamic_rules, key="generation_rules")),
        _NO_MARKDOWN_RULE,
    ]
    prompt = _build_prompt_body(
        task_title="Blueprint ve bağlam metninden soru iskeletleri (skeletons) üret.",
        blueprint=blueprint,
        context_materials=context_materials,
        rules=rules,
        enforce_strict_json=True,
    )

    return PromptPayload(system_instruction=system_instruction, prompt=prompt)


def build_question_completion_prompt(
    skeleton: QuestionSkeleton,
    blueprint: ExamBlueprint,
    context_materials: str,
    subject_generation_rules: list[str] | None = None,
    prompt_style: str | None = None,
    dynamic_rules: DynamicRules | None = None,
    prior_rejection_reasons: list[str] | None = None,
) -> PromptPayload:
    """Build prompts for completing a single question from a skeleton.

    Args:
        skeleton: Question skeleton instructing what to build.
        blueprint: Overall exam blueprint for context.
        context_materials: Supporting content used while creating questions.
        subject_generation_rules: Subject-driven generation rules.
        prompt_style: Subject-driven style guidance.
        dynamic_rules: Context-adaptive dynamic rule dictionary.
        prior_rejection_reasons: Optional explicitly rejected reasons to avoid.

    Returns:
        Prompt payload for single fully formed structured question generation.
    """

    base_system_instruction = (
        "Sen acımasız bir sınav hazırlayıcısısın. "
        "Sana gönderilen soru iskeletini (skeleton) kullanarak TEK BİR EKSİKSİZ soru üretmelisin. "
        "Yanıtı yalnızca verilen şemaya uygun structured output olarak üret."
    )
    dynamic_prompt_style = _dynamic_rule_text(dynamic_rules, key="prompt_style")
    effective_prompt_style = dynamic_prompt_style or prompt_style
    system_instruction = _build_system_instruction(
        base_instruction=base_system_instruction,
        prompt_style=effective_prompt_style,
    )

    rules = [
        "Sadece BİR (1) adet question üret.",
        f"Gelen skeleton kısıtlamalarına harfiyen uy: topic='{skeleton.topic}', difficulty_level={skeleton.difficulty_level}, question_type={skeleton.question_type.value}.",
        "exam_format=test ise question_type mutlaka TEST olmalı.",
        "Topic etiketi blueprint/syllabus topic listesinde olmayan yeni bir etiket olmamalı.",
        f"Soruyu iskeletteki intent_seed etrafında kurgula: '{skeleton.intent_seed}'",
        *_normalize_rules(subject_generation_rules),
        *_normalize_rules(_dynamic_rule_list(dynamic_rules, key="generation_rules")),
        *_question_structure_rules(),
        "solution_steps alanı teknik olarak uygulanabilir, sıralı çözüm adımları içermeli.",
        _NO_MARKDOWN_RULE,
    ]

    normalized_rejection_reasons = [
        reason.strip()
        for reason in (prior_rejection_reasons or [])
        if reason and reason.strip()
    ]
    extra_sections: list[tuple[str, str]] = [
        ("question_skeleton_json", skeleton.model_dump_json(indent=2))
    ]
    if normalized_rejection_reasons:
        extra_sections.append(
            (
                "rejection_reasons_json",
                json.dumps(normalized_rejection_reasons, ensure_ascii=False, indent=2),
            )
        )

    prompt = _build_prompt_body(
        task_title="Belirtilen iskeletten eksiksiz bir soru üret.",
        blueprint=blueprint,
        context_materials=context_materials,
        rules=rules,
        extra_sections=extra_sections,
        enforce_strict_json=True,
    )

    return PromptPayload(system_instruction=system_instruction, prompt=prompt)
