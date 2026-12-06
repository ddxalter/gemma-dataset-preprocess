"""Quality validators for translated and style-adjusted records."""

from __future__ import annotations

import re

from gemma_dataset_preprocess.datasets import (
    extract_gsm8k_final_answer,
    normalize_numeric_answer,
)
from gemma_dataset_preprocess.models import SourceRecord

# Hiragana, Katakana, or CJK Unified Ideographs
_JAPANESE_CHAR_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]")
# Scripts that should not appear in Japanese translations unless present in source text
_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u0400-\u04FF\u0590-\u05FF\u0600-\u06FF\u0900-\u0D7F\u0E00-\u0E7F\uAC00-\uD7AF\u1100-\u11FF]"
)
_GSM8K_CALC_TAG_RE = re.compile(r"<<[^>\n]+>>")
_LEAKED_INPUT_TAG_RE = re.compile(
    r"</?(?:input_question|input_answer|input_instruction|input_context|input_response)>"
)


def contains_japanese(text: str) -> bool:
    """Return True if text contains at least one Japanese character."""
    return bool(_JAPANESE_CHAR_RE.search(text))


def find_unexpected_foreign_chars(source_text: str, translated_text: str) -> list[str]:
    """Return unexpected non-Japanese/non-Latin script tokens introduced by translation."""
    if _FOREIGN_SCRIPT_RE.search(source_text):
        return []
    return _FOREIGN_SCRIPT_RE.findall(translated_text)


def validate_translation(record: SourceRecord, translated: dict[str, str]) -> list[str]:
    """Validate translated fields against dataset-specific quality constraints."""
    errors: list[str] = []
    combined_source = "\n".join(record.fields.values())

    for key, val in translated.items():
        if _LEAKED_INPUT_TAG_RE.search(val):
            errors.append(f"leaked prompt input tag in '{key}'")
        foreign_chars = find_unexpected_foreign_chars(combined_source, val)
        if foreign_chars:
            sample = "".join(foreign_chars[:6])
            errors.append(f"unexpected foreign-script characters in '{key}': '{sample}'")

    if record.dataset == "openai/gsm8k":
        question = translated.get("question", "").strip()
        answer = translated.get("answer", "").strip()

        if not question:
            errors.append("empty translated question")
        elif not contains_japanese(question):
            errors.append("translated question contains no Japanese characters")

        if not answer:
            errors.append("empty translated answer")
        else:
            if not contains_japanese(answer):
                errors.append("translated answer contains no Japanese characters")
            if _GSM8K_CALC_TAG_RE.search(answer):
                errors.append("leftover GSM8K '<<...>>' calculator markup in answer")

            expected = record.metadata.get("expected_answer")
            if expected is not None:
                got = extract_gsm8k_final_answer(answer)
                if got is None:
                    errors.append(f"missing final '#### {expected}' marker in answer")
                elif normalize_numeric_answer(got) != normalize_numeric_answer(str(expected)):
                    errors.append(
                        f"final answer mismatch: expected '{expected}', got '{got}'"
                    )
        return errors

    if record.dataset == "databricks/databricks-dolly-15k":
        instruction = translated.get("instruction", "").strip()
        context = translated.get("context", "").strip()
        response = translated.get("response", "").strip()
        has_context = bool(record.fields.get("context", "").strip())

        if not instruction:
            errors.append("empty translated instruction")
        elif not contains_japanese(instruction):
            errors.append("translated instruction contains no Japanese characters")

        if has_context:
            if not context:
                errors.append("empty translated context (source context was non-empty)")
            elif not contains_japanese(context):
                errors.append("translated context contains no Japanese characters")
        elif context:
            errors.append("unexpected non-empty context (source context was empty)")

        if not response:
            errors.append("empty translated response")
        elif len(record.fields.get("response", "").strip()) >= 15 and not contains_japanese(
            response
        ):
            # Very short responses (e.g. a single proper noun, year, or number) may legitimately have no kana/kanji
            errors.append("translated response contains no Japanese characters")

        return errors

    return errors
