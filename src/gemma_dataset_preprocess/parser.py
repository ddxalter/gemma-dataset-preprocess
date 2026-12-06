"""Parsers for extracting structured tagged outputs from Gemma 4 responses."""

from __future__ import annotations

import re

from gemma_dataset_preprocess.models import SourceRecord

# Gemma 4 and generic reasoning block patterns
_THOUGHT_PATTERNS = [
    re.compile(r"<\|thought\|>.*?<thought\|>", re.DOTALL),
    re.compile(r"<think>.*?</think>", re.DOTALL),
]


def strip_thinking_blocks(text: str) -> str:
    """Remove model thinking/reasoning blocks if present."""
    cleaned = text
    for pattern in _THOUGHT_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    return cleaned.strip()


def extract_tag(text: str, tag: str) -> str | None:
    """Extract inner content of the first matching <tag>...</tag> block."""
    pattern = re.compile(rf"<{re.escape(tag)}>\s*(.*?)\s*</{re.escape(tag)}>", re.DOTALL)
    match = pattern.search(text)
    if not match:
        return None
    return match.group(1).strip()


def clean_gsm8k_answer(answer: str) -> str:
    """Minor cleanup for common trailing formatting artifacts on GSM8K #### lines."""
    lines = answer.splitlines()
    cleaned_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("####"):
            # Strip accidental trailing '}' (e.g. from style_example typo) or period
            val = stripped[4:].strip().rstrip("}")
            cleaned_lines.append(f"#### {val}")
        else:
            cleaned_lines.append(line.rstrip())
    return "\n".join(cleaned_lines).strip()


def parse_model_output(raw_text: str, record: SourceRecord) -> tuple[dict[str, str], list[str]]:
    """Parse tagged output into translated fields, returning (fields, parse_errors)."""
    cleaned = strip_thinking_blocks(raw_text)
    errors: list[str] = []
    translated: dict[str, str] = {}

    if record.dataset == "openai/gsm8k":
        question = extract_tag(cleaned, "question")
        answer = extract_tag(cleaned, "answer")
        if question is None:
            errors.append("missing <question> tag")
        else:
            translated["question"] = question
        if answer is None:
            errors.append("missing <answer> tag")
        else:
            translated["answer"] = clean_gsm8k_answer(answer)
        return translated, errors

    if record.dataset == "databricks/databricks-dolly-15k":
        instruction = extract_tag(cleaned, "instruction")
        response = extract_tag(cleaned, "response")
        has_context = bool(record.fields.get("context", "").strip())

        if instruction is None:
            errors.append("missing <instruction> tag")
        else:
            translated["instruction"] = instruction

        if has_context:
            context = extract_tag(cleaned, "context")
            if context is None:
                errors.append("missing <context> tag")
            else:
                translated["context"] = context
        else:
            translated["context"] = ""

        if response is None:
            errors.append("missing <response> tag")
        else:
            translated["response"] = response

        return translated, errors

    errors.append(f"unsupported dataset '{record.dataset}' in parser")
    return translated, errors
