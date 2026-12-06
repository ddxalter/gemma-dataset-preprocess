"""Dataset adapters for loading and normalizing source records."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset

from gemma_dataset_preprocess.models import SourceRecord, resolve_dataset_name

GSM8K_FINAL_ANSWER_RE = re.compile(r"####\s*(.+?)\s*$")


def extract_gsm8k_final_answer(answer: str) -> str | None:
    """Extract the final answer following '####' in a GSM8K answer string."""
    matches = list(re.finditer(r"####\s*([^\n]+)", answer))
    if not matches:
        return None
    return matches[-1].group(1).strip()


def normalize_numeric_answer(value: str) -> str:
    """Normalize a GSM8K numeric answer for comparison (strip commas/spaces/currency)."""
    cleaned = value.strip()
    cleaned = cleaned.replace(",", "").replace(" ", "").replace("　", "")
    cleaned = cleaned.rstrip(".。}")
    if cleaned.startswith("$"):
        cleaned = cleaned[1:]
    return cleaned


def default_dataset_config(dataset_name: str) -> str | None:
    """Return the default Hugging Face config name for known datasets."""
    canonical = resolve_dataset_name(dataset_name)
    if canonical == "openai/gsm8k":
        return "main"
    return None


def _build_gsm8k_record(
    row: dict[str, Any],
    *,
    dataset: str,
    config: str,
    split: str,
    index: int,
) -> SourceRecord:
    question = str(row["question"]).strip()
    answer = str(row["answer"]).strip()
    expected_answer = extract_gsm8k_final_answer(answer)
    return SourceRecord(
        record_id=f"gsm8k:{config}:{split}:{index:06d}",
        dataset=dataset,
        split=split,
        index=index,
        fields={
            "question": question,
            "answer": answer,
        },
        metadata={
            "dataset_config": config,
            "expected_answer": expected_answer,
        },
    )


def _build_dolly_record(
    row: dict[str, Any],
    *,
    dataset: str,
    split: str,
    index: int,
) -> SourceRecord:
    instruction = str(row.get("instruction", "")).strip()
    context = str(row.get("context", "") or "").strip()
    response = str(row.get("response", "")).strip()
    category = str(row.get("category", "") or "").strip()
    return SourceRecord(
        record_id=f"dolly15k:{split}:{index:06d}",
        dataset=dataset,
        split=split,
        index=index,
        fields={
            "instruction": instruction,
            "context": context,
            "response": response,
        },
        metadata={
            "category": category,
            "has_context": bool(context),
        },
    )


def load_source_records(
    dataset: str,
    *,
    dataset_config: str | None = None,
    split: str = "train",
    offset: int = 0,
    limit: int | None = None,
    category: str | None = None,
) -> list[SourceRecord]:
    """Load and normalize records from Hugging Face Hub or a local JSONL file."""
    canonical = resolve_dataset_name(dataset)

    if Path(dataset).is_file() and dataset.endswith(".jsonl"):
        return _load_local_jsonl(
            Path(dataset),
            split=split,
            offset=offset,
            limit=limit,
            category=category,
        )

    config = dataset_config if dataset_config is not None else default_dataset_config(canonical)
    if config is not None:
        ds = load_dataset(canonical, config, split=split)
    else:
        ds = load_dataset(canonical, split=split)

    records: list[SourceRecord] = []
    for idx, row in enumerate(ds):
        if canonical == "openai/gsm8k":
            rec = _build_gsm8k_record(
                row,
                dataset=canonical,
                config=config or "main",
                split=split,
                index=idx,
            )
        elif canonical == "databricks/databricks-dolly-15k":
            if category and str(row.get("category", "")).strip() != category:
                continue
            rec = _build_dolly_record(
                row,
                dataset=canonical,
                split=split,
                index=idx,
            )
        else:
            raise ValueError(
                f"Unsupported dataset '{dataset}'. Supported: openai/gsm8k, "
                "databricks/databricks-dolly-15k, or a local .jsonl path."
            )
        records.append(rec)

    if offset > 0:
        records = records[offset:]
    if limit is not None:
        records = records[:limit]
    return records


def _load_local_jsonl(
    path: Path,
    *,
    split: str,
    offset: int,
    limit: int | None,
    category: str | None,
) -> list[SourceRecord]:
    """Load GSM8K-like or Dolly-like records from a local JSONL file."""
    records: list[SourceRecord] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "question" in row and "answer" in row:
                rec = _build_gsm8k_record(
                    row,
                    dataset="openai/gsm8k",
                    config="local",
                    split=split,
                    index=idx,
                )
            elif "instruction" in row and "response" in row:
                if category and str(row.get("category", "")).strip() != category:
                    continue
                rec = _build_dolly_record(
                    row,
                    dataset="databricks/databricks-dolly-15k",
                    split=split,
                    index=idx,
                )
            else:
                raise ValueError(
                    f"Unrecognized JSONL schema at line {idx + 1} in {path}: keys={list(row.keys())}"
                )
            records.append(rec)

    if offset > 0:
        records = records[offset:]
    if limit is not None:
        records = records[:limit]
    return records
