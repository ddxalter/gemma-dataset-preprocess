"""Utilities to inspect and export processed JSONL results to clean datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pyarrow.parquet as pq

from gemma_dataset_preprocess.models import ProcessedRecord


def load_unique_ok_records(results_path: Path) -> list[ProcessedRecord]:
    """Load deduplicated successful records sorted by original dataset index."""
    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")

    by_id: dict[str, ProcessedRecord] = {}
    with results_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = ProcessedRecord.model_validate_json(line)
            if rec.status == "ok":
                by_id[rec.record_id] = rec

    return sorted(by_id.values(), key=lambda r: (r.dataset, r.split, r.index))


def to_clean_row(record: ProcessedRecord, *, include_source: bool = False) -> dict[str, Any]:
    """Convert a ProcessedRecord into a flat dataset row matching the original schema."""
    row: dict[str, Any] = {}
    if record.dataset == "openai/gsm8k":
        row["question"] = record.translated["question"]
        row["answer"] = record.translated["answer"]
        if include_source:
            row["source_question"] = record.source["question"]
            row["source_answer"] = record.source["answer"]
    elif record.dataset == "databricks/databricks-dolly-15k":
        row["instruction"] = record.translated["instruction"]
        row["context"] = record.translated.get("context", "")
        row["response"] = record.translated["response"]
        row["category"] = record.metadata.get("category", "")
        if include_source:
            row["source_instruction"] = record.source["instruction"]
            row["source_context"] = record.source.get("context", "")
            row["source_response"] = record.source["response"]
    else:
        row.update(record.translated)
        if include_source:
            for k, v in record.source.items():
                row[f"source_{k}"] = v

    row["record_id"] = record.record_id
    row["model"] = record.model
    row["style"] = record.style
    return row


def export_dataset(
    results_path: Path,
    output_path: Path,
    *,
    fmt: Literal["jsonl", "parquet"] = "jsonl",
    include_source: bool = False,
) -> int:
    """Export verified results to clean JSONL or Parquet format."""
    records = load_unique_ok_records(results_path)
    rows = [to_clean_row(rec, include_source=include_source) for rec in records]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if fmt == "jsonl":
        with output_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    elif fmt == "parquet":
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, output_path)
    else:
        raise ValueError(f"Unsupported export format: {fmt}")

    return len(rows)
