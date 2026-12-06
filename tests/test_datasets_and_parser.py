"""Unit tests for dataset loading, prompt generation, parsing, and validation."""

from __future__ import annotations

import json
from pathlib import Path

from gemma_dataset_preprocess.datasets import (
    extract_gsm8k_final_answer,
    load_source_records,
    normalize_numeric_answer,
)
from gemma_dataset_preprocess.models import SourceRecord, resolve_dataset_name, resolve_model_id
from gemma_dataset_preprocess.parser import parse_model_output, strip_thinking_blocks
from gemma_dataset_preprocess.prompts import build_messages, load_style_preset
from gemma_dataset_preprocess.validators import validate_translation


def test_aliases() -> None:
    assert resolve_model_id("e2b") == "mlx-community/gemma-4-e2b-it-4bit"
    assert resolve_model_id("E4B") == "mlx-community/gemma-4-e4b-it-4bit"
    assert resolve_model_id("custom/model") == "custom/model"
    assert resolve_dataset_name("gsm8k") == "openai/gsm8k"
    assert resolve_dataset_name("dolly15k") == "databricks/databricks-dolly-15k"


def test_gsm8k_answer_extraction() -> None:
    ans = "Natalia sold 48/2 = <<48/2=24>>24 clips.\n#### 1,200"
    assert extract_gsm8k_final_answer(ans) == "1,200"
    assert normalize_numeric_answer("1,200") == normalize_numeric_answer("1200")
    assert normalize_numeric_answer("$72}") == "72"


def test_load_local_jsonl_gsm8k_and_dolly(tmp_path: Path) -> None:
    gsm_file = tmp_path / "gsm.jsonl"
    gsm_file.write_text(
        json.dumps({"question": "1+1?", "answer": "1+1=<<1+1=2>>2\n#### 2"}) + "\n"
        + json.dumps({"question": "2+2?", "answer": "2+2=<<2+2=4>>4\n#### 4"}) + "\n",
        encoding="utf-8",
    )
    recs = load_source_records(str(gsm_file), offset=1, limit=1)
    assert len(recs) == 1
    assert recs[0].index == 1
    assert recs[0].metadata["expected_answer"] == "4"

    dolly_file = tmp_path / "dolly.jsonl"
    dolly_file.write_text(
        json.dumps(
            {
                "instruction": "Q1",
                "context": "",
                "response": "A1",
                "category": "open_qa",
            }
        )
        + "\n"
        + json.dumps(
            {
                "instruction": "Q2",
                "context": "Some context",
                "response": "A2",
                "category": "closed_qa",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    dolly_recs = load_source_records(str(dolly_file), category="closed_qa")
    assert len(dolly_recs) == 1
    assert dolly_recs[0].metadata["has_context"] is True
    assert dolly_recs[0].metadata["category"] == "closed_qa"


def test_prompt_builders_and_custom_style(tmp_path: Path) -> None:
    style = load_style_preset("casual_ja")
    gsm_rec = SourceRecord(
        record_id="gsm8k:main:train:000000",
        dataset="openai/gsm8k",
        split="train",
        index=0,
        fields={"question": "How many?", "answer": "2+2=<<2+2=4>>4\n#### 4"},
        metadata={"expected_answer": "4"},
    )
    msgs = build_messages(gsm_rec, style)
    assert msgs[0]["role"] == "system"
    assert "#### 4" in msgs[0]["content"]
    assert "<input_question>" in msgs[-1]["content"]

    dolly_no_ctx = SourceRecord(
        record_id="dolly15k:train:000000",
        dataset="databricks/databricks-dolly-15k",
        split="train",
        index=0,
        fields={"instruction": "Hi", "context": "", "response": "Hello"},
        metadata={"category": "open_qa", "has_context": False},
    )
    msgs_no_ctx = build_messages(dolly_no_ctx, style)
    assert "<input_context>" not in msgs_no_ctx[-1]["content"]

    custom_yaml = Path("configs/styles/example_custom.yaml")
    if custom_yaml.is_file():
        custom = load_style_preset(str(custom_yaml))
        assert custom.name == "friendly_tutor_ja"


def test_strip_thinking_and_parse_and_validate() -> None:
    raw = (
        "<|thought|>Let me translate carefully.<thought|>\n"
        "<question>\nナタリアは何個売りましたか？\n</question>\n"
        "<answer>\nえっと、48 + 24 = 72 だから72個だよ！\n#### 72}\n</answer>"
    )
    assert "<|thought|>" not in strip_thinking_blocks(raw)

    gsm_rec = SourceRecord(
        record_id="gsm8k:main:train:000000",
        dataset="openai/gsm8k",
        split="train",
        index=0,
        fields={"question": "How many?", "answer": "48+24=<<48+24=72>>72\n#### 72"},
        metadata={"expected_answer": "72"},
    )
    translated, parse_errs = parse_model_output(raw, gsm_rec)
    assert parse_errs == []
    assert translated["answer"].endswith("#### 72")
    assert validate_translation(gsm_rec, translated) == []


def test_validation_catches_gsm8k_errors() -> None:
    gsm_rec = SourceRecord(
        record_id="gsm8k:main:train:000001",
        dataset="openai/gsm8k",
        split="train",
        index=1,
        fields={"question": "Q", "answer": "A\n#### 72"},
        metadata={"expected_answer": "72"},
    )
    bad = {
        "question": "English only question",
        "answer": "計算は <<48+24=72>>72 だよ\n#### 99",
    }
    errs = validate_translation(gsm_rec, bad)
    assert any("no Japanese" in e for e in errs)
    assert any("calculator markup" in e for e in errs)
    assert any("final answer mismatch" in e for e in errs)

    foreign_leak = {
        "question": "ジェームズは3ページの पत्र を書きます。",
        "answer": "合計 72 だよ！\n#### 72",
    }
    errs2 = validate_translation(gsm_rec, foreign_leak)
    assert any("foreign-script" in e for e in errs2)
