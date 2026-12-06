"""Unit tests for resumable batch runner, retries, exporter, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
from typer.testing import CliRunner

from gemma_dataset_preprocess.cli import app
from gemma_dataset_preprocess.engine import MockInferenceEngine
from gemma_dataset_preprocess.exporter import export_dataset, load_unique_ok_records
from gemma_dataset_preprocess.models import GenerationConfig, RunConfig, SourceRecord
from gemma_dataset_preprocess.runner import process_records, retry_failed_records


def _sample_gsm8k_records() -> list[SourceRecord]:
    return [
        SourceRecord(
            record_id=f"gsm8k:main:train:{i:06d}",
            dataset="openai/gsm8k",
            split="train",
            index=i,
            fields={
                "question": f"What is {i} + 1?",
                "answer": f"{i}+1=<<{i}+1={i+1}>>{i+1}\n#### {i+1}",
            },
            metadata={"expected_answer": str(i + 1)},
        )
        for i in range(4)
    ]


def test_batch_runner_resume_and_retry(tmp_path: Path) -> None:
    records = _sample_gsm8k_records()
    out_dir = tmp_path / "run1"

    def responder(msgs: list[dict[str, str]], attempt: int) -> str:
        user_text = msgs[-1]["content"]
        # Trigger a retry when the record is index 1 (first attempt wrong final answer)
        if "What is 1 + 1?" in user_text and len(msgs) == 4:
            return "<question>1たす1はいくつですか？</question>\n<answer>えっと、3だよ！\n#### 3</answer>"
        # Permanent failure on index 2 during first run
        if "What is 2 + 1?" in user_text or "前回の出力に以下の問題" in user_text:
            # Check which question was originally asked in msgs[3]
            orig = msgs[3]["content"]
            if "What is 1 + 1?" in orig:
                return "<question>1たす1はいくつですか？</question>\n<answer>えっと、1 + 1 = 2 だから2だよ！\n#### 2</answer>"
            if "What is 2 + 1?" in orig:
                return "broken output without tags"
        # Extract number from "What is N + 1?"
        orig = msgs[3]["content"]
        for i in range(4):
            if f"What is {i} + 1?" in orig:
                return (
                    f"<question>{i}たす1はいくつですか？</question>\n"
                    f"<answer>えっと、{i} + 1 = {i+1} だから {i+1} だよ！\n#### {i+1}</answer>"
                )
        raise AssertionError("unexpected prompt")

    engine = MockInferenceEngine(responder)
    cfg = RunConfig(
        dataset="gsm8k",
        output_dir=out_dir,
        resume=True,
        generation=GenerationConfig(batch_size=2, max_retries=1),
    )

    summary = process_records(records, config=cfg, engine=engine, show_progress=False)
    assert summary.total_target == 4
    assert summary.processed_now == 4
    assert summary.succeeded_now == 3
    assert summary.failed_now == 1
    assert (out_dir / "results.jsonl").exists()
    assert (out_dir / "errors.jsonl").exists()
    assert (out_dir / "run_meta.json").exists()

    # Re-running with resume=True should skip all 4 already-handled records
    calls_before = engine.total_calls
    summary2 = process_records(records, config=cfg, engine=engine, show_progress=False)
    assert summary2.skipped_resumed == 4
    assert summary2.processed_now == 0
    assert engine.total_calls == calls_before

    # Retry failed with a fixed engine -> promotes index 2 from errors.jsonl to results.jsonl
    def fixed_responder(msgs: list[dict[str, str]], attempt: int) -> str:
        return "<question>2たす1はいくつですか？</question>\n<answer>えっと、2 + 1 = 3 だよ！\n#### 3</answer>"

    summary3 = retry_failed_records(
        out_dir,
        config=cfg,
        engine=MockInferenceEngine(fixed_responder),
        show_progress=False,
    )
    assert summary3.succeeded_now == 1
    assert summary3.failed_now == 0
    assert summary3.total_succeeded == 4
    assert summary3.total_failed == 0

    # Export to JSONL and Parquet
    ok_recs = load_unique_ok_records(out_dir / "results.jsonl")
    assert len(ok_recs) == 4
    assert [r.index for r in ok_recs] == [0, 1, 2, 3]

    jsonl_out = tmp_path / "clean.jsonl"
    parquet_out = tmp_path / "clean.parquet"
    assert export_dataset(out_dir / "results.jsonl", jsonl_out, fmt="jsonl", include_source=True) == 4
    assert export_dataset(out_dir / "results.jsonl", parquet_out, fmt="parquet") == 4

    rows = [json.loads(line) for line in jsonl_out.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["question"] == "0たす1はいくつですか？"
    assert rows[0]["source_question"] == "What is 0 + 1?"
    table = pq.read_table(parquet_out)
    assert table.num_rows == 4


def test_cli_non_gpu_commands(tmp_path: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["list-presets"])
    assert res.exit_code == 0
    assert "mlx-community/gemma-4-e2b-it-4bit" in res.stdout
    assert "casual_ja" in res.stdout
