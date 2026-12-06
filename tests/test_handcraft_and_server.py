"""Unit and HTTP integration tests for the browser handcraft studio."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from gemma_dataset_preprocess.cli import app
from gemma_dataset_preprocess.engine import MockInferenceEngine
from gemma_dataset_preprocess.handcraft import (
    DatasetCache,
    DatasetSpec,
    HandcraftedExample,
    HandcraftSubmissionRequest,
    QuickTranslator,
    SamplingMetadata,
    SubmissionStore,
    create_mock_handcraft_engine,
    parse_id_spec,
    sample_reproducible_indices,
)
from gemma_dataset_preprocess.models import SourceRecord
from gemma_dataset_preprocess.web_server import HandcraftAppContext


def _write_sample_gsm8k_jsonl(path: Path, count: int = 12) -> Path:
    lines = [
        json.dumps(
            {
                "question": f"Alice has {i + 2} apples and buys {i + 3} more. How many apples does she have?",
                "answer": f"She has {i + 2} + {i + 3} = <<{i + 2}+{i + 3}={2 * i + 5}>>{2 * i + 5} apples.\n#### {2 * i + 5}",
            }
        )
        for i in range(count)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_sample_dolly_jsonl(path: Path) -> Path:
    rows = [
        {"instruction": f"Open Q {i}", "context": "", "response": f"Open response number {i} with enough words.", "category": "open_qa"}
        for i in range(5)
    ] + [
        {
            "instruction": f"Closed Q {i}",
            "context": f"Reference context paragraph {i}.",
            "response": f"Closed response number {i} based on context.",
            "category": "closed_qa",
        }
        for i in range(4)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _call_raw(ctx: HandcraftAppContext, path: str, method: str = "GET") -> tuple[int, str, str]:
    status, content_type, body = ctx.dispatch(method, path)
    return int(status), content_type, body.decode("utf-8")


def _call_json(
    ctx: HandcraftAppContext,
    path: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
) -> tuple[int, Any]:
    raw = json.dumps(body).encode("utf-8") if body is not None else b""
    status, _, resp_body = ctx.dispatch(method, path, raw)
    return int(status), json.loads(resp_body.decode("utf-8"))


def test_parse_id_spec_and_limits() -> None:
    assert parse_id_spec("0, 5、 2-4, 5, gsm8k:main:train:000042") == [
        "0",
        "5",
        "2",
        "3",
        "4",
        "gsm8k:main:train:000042",
    ]
    assert parse_id_spec("7..5") == ["5", "6", "7"]
    assert parse_id_spec(["1", "2, 3"]) == ["1", "2", "3"]
    with pytest.raises(ValueError, match="exceeding limit"):
        parse_id_spec("0-500")


def test_sample_reproducible_indices_prefix_and_determinism() -> None:
    pool = list(range(100))
    draw_a = sample_reproducible_indices(pool, count=5, seed=12345)
    draw_b = sample_reproducible_indices(pool, count=5, seed=12345)
    draw_longer = sample_reproducible_indices(pool, count=10, seed=12345)
    draw_other = sample_reproducible_indices(pool, count=5, seed=99999)

    assert draw_a == draw_b
    assert len(set(draw_a)) == 5
    assert draw_longer[:5] == draw_a
    assert draw_a != draw_other
    assert sample_reproducible_indices(pool, count=0, seed=1) == []
    assert len(set(sample_reproducible_indices([10, 20, 30], count=10, seed=7))) == 3


def test_dataset_cache_sample_and_fetch(tmp_path: Path) -> None:
    gsm_path = _write_sample_gsm8k_jsonl(tmp_path / "gsm.jsonl", count=10)
    dolly_path = _write_sample_dolly_jsonl(tmp_path / "dolly.jsonl")
    cache = DatasetCache()

    gsm_spec = DatasetSpec(dataset=str(gsm_path), split="train")
    info = cache.get_dataset_info(gsm_spec)
    assert info.total_records == 10
    assert info.fields == ["question", "answer"]

    recs1, sampling1, _ = cache.sample_random(gsm_spec, seed=42, count=4)
    recs2, sampling2, _ = cache.sample_random(gsm_spec, seed=42, count=4)
    assert [r.record_id for r in recs1] == [r.record_id for r in recs2]
    assert sampling1.seed == 42
    assert sampling1.mode == "random"
    assert sampling1.resolved_indices == sampling2.resolved_indices

    fetched, missing, _ = cache.fetch_by_ids(
        gsm_spec, f"0, {recs1[0].record_id}, 999, nonexistent"
    )
    assert fetched[0].index == 0
    assert missing == ["999", "nonexistent"]

    dolly_spec = DatasetSpec(dataset=str(dolly_path), split="train", category="closed_qa")
    dolly_info = cache.get_dataset_info(dolly_spec)
    assert dolly_info.total_records == 9
    assert dolly_info.filtered_records == 4
    assert dolly_info.categories == ["closed_qa", "open_qa"]

    dolly_sample, dolly_meta, _ = cache.sample_random(dolly_spec, seed=7, count=3)
    assert len(dolly_sample) == 3
    assert all(r.metadata["category"] == "closed_qa" for r in dolly_sample)
    assert dolly_meta.candidate_pool_size == 4


def test_quick_translator_retry_and_model_switch() -> None:
    created_models: list[str] = []

    def factory(cfg) -> MockInferenceEngine:
        created_models.append(cfg.resolved_model)

        def responder(msgs: list[dict[str, str]], attempt: int) -> str:
            # First attempt returns broken output, second attempt fixes it.
            if len(msgs) == 4 and attempt == 1:
                return "broken output without xml tags"
            return (
                "<question>アリスはりんごをいくつ持っていますか？</question>\n"
                "<answer>えっと、2 + 3 = 5 だから5個だよ！\n#### 5</answer>"
            )

        return MockInferenceEngine(responder, model_id=cfg.resolved_model)

    translator = QuickTranslator(engine_factory=factory, default_model="e2b")
    rec = SourceRecord(
        record_id="gsm8k:main:train:000000",
        dataset="openai/gsm8k",
        split="train",
        index=0,
        fields={"question": "Alice has 2+3 apples?", "answer": "2+3=<<2+3=5>>5\n#### 5"},
        metadata={"expected_answer": "5"},
    )

    results = translator.translate_records([rec], model="e2b", style="casual_ja")
    assert len(results) == 1
    assert results[0].attempts == 2
    assert results[0].warnings == []
    assert results[0].translated["answer"].endswith("#### 5")
    assert translator.status()["loaded"] is True
    assert created_models == ["mlx-community/gemma-4-e2b-it-4bit"]

    # Switch model to e4b -> creates a new engine after unloading e2b
    translator.translate_records([rec], model="e4b", style="polite_ja")
    assert created_models == [
        "mlx-community/gemma-4-e2b-it-4bit",
        "mlx-community/gemma-4-e4b-it-4bit",
    ]
    assert translator.status()["loaded_model"] == "mlx-community/gemma-4-e4b-it-4bit"

    status_after_unload = translator.unload()
    assert status_after_unload["loaded"] is False


def test_submission_store_persistence_and_seed_reproducibility(tmp_path: Path) -> None:
    store = SubmissionStore(tmp_path / "handcrafted")
    req = HandcraftSubmissionRequest(
        batch_name="gsm8k_test_batch",
        description="質問は丁寧語、回答はカジュアルな会話調で統一する方針。",
        dataset="gsm8k",
        dataset_config="main",
        split="train",
        style="casual_ja",
        sampling=SamplingMetadata(
            mode="random",
            seed=2026,
            count=1,
            requested_ids=["3"],
            resolved_indices=[3],
            resolved_record_ids=["gsm8k:main:train:000003"],
            candidate_pool_size=100,
        ),
        examples=[
            HandcraftedExample(
                record_id="gsm8k:main:train:000003",
                dataset="openai/gsm8k",
                split="train",
                index=3,
                source={"question": "What is 5+6?", "answer": "5+6=<<5+6=11>>11\n#### 11"},
                handcrafted={
                    "question": "5たす6はいくつですか？",
                    "answer": "えっと、5 + 6 = 11 だから11だよ！\n#### 11",
                },
                note="自然な口調で表現",
                assisted_by_gemma=True,
                assist_model="mlx-community/gemma-4-e2b-it-4bit",
                assist_style="casual_ja",
                metadata={"expected_answer": "11"},
            )
        ],
    )

    submission, summary = store.save_submission(req)
    assert summary.seed == 2026
    assert summary.sampling_mode == "random"
    assert summary.description == "質問は丁寧語、回答はカジュアルな会話調で統一する方針。"
    assert Path(summary.file_path).is_file()
    assert store.sessions_path.is_file()
    assert store.examples_path.is_file()

    listed = store.list_submissions()
    assert len(listed) == 1
    assert listed[0].submission_id == submission.submission_id
    assert listed[0].seed == 2026
    assert listed[0].description == "質問は丁寧語、回答はカジュアルな会話調で統一する方針。"

    loaded = store.get_submission(submission.submission_id)
    assert loaded is not None
    assert loaded.sampling.seed == 2026
    assert loaded.description == "質問は丁寧語、回答はカジュアルな会話調で統一する方針。"
    assert loaded.examples[0].handcrafted["question"] == "5たす6はいくつですか？"
    assert loaded.examples[0].validation_warnings == []

    # Verify JSONL master file carries seed & metadata
    jsonl_row = json.loads(store.examples_path.read_text(encoding="utf-8").splitlines()[0])
    assert jsonl_row["seed"] == 2026
    assert jsonl_row["batch_description"] == "質問は丁寧語、回答はカジュアルな会話調で統一する方針。"
    assert jsonl_row["record_id"] == "gsm8k:main:train:000003"
    assert jsonl_row["note"] == "自然な口調で表現"

    # Guard against path traversal IDs
    assert store.get_submission("../evil") is None


def test_http_api_end_to_end_workflow(tmp_path: Path) -> None:
    gsm_path = _write_sample_gsm8k_jsonl(tmp_path / "gsm.jsonl", count=15)
    translator = QuickTranslator(
        engine_factory=lambda cfg: create_mock_handcraft_engine(cfg.resolved_model),
        default_model="e2b",
    )
    ctx = HandcraftAppContext(
        output_dir=tmp_path / "saved",
        default_dataset=str(gsm_path),
        default_dataset_config=None,
        default_split="train",
        default_style="casual_ja",
        default_model="e2b",
        translator=translator,
    )

    # 1. Static UI files & path traversal guard
    status, ctype, html = _call_raw(ctx, "/")
    assert status == 200
    assert "text/html" in ctype
    assert "Gemma Handcraft Studio" in html

    status, ctype, js_text = _call_raw(ctx, "/static/app.js")
    assert status == 200
    assert "javascript" in ctype
    assert "handleSampleRandom" in js_text

    status, ctype, css_text = _call_raw(ctx, "/static/styles.css")
    assert status == 200
    assert "text/css" in ctype
    assert ".example-card" in css_text

    status, _, _ = _call_raw(ctx, "/static/../cli.py")
    assert status == 403

    # 2. Config endpoint
    code, cfg = _call_json(ctx, "/api/config")
    assert code == 200
    assert any(m["id"] == "e2b" for m in cfg["models"])
    assert any(s["id"] == "casual_ja" for s in cfg["styles"])

    # 3. Dataset info
    code, info = _call_json(
        ctx,
        "/api/dataset/info",
        method="POST",
        body={"dataset": str(gsm_path), "split": "train"},
    )
    assert code == 200
    assert info["total_records"] == 15

    # 4. Reproducible random sampling with seed
    code, sample1 = _call_json(
        ctx,
        "/api/dataset/sample",
        method="POST",
        body={"dataset": str(gsm_path), "split": "train", "seed": 777, "count": 3},
    )
    code2, sample2 = _call_json(
        ctx,
        "/api/dataset/sample",
        method="POST",
        body={"dataset": str(gsm_path), "split": "train", "seed": 777, "count": 3},
    )
    assert code == 200 and code2 == 200
    assert [r["record_id"] for r in sample1["records"]] == [
        r["record_id"] for r in sample2["records"]
    ]
    assert sample1["sampling"]["seed"] == 777

    # 5. Manual ID fetch (with one invalid ID + empty ID error case)
    code, fetched = _call_json(
        ctx,
        "/api/dataset/fetch",
        method="POST",
        body={"dataset": str(gsm_path), "split": "train", "ids": "0, 2-3, 999"},
    )
    assert code == 200
    assert [r["index"] for r in fetched["records"]] == [0, 2, 3]
    assert fetched["missing_ids"] == ["999"]

    code, empty_err = _call_json(
        ctx,
        "/api/dataset/fetch",
        method="POST",
        body={"dataset": str(gsm_path), "split": "train", "ids": "   "},
    )
    assert code == 400
    assert "error" in empty_err

    # 6. Gemma quick translation
    code, translated = _call_json(
        ctx,
        "/api/translate",
        method="POST",
        body={"records": sample1["records"], "model": "e2b", "style": "casual_ja"},
    )
    assert code == 200
    assert len(translated["results"]) == 3
    assert translated["engine_status"]["loaded"] is True
    for res in translated["results"]:
        assert res["warnings"] == []
        assert "question" in res["translated"]
        assert "####" in res["translated"]["answer"]

    # 7. Validation endpoint (ok and warning case)
    rec0 = sample1["records"][0]
    code, val_res = _call_json(
        ctx,
        "/api/validate",
        method="POST",
        body={
            "record": rec0,
            "handcrafted": translated["results"][0]["translated"],
        },
    )
    assert code == 200
    assert val_res["ok"] is True

    code, val_bad = _call_json(
        ctx,
        "/api/validate",
        method="POST",
        body={
            "record": rec0,
            "handcrafted": {"question": "日本語の質問", "answer": "間違った答え\n#### 999999"},
        },
    )
    assert code == 200
    assert val_bad["ok"] is False
    assert any("mismatch" in w for w in val_bad["warnings"])

    # 8. Submit handcrafted examples
    examples_payload = [
        {
            "record_id": rec["record_id"],
            "dataset": rec["dataset"],
            "split": rec["split"],
            "index": rec["index"],
            "source": rec["fields"],
            "handcrafted": tr["translated"],
            "note": "E2E test handcrafted note",
            "assisted_by_gemma": True,
            "assist_model": tr["model"],
            "assist_style": tr["style"],
            "metadata": rec["metadata"],
        }
        for rec, tr in zip(sample1["records"], translated["results"], strict=True)
    ]
    code, submitted = _call_json(
        ctx,
        "/api/submissions",
        method="POST",
        body={
            "batch_name": "e2e_seed777",
            "description": "全体方針: やさしい家庭教師トーン",
            "dataset": str(gsm_path),
            "split": "train",
            "style": "casual_ja",
            "sampling": sample1["sampling"],
            "examples": examples_payload,
        },
    )
    assert code == 201
    assert submitted["summary"]["seed"] == 777
    assert submitted["summary"]["count"] == 3
    assert submitted["summary"]["description"] == "全体方針: やさしい家庭教師トーン"
    sub_id = submitted["summary"]["submission_id"]

    # 9. History list & detail reload & 404 case
    code, history = _call_json(ctx, "/api/submissions")
    assert code == 200
    assert len(history["submissions"]) == 1
    assert history["submissions"][0]["submission_id"] == sub_id
    assert history["submissions"][0]["description"] == "全体方針: やさしい家庭教師トーン"

    code, detail = _call_json(ctx, f"/api/submissions/{sub_id}")
    assert code == 200
    assert detail["sampling"]["seed"] == 777
    assert detail["description"] == "全体方針: やさしい家庭教師トーン"
    assert len(detail["examples"]) == 3

    code, _ = _call_json(ctx, "/api/submissions/nonexistent_id")
    assert code == 404

    # 10. Unload model
    code, unloaded = _call_json(ctx, "/api/model/unload", method="POST", body={})
    assert code == 200
    assert unloaded["engine_status"]["loaded"] is False


def test_cli_handcraft_help() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["handcraft", "--help"])
    assert res.exit_code == 0
    assert "--port" in res.stdout
    assert "--output-dir" in res.stdout
    assert "--mock-engine" in res.stdout
