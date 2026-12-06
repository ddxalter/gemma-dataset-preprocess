"""Resumable batch runner with validation, adaptive retries, and checkpointing."""

from __future__ import annotations

import json
import time
from pathlib import Path

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from gemma_dataset_preprocess.datasets import load_source_records
from gemma_dataset_preprocess.engine import InferenceEngine, MLXInferenceEngine
from gemma_dataset_preprocess.models import (
    ProcessedRecord,
    RunConfig,
    RunSummary,
    SourceRecord,
)
from gemma_dataset_preprocess.parser import parse_model_output
from gemma_dataset_preprocess.prompts import StylePreset, build_messages, load_style_preset
from gemma_dataset_preprocess.validators import validate_translation


def load_processed_ids(jsonl_path: Path) -> set[str]:
    """Read record_ids already written to a JSONL file."""
    ids: set[str] = set()
    if not jsonl_path.exists():
        return ids
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                rid = obj.get("record_id")
                if isinstance(rid, str):
                    ids.add(rid)
            except json.JSONDecodeError:
                continue
    return ids


def _append_jsonl(path: Path, records: list[ProcessedRecord]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(rec.model_dump_json() + "\n")
        f.flush()


def _build_retry_messages(
    base_messages: list[dict[str, str]],
    previous_output: str,
    errors: list[str],
) -> list[dict[str, str]]:
    """Build retry messages; avoid echoing foreign-script tokens that prime repetition."""
    has_foreign_leak = any("foreign-script" in e for e in errors)
    err_lines = "\n".join(f"- {e}" for e in errors)

    if has_foreign_leak:
        # Don't echo the polluted assistant output back into context, which primes the same bad token.
        updated_user = (
            f"{base_messages[-1]['content']}\n\n"
            "【重要】必ず自然な日本語（ひらがな・カタカナ・漢字・英数字・記号）のみで翻訳し、"
            "韓国語・ヒンディー語・ロシア語など他言語の文字を一切含めず、指定のXMLタグ形式のみで出力してください。"
        )
        return [*base_messages[:-1], {"role": "user", "content": updated_user}]

    correction = (
        "前回の出力に以下の問題がありました。問題点をすべて修正し、指定されたXMLタグ形式のみで最初から出力し直してください。\n"
        f"{err_lines}"
    )
    return [
        *base_messages,
        {"role": "assistant", "content": previous_output},
        {"role": "user", "content": correction},
    ]


def _evaluate_output(
    record: SourceRecord,
    raw_output: str,
) -> tuple[dict[str, str], list[str]]:
    translated, parse_errors = parse_model_output(raw_output, record)
    if parse_errors:
        return translated, parse_errors
    val_errors = validate_translation(record, translated)
    return translated, val_errors


def process_records(
    records: list[SourceRecord],
    *,
    config: RunConfig,
    style: StylePreset | None = None,
    engine: InferenceEngine | None = None,
    reprocess_errors: bool = False,
    console: Console | None = None,
    show_progress: bool = True,
) -> RunSummary:
    """Run resumable batch translation & style transfer over source records."""
    console = console or Console()
    style_preset = style or load_style_preset(config.style)
    engine_impl = engine or MLXInferenceEngine(config.generation)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.jsonl"
    errors_path = output_dir / "errors.jsonl"
    meta_path = output_dir / "run_meta.json"

    existing_ok = load_processed_ids(results_path) if config.resume else set()
    existing_err = (
        load_processed_ids(errors_path) if (config.resume and not reprocess_errors) else set()
    )
    if not config.resume:
        results_path.unlink(missing_ok=True)
        errors_path.unlink(missing_ok=True)

    skip_ids = existing_ok | existing_err
    pending = [r for r in records if r.record_id not in skip_ids]
    skipped = len(records) - len(pending)

    gen_cfg = config.generation
    batch_size = max(1, gen_cfg.batch_size)
    started = time.perf_counter()
    succeeded_now = 0
    failed_now = 0
    processed_now = 0

    def _write_meta() -> RunSummary:
        elapsed = time.perf_counter() - started
        all_ok = load_processed_ids(results_path)
        all_err = load_processed_ids(errors_path) - all_ok
        summary = RunSummary(
            dataset=config.resolved_dataset,
            dataset_config=config.dataset_config,
            split=config.split,
            model=engine_impl.model_id,
            style=style_preset.name,
            prompt_version=style_preset.version,
            total_target=len(records),
            skipped_resumed=skipped,
            processed_now=processed_now,
            succeeded_now=succeeded_now,
            failed_now=failed_now,
            total_succeeded=len(all_ok),
            total_failed=len(all_err),
            elapsed_sec=round(elapsed, 3),
            records_per_sec=round(processed_now / elapsed, 3) if elapsed > 0 else 0.0,
            peak_memory_gb=round(engine_impl.peak_memory_gb(), 3),
            output_file=str(results_path),
            errors_file=str(errors_path),
        )
        meta_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return summary

    if not pending:
        return _write_meta()

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        disable=not show_progress,
    )

    try:
        with progress:
            task_id = progress.add_task(
                f"{config.resolved_dataset} ({style_preset.name})",
                total=len(pending),
            )
            chunk_idx = 0
            for start in range(0, len(pending), batch_size):
                chunk = pending[start : start + batch_size]
                chunk_idx += 1
                chunk_t0 = time.perf_counter()

                base_messages_list = [build_messages(rec, style_preset) for rec in chunk]
                raw_outputs = engine_impl.generate_batch(
                    base_messages_list,
                    temperature=gen_cfg.temperature,
                    max_tokens=gen_cfg.max_tokens,
                )
                chunk_elapsed = time.perf_counter() - chunk_t0
                per_item_base_sec = chunk_elapsed / max(1, len(chunk))

                ok_batch: list[ProcessedRecord] = []
                err_batch: list[ProcessedRecord] = []

                for rec, base_msgs, raw_out in zip(
                    chunk, base_messages_list, raw_outputs, strict=True
                ):
                    item_elapsed = per_item_base_sec
                    attempts = 1
                    current_raw = raw_out
                    translated, errors = _evaluate_output(rec, current_raw)

                    while errors and attempts <= gen_cfg.max_retries:
                        attempts += 1
                        retry_temp = min(
                            1.5,
                            gen_cfg.temperature + (attempts - 1) * gen_cfg.retry_temperature_step,
                        )
                        retry_msgs = _build_retry_messages(base_msgs, current_raw, errors)
                        rt0 = time.perf_counter()
                        current_raw = engine_impl.generate_batch(
                            [retry_msgs],
                            temperature=retry_temp,
                            max_tokens=gen_cfg.max_tokens,
                        )[0]
                        item_elapsed += time.perf_counter() - rt0
                        translated, errors = _evaluate_output(rec, current_raw)

                    if not errors:
                        ok_batch.append(
                            ProcessedRecord(
                                record_id=rec.record_id,
                                dataset=rec.dataset,
                                split=rec.split,
                                index=rec.index,
                                status="ok",
                                source=rec.fields,
                                translated=translated,
                                metadata=rec.metadata,
                                validation_errors=[],
                                attempts=attempts,
                                raw_output=current_raw if config.save_raw else None,
                                model=engine_impl.model_id,
                                prompt_version=style_preset.version,
                                style=style_preset.name,
                                elapsed_sec=round(item_elapsed, 3),
                            )
                        )
                        succeeded_now += 1
                    else:
                        err_batch.append(
                            ProcessedRecord(
                                record_id=rec.record_id,
                                dataset=rec.dataset,
                                split=rec.split,
                                index=rec.index,
                                status="failed",
                                source=rec.fields,
                                translated=translated,
                                metadata=rec.metadata,
                                validation_errors=errors,
                                attempts=attempts,
                                raw_output=current_raw,
                                model=engine_impl.model_id,
                                prompt_version=style_preset.version,
                                style=style_preset.name,
                                elapsed_sec=round(item_elapsed, 3),
                            )
                        )
                        failed_now += 1
                    processed_now += 1

                _append_jsonl(results_path, ok_batch)
                _append_jsonl(errors_path, err_batch)
                progress.advance(task_id, len(chunk))

                if chunk_idx % gen_cfg.clear_cache_every == 0:
                    engine_impl.clear_cache()
                    _write_meta()
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user. Progress has been saved; re-run with --resume to continue.[/yellow]")
    finally:
        engine_impl.clear_cache()

    return _write_meta()


def run_batch(
    config: RunConfig,
    *,
    engine: InferenceEngine | None = None,
    reprocess_errors: bool = False,
    console: Console | None = None,
    show_progress: bool = True,
) -> RunSummary:
    """Load dataset records according to RunConfig and execute batch processing."""
    records = load_source_records(
        config.dataset,
        dataset_config=config.dataset_config,
        split=config.split,
        offset=config.offset,
        limit=config.limit,
        category=config.category,
    )
    return process_records(
        records,
        config=config,
        engine=engine,
        reprocess_errors=reprocess_errors,
        console=console,
        show_progress=show_progress,
    )


def retry_failed_records(
    output_dir: Path,
    *,
    config: RunConfig,
    engine: InferenceEngine | None = None,
    console: Console | None = None,
    show_progress: bool = True,
) -> RunSummary:
    """Retry only records currently in errors.jsonl and rewrite errors.jsonl with remaining failures."""
    output_dir = Path(output_dir)
    results_path = output_dir / "results.jsonl"
    errors_path = output_dir / "errors.jsonl"

    if not errors_path.exists():
        raise FileNotFoundError(f"No errors.jsonl found in {output_dir}")

    ok_ids = load_processed_ids(results_path)
    failed_sources: dict[str, SourceRecord] = {}
    with errors_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = ProcessedRecord.model_validate_json(line)
            if rec.record_id in ok_ids:
                continue
            failed_sources[rec.record_id] = SourceRecord(
                record_id=rec.record_id,
                dataset=rec.dataset,
                split=rec.split,
                index=rec.index,
                fields=rec.source,
                metadata=rec.metadata,
            )

    # Clear old errors.jsonl so only records that STILL fail get written back
    errors_path.unlink(missing_ok=True)
    records = sorted(failed_sources.values(), key=lambda r: r.index)
    retry_cfg = config.model_copy(update={"output_dir": output_dir, "resume": True})
    return process_records(
        records,
        config=retry_cfg,
        engine=engine,
        reprocess_errors=True,
        console=console,
        show_progress=show_progress,
    )
