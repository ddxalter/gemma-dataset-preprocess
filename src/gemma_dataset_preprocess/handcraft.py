"""Core services for browser-based human handcrafted example creation."""

from __future__ import annotations

import gc
import json
import random
import re
import threading
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from gemma_dataset_preprocess.datasets import default_dataset_config, load_source_records
from gemma_dataset_preprocess.engine import InferenceEngine, MLXInferenceEngine, MockInferenceEngine
from gemma_dataset_preprocess.models import (
    GenerationConfig,
    SourceRecord,
    resolve_dataset_name,
    resolve_model_id,
)
from gemma_dataset_preprocess.parser import parse_model_output
from gemma_dataset_preprocess.prompts import (
    BUILTIN_STYLES,
    StylePreset,
    build_messages,
    load_style_preset,
)
from gemma_dataset_preprocess.runner import _build_retry_messages
from gemma_dataset_preprocess.validators import validate_translation

SAMPLING_ALGORITHM = "sparse_fisher_yates_v1"
MAX_RANGE_EXPANSION = 200
MAX_SAMPLE_COUNT = 100

_TOKEN_SPLIT_RE = re.compile(r"[\s,;、，]+")
_RANGE_RE = re.compile(r"^(\d+)\s*(?:-|\.\.)\s*(\d+)$")
_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")


class DatasetSpec(BaseModel):
    """Dataset selection parameters for picking source records."""

    dataset: str = Field(default="gsm8k")
    dataset_config: str | None = Field(default=None)
    split: str = Field(default="train")
    category: str | None = Field(default=None)

    def normalized(self) -> DatasetSpec:
        raw_ds = self.dataset.strip()
        is_local = Path(raw_ds).is_file() and raw_ds.endswith(".jsonl")
        canonical = raw_ds if is_local else resolve_dataset_name(raw_ds)
        cfg = (self.dataset_config or "").strip() or None
        if not is_local and cfg is None:
            cfg = default_dataset_config(canonical)
        split = self.split.strip() or "train"
        cat = (self.category or "").strip() or None
        return DatasetSpec(
            dataset=canonical,
            dataset_config=cfg,
            split=split,
            category=cat,
        )


class DatasetInfo(BaseModel):
    """Summary metadata for a loaded dataset split."""

    dataset: str
    dataset_config: str | None
    split: str
    category: str | None
    total_records: int
    filtered_records: int
    min_index: int | None
    max_index: int | None
    fields: list[str]
    categories: list[str] = Field(default_factory=list)
    sample_record_id: str | None = None


class SamplingMetadata(BaseModel):
    """Reproducibility metadata describing how example IDs were selected."""

    mode: Literal["manual", "random", "random_edited"] = "manual"
    seed: int | None = None
    count: int = 0
    requested_ids: list[str] = Field(default_factory=list)
    resolved_indices: list[int] = Field(default_factory=list)
    resolved_record_ids: list[str] = Field(default_factory=list)
    candidate_pool_size: int = 0
    algorithm: str = SAMPLING_ALGORITHM


class HandcraftedExample(BaseModel):
    """A single human-authored (optionally Gemma-assisted) dataset example."""

    record_id: str
    dataset: str
    split: str
    index: int
    source: dict[str, str]
    handcrafted: dict[str, str]
    note: str = ""
    assisted_by_gemma: bool = False
    assist_model: str | None = None
    assist_style: str | None = None
    validation_warnings: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class HandcraftSubmissionRequest(BaseModel):
    """Payload submitted from the browser UI when saving handcrafted examples."""

    batch_name: str = Field(default="")
    description: str = Field(default="")
    dataset: str
    dataset_config: str | None = None
    split: str = "train"
    category: str | None = None
    style: str = "casual_ja"
    sampling: SamplingMetadata = Field(default_factory=SamplingMetadata)
    examples: list[HandcraftedExample] = Field(default_factory=list)


class HandcraftSubmission(BaseModel):
    """Persisted batch of human handcrafted examples with full reproducibility metadata."""

    submission_id: str
    batch_name: str
    description: str = ""
    created_at: str
    dataset: str
    dataset_config: str | None = None
    split: str
    category: str | None = None
    style: str
    sampling: SamplingMetadata
    examples: list[HandcraftedExample]


class SubmissionSummary(BaseModel):
    """Compact summary entry recorded in sessions.jsonl for history browsing."""

    submission_id: str
    batch_name: str
    description: str = ""
    created_at: str
    dataset: str
    dataset_config: str | None = None
    split: str
    category: str | None = None
    style: str
    seed: int | None = None
    sampling_mode: str
    count: int
    record_ids: list[str]
    indices: list[int]
    file_path: str


class QuickTranslationResult(BaseModel):
    """Result of a quick Gemma translation request for one record."""

    record_id: str
    translated: dict[str, str]
    warnings: list[str] = Field(default_factory=list)
    raw_output: str | None = None
    model: str
    style: str
    attempts: int = 1
    elapsed_sec: float = 0.0


def parse_id_spec(raw: str | list[str | int]) -> list[str]:
    """Parse manual ID specifications into ordered, deduplicated string tokens.

    Supports:
    - Non-negative integer indices: ``0, 5, 42``
    - Inclusive index ranges: ``0-4``, ``10..12``
    - Full record IDs: ``gsm8k:main:train:000042``
    - Mixed tokens separated by commas, whitespace, semicolons, or Japanese commas.
    """
    raw_tokens: list[str] = []
    if isinstance(raw, list):
        for item in raw:
            text = str(item).strip()
            if text:
                raw_tokens.extend(t for t in _TOKEN_SPLIT_RE.split(text) if t)
    else:
        raw_tokens = [t for t in _TOKEN_SPLIT_RE.split(raw.strip()) if t]

    expanded: list[str] = []
    seen: set[str] = set()

    def _add(token: str) -> None:
        if token not in seen:
            seen.add(token)
            expanded.append(token)

    for token in raw_tokens:
        range_match = _RANGE_RE.match(token)
        if range_match:
            start = int(range_match.group(1))
            end = int(range_match.group(2))
            if end < start:
                start, end = end, start
            span = end - start + 1
            if span > MAX_RANGE_EXPANSION:
                raise ValueError(
                    f"ID range '{token}' expands to {span} items, exceeding limit ({MAX_RANGE_EXPANSION})."
                )
            for idx in range(start, end + 1):
                _add(str(idx))
        else:
            _add(token)
    return expanded


def sample_reproducible_indices(pool: list[int], count: int, seed: int) -> list[int]:
    """Deterministically sample ``count`` unique indices from ``pool`` using ``seed``.

    Uses sparse Fisher-Yates so that for a fixed ``(pool, seed)``:
    - Sampling is uniform without replacement.
    - ``sample_reproducible_indices(pool, k1, seed)`` is always an exact prefix of
      ``sample_reproducible_indices(pool, k2, seed)`` for ``k1 <= k2 <= len(pool)``.
    """
    if count <= 0 or not pool:
        return []
    n = len(pool)
    k = min(count, n)
    rng = random.Random(seed)
    swapped: dict[int, int] = {}
    chosen: list[int] = []
    for i in range(k):
        j = rng.randrange(i, n)
        val_j = swapped.get(j, j)
        val_i = swapped.get(i, i)
        swapped[j] = val_i
        chosen.append(pool[val_j])
    return chosen


def discover_style_presets(styles_dir: Path | None = None) -> list[dict[str, str]]:
    """Return available built-in styles plus any custom YAML style presets."""
    items: list[dict[str, str]] = []
    for key, preset in BUILTIN_STYLES.items():
        items.append(
            {
                "id": key,
                "name": preset.name,
                "description": preset.description,
                "source": "builtin",
            }
        )

    search_dir = styles_dir if styles_dir is not None else Path("configs/styles")
    if search_dir.is_dir():
        for path in sorted(search_dir.glob("*.yaml")):
            try:
                preset = load_style_preset(str(path))
            except Exception:
                continue
            items.append(
                {
                    "id": str(path),
                    "name": f"{preset.name} ({path.name})",
                    "description": preset.description,
                    "source": "custom",
                }
            )
    return items


class DatasetCache:
    """Thread-safe in-memory cache of normalized dataset splits for fast ID lookup & sampling."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._splits: dict[tuple[str, str | None, str], list[SourceRecord]] = {}

    def _load_split(self, spec: DatasetSpec) -> list[SourceRecord]:
        norm = spec.normalized()
        key = (norm.dataset, norm.dataset_config, norm.split)
        with self._lock:
            cached = self._splits.get(key)
        if cached is not None:
            return cached

        records = load_source_records(
            norm.dataset,
            dataset_config=norm.dataset_config,
            split=norm.split,
            offset=0,
            limit=None,
            category=None,
        )
        with self._lock:
            self._splits[key] = records
        return records

    def _filtered_records(self, spec: DatasetSpec) -> tuple[list[SourceRecord], list[SourceRecord]]:
        norm = spec.normalized()
        all_records = self._load_split(norm)
        if norm.category:
            filtered = [
                rec
                for rec in all_records
                if str(rec.metadata.get("category", "")).strip() == norm.category
            ]
        else:
            filtered = all_records
        return all_records, filtered

    def get_dataset_info(self, spec: DatasetSpec) -> DatasetInfo:
        norm = spec.normalized()
        all_records, filtered = self._filtered_records(norm)
        categories = sorted(
            {
                str(r.metadata.get("category", "")).strip()
                for r in all_records
                if str(r.metadata.get("category", "")).strip()
            }
        )
        fields = list(filtered[0].fields.keys()) if filtered else (
            list(all_records[0].fields.keys()) if all_records else []
        )
        return DatasetInfo(
            dataset=norm.dataset,
            dataset_config=norm.dataset_config,
            split=norm.split,
            category=norm.category,
            total_records=len(all_records),
            filtered_records=len(filtered),
            min_index=filtered[0].index if filtered else None,
            max_index=filtered[-1].index if filtered else None,
            fields=fields,
            categories=categories,
            sample_record_id=filtered[0].record_id if filtered else None,
        )

    def fetch_by_ids(
        self,
        spec: DatasetSpec,
        raw_ids: str | list[str | int],
    ) -> tuple[list[SourceRecord], list[str], DatasetInfo]:
        """Resolve integer indices or full record_ids against the dataset."""
        norm = spec.normalized()
        all_records, filtered = self._filtered_records(norm)
        tokens = parse_id_spec(raw_ids)

        by_index: dict[int, SourceRecord] = {rec.index: rec for rec in all_records}
        by_record_id: dict[str, SourceRecord] = {rec.record_id: rec for rec in all_records}

        matched: list[SourceRecord] = []
        seen_ids: set[str] = set()
        missing: list[str] = []

        for token in tokens:
            rec: SourceRecord | None = None
            if token.isdigit():
                rec = by_index.get(int(token))
            else:
                rec = by_record_id.get(token)

            if rec is None:
                missing.append(token)
                continue
            if rec.record_id not in seen_ids:
                seen_ids.add(rec.record_id)
                matched.append(rec)

        info = self.get_dataset_info(norm)
        return matched, missing, info

    def sample_random(
        self,
        spec: DatasetSpec,
        *,
        seed: int,
        count: int,
    ) -> tuple[list[SourceRecord], SamplingMetadata, DatasetInfo]:
        """Deterministically sample records using ``seed`` and return reproducibility metadata."""
        if count < 1 or count > MAX_SAMPLE_COUNT:
            raise ValueError(f"count must be between 1 and {MAX_SAMPLE_COUNT}, got {count}.")

        norm = spec.normalized()
        _, filtered = self._filtered_records(norm)
        if not filtered:
            raise ValueError("No records available for the selected dataset/filter.")

        pool_indices = [rec.index for rec in filtered]
        by_index = {rec.index: rec for rec in filtered}
        chosen_indices = sample_reproducible_indices(pool_indices, count=count, seed=seed)
        records = [by_index[idx] for idx in chosen_indices]

        sampling = SamplingMetadata(
            mode="random",
            seed=seed,
            count=len(records),
            requested_ids=[str(idx) for idx in chosen_indices],
            resolved_indices=chosen_indices,
            resolved_record_ids=[rec.record_id for rec in records],
            candidate_pool_size=len(pool_indices),
            algorithm=SAMPLING_ALGORITHM,
        )
        info = self.get_dataset_info(norm)
        return records, sampling, info


def create_mock_handcraft_engine(model_id: str = "mock-gemma-4-e2b") -> MockInferenceEngine:
    """Create a deterministic mock inference engine for dry-runs and automated tests."""

    def _responder(msgs: list[dict[str, str]], attempt: int) -> str:
        user_content = msgs[-1]["content"]
        if "<input_question>" in user_content:
            q_match = re.search(
                r"<input_question>\s*(.*?)\s*</input_question>", user_content, re.DOTALL
            )
            a_match = re.search(
                r"<input_answer>\s*(.*?)\s*</input_answer>", user_content, re.DOTALL
            )
            q_text = q_match.group(1).strip() if q_match else ""
            a_text = a_match.group(1).strip() if a_match else ""
            final_match = re.search(r"####\s*([^\n]+)", a_text)
            final_val = final_match.group(1).strip() if final_match else "0"
            return (
                f"<question>\n【簡易翻訳】{q_text} について教えてください。\n</question>\n"
                f"<answer>\nえっと、順番に計算していくと答えは {final_val} になるんだよね！\n"
                f"#### {final_val}\n</answer>"
            )

        inst_match = re.search(
            r"<input_instruction>\s*(.*?)\s*</input_instruction>", user_content, re.DOTALL
        )
        ctx_match = re.search(
            r"<input_context>\s*(.*?)\s*</input_context>", user_content, re.DOTALL
        )
        resp_match = re.search(
            r"<input_response>\s*(.*?)\s*</input_response>", user_content, re.DOTALL
        )
        inst_text = inst_match.group(1).strip() if inst_match else ""
        ctx_text = ctx_match.group(1).strip() if ctx_match else ""
        resp_text = resp_match.group(1).strip() if resp_match else ""
        parts = [f"<instruction>\n【簡易翻訳】{inst_text}\n</instruction>"]
        if ctx_match:
            parts.append(f"<context>\n【簡易翻訳】{ctx_text}\n</context>")
        parts.append(f"<response>\nえっとね、{resp_text} っていうことなんだよ！\n</response>")
        return "\n".join(parts)

    return MockInferenceEngine(_responder, model_id=model_id)


class QuickTranslator:
    """Thread-safe lazy Gemma 4 translation helper for the browser handcrafting tool."""

    def __init__(
        self,
        *,
        engine_factory: Callable[[GenerationConfig], InferenceEngine] | None = None,
        default_model: str = "e2b",
    ) -> None:
        self._lock = threading.Lock()
        self._engine_factory = engine_factory or (lambda cfg: MLXInferenceEngine(cfg))
        self._default_model = default_model
        self._engine: InferenceEngine | None = None
        self._loaded_model_id: str | None = None
        self._busy = False

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self._engine is not None,
            "loaded_model": self._loaded_model_id,
            "default_model": self._default_model,
            "busy": self._busy,
            "peak_memory_gb": round(self._engine.peak_memory_gb(), 3)
            if self._engine is not None
            else 0.0,
        }

    def unload(self) -> dict[str, Any]:
        """Release any loaded MLX model from unified memory."""
        with self._lock:
            if self._engine is not None:
                try:
                    self._engine.clear_cache()
                finally:
                    self._engine = None
                    self._loaded_model_id = None
                    gc.collect()
            return self.status()

    def _ensure_engine(
        self,
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        enable_thinking: bool,
        seed: int | None,
    ) -> InferenceEngine:
        resolved = resolve_model_id(model)
        if self._engine is not None and self._loaded_model_id != resolved:
            # Unload previous model before loading a different size on 16GB unified memory.
            try:
                self._engine.clear_cache()
            finally:
                self._engine = None
                self._loaded_model_id = None
                gc.collect()

        if self._engine is None:
            gen_cfg = GenerationConfig(
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                batch_size=2,
                prefill_batch_size=2,
                enable_thinking=enable_thinking,
                seed=seed,
                max_retries=1,
            )
            self._engine = self._engine_factory(gen_cfg)
            self._loaded_model_id = self._engine.model_id
        return self._engine

    def translate_records(
        self,
        records: list[SourceRecord],
        *,
        model: str | None = None,
        style: str = "casual_ja",
        temperature: float = 0.2,
        max_tokens: int = 1024,
        enable_thinking: bool = False,
        seed: int | None = 42,
        max_retries: int = 1,
    ) -> list[QuickTranslationResult]:
        """Translate one or more source records into draft Japanese examples using Gemma 4."""
        if not records:
            return []

        style_preset: StylePreset = load_style_preset(style)
        target_model = model or self._default_model

        with self._lock:
            self._busy = True
            try:
                engine = self._ensure_engine(
                    model=target_model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    enable_thinking=enable_thinking,
                    seed=seed,
                )
                base_messages_list = [build_messages(rec, style_preset) for rec in records]
                t0 = time.perf_counter()
                raw_outputs = engine.generate_batch(
                    base_messages_list,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                base_elapsed = (time.perf_counter() - t0) / max(1, len(records))

                results: list[QuickTranslationResult] = []
                for rec, base_msgs, raw_out in zip(
                    records, base_messages_list, raw_outputs, strict=True
                ):
                    item_elapsed = base_elapsed
                    attempts = 1
                    current_raw = raw_out
                    translated, parse_errors = parse_model_output(current_raw, rec)
                    warnings = (
                        parse_errors
                        if parse_errors
                        else validate_translation(rec, translated)
                    )

                    while warnings and attempts <= max_retries:
                        attempts += 1
                        retry_temp = min(1.2, temperature + 0.15 * (attempts - 1))
                        retry_msgs = _build_retry_messages(base_msgs, current_raw, warnings)
                        rt0 = time.perf_counter()
                        current_raw = engine.generate_batch(
                            [retry_msgs],
                            temperature=retry_temp,
                            max_tokens=max_tokens,
                        )[0]
                        item_elapsed += time.perf_counter() - rt0
                        translated, parse_errors = parse_model_output(current_raw, rec)
                        warnings = (
                            parse_errors
                            if parse_errors
                            else validate_translation(rec, translated)
                        )

                    # Ensure every source field key exists in translated dict for UI convenience.
                    complete_translated: dict[str, str] = {}
                    for field_key in rec.fields:
                        complete_translated[field_key] = translated.get(field_key, "")

                    results.append(
                        QuickTranslationResult(
                            record_id=rec.record_id,
                            translated=complete_translated,
                            warnings=warnings,
                            raw_output=current_raw if warnings else None,
                            model=engine.model_id,
                            style=style_preset.name,
                            attempts=attempts,
                            elapsed_sec=round(item_elapsed, 3),
                        )
                    )

                engine.clear_cache()
                return results
            finally:
                self._busy = False


def _sanitize_filename(name: str) -> str:
    cleaned = _SAFE_FILENAME_RE.sub("_", name.strip()).strip("_")
    return cleaned[:64] or "batch"


class SubmissionStore:
    """File-backed storage for submitted handcrafted example batches and reproducibility logs."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = Path(output_dir)
        self.batches_dir = self.output_dir / "batches"
        self.sessions_path = self.output_dir / "sessions.jsonl"
        self.examples_path = self.output_dir / "handcrafted.jsonl"
        self._lock = threading.Lock()

    def save_submission(
        self,
        request: HandcraftSubmissionRequest,
    ) -> tuple[HandcraftSubmission, SubmissionSummary]:
        if not request.examples:
            raise ValueError("At least one handcrafted example is required to submit.")

        now = datetime.now(UTC)
        created_at = now.isoformat()
        short_id = uuid.uuid4().hex[:8]
        submission_id = f"{now.strftime('%Y%m%dT%H%M%SZ')}_{short_id}"

        norm_spec = DatasetSpec(
            dataset=request.dataset,
            dataset_config=request.dataset_config,
            split=request.split,
            category=request.category,
        ).normalized()

        ds_short = (
            "gsm8k"
            if norm_spec.dataset == "openai/gsm8k"
            else (
                "dolly15k"
                if norm_spec.dataset == "databricks/databricks-dolly-15k"
                else Path(norm_spec.dataset).stem
            )
        )
        seed_part = (
            f"seed{request.sampling.seed}"
            if request.sampling.seed is not None
            else "manual"
        )
        batch_name = request.batch_name.strip() or f"{ds_short}_{norm_spec.split}_{seed_part}"

        # Recompute validation warnings server-side for each example to guarantee consistency.
        validated_examples: list[HandcraftedExample] = []
        for ex in request.examples:
            src_rec = SourceRecord(
                record_id=ex.record_id,
                dataset=ex.dataset,
                split=ex.split,
                index=ex.index,
                fields=ex.source,
                metadata=ex.metadata,
            )
            warnings = validate_translation(src_rec, ex.handcrafted)
            validated_examples.append(ex.model_copy(update={"validation_warnings": warnings}))

        sampling = request.sampling.model_copy(
            update={
                "count": len(validated_examples),
                "resolved_indices": [ex.index for ex in validated_examples],
                "resolved_record_ids": [ex.record_id for ex in validated_examples],
            }
        )

        submission = HandcraftSubmission(
            submission_id=submission_id,
            batch_name=batch_name,
            description=request.description.strip(),
            created_at=created_at,
            dataset=norm_spec.dataset,
            dataset_config=norm_spec.dataset_config,
            split=norm_spec.split,
            category=norm_spec.category,
            style=request.style,
            sampling=sampling,
            examples=validated_examples,
        )

        safe_name = _sanitize_filename(batch_name)
        batch_file = self.batches_dir / f"{submission_id}_{safe_name}.json"

        summary = SubmissionSummary(
            submission_id=submission_id,
            batch_name=batch_name,
            description=submission.description,
            created_at=created_at,
            dataset=submission.dataset,
            dataset_config=submission.dataset_config,
            split=submission.split,
            category=submission.category,
            style=submission.style,
            seed=submission.sampling.seed,
            sampling_mode=submission.sampling.mode,
            count=len(submission.examples),
            record_ids=[ex.record_id for ex in submission.examples],
            indices=[ex.index for ex in submission.examples],
            file_path=str(batch_file),
        )

        with self._lock:
            self.batches_dir.mkdir(parents=True, exist_ok=True)
            tmp_file = batch_file.with_suffix(".json.tmp")
            tmp_file.write_text(submission.model_dump_json(indent=2) + "\n", encoding="utf-8")
            tmp_file.replace(batch_file)

            with self.sessions_path.open("a", encoding="utf-8") as sf:
                sf.write(summary.model_dump_json() + "\n")
                sf.flush()

            with self.examples_path.open("a", encoding="utf-8") as ef:
                for ex in submission.examples:
                    row = {
                        "submission_id": submission.submission_id,
                        "batch_name": submission.batch_name,
                        "batch_description": submission.description,
                        "created_at": submission.created_at,
                        "style": submission.style,
                        "seed": submission.sampling.seed,
                        "sampling_mode": submission.sampling.mode,
                        "sampling_algorithm": submission.sampling.algorithm,
                        "dataset": ex.dataset,
                        "dataset_config": submission.dataset_config,
                        "split": ex.split,
                        "category": submission.category or ex.metadata.get("category"),
                        "record_id": ex.record_id,
                        "index": ex.index,
                        "source": ex.source,
                        "handcrafted": ex.handcrafted,
                        "note": ex.note,
                        "assisted_by_gemma": ex.assisted_by_gemma,
                        "assist_model": ex.assist_model,
                        "assist_style": ex.assist_style,
                        "validation_warnings": ex.validation_warnings,
                        "metadata": ex.metadata,
                    }
                    ef.write(json.dumps(row, ensure_ascii=False) + "\n")
                ef.flush()

        return submission, summary

    def list_submissions(self) -> list[SubmissionSummary]:
        """List submitted sessions sorted newest first."""
        if not self.sessions_path.exists():
            return []
        summaries: list[SubmissionSummary] = []
        with self._lock:
            with self.sessions_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        summaries.append(SubmissionSummary.model_validate_json(line))
                    except Exception:
                        continue
        summaries.reverse()
        return summaries

    def get_submission(self, submission_id: str) -> HandcraftSubmission | None:
        """Load a full persisted submission by ID."""
        if not re.fullmatch(r"[A-Za-z0-9_-]+", submission_id):
            return None
        if not self.batches_dir.is_dir():
            return None
        matches = sorted(self.batches_dir.glob(f"{submission_id}_*.json"))
        if not matches:
            return None
        return HandcraftSubmission.model_validate_json(matches[0].read_text(encoding="utf-8"))
