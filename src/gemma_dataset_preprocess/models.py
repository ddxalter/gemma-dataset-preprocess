"""Data schemas and model configuration presets."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

MODEL_PRESETS: dict[str, str] = {
    "e2b": "mlx-community/gemma-4-e2b-it-4bit",
    "e4b": "mlx-community/gemma-4-e4b-it-4bit",
}

DATASET_ALIASES: dict[str, str] = {
    "gsm8k": "openai/gsm8k",
    "openai/gsm8k": "openai/gsm8k",
    "dolly": "databricks/databricks-dolly-15k",
    "dolly15k": "databricks/databricks-dolly-15k",
    "dolly-15k": "databricks/databricks-dolly-15k",
    "databricks/databricks-dolly-15k": "databricks/databricks-dolly-15k",
}


def resolve_model_id(model: str) -> str:
    """Resolve a short alias ('e2b', 'e4b') to a Hugging Face model ID."""
    return MODEL_PRESETS.get(model.strip().lower(), model.strip())


def resolve_dataset_name(dataset: str) -> str:
    """Resolve a short alias ('gsm8k', 'dolly15k') to a canonical dataset ID."""
    return DATASET_ALIASES.get(dataset.strip().lower(), dataset.strip())


class GenerationConfig(BaseModel):
    """Inference and sampling parameters for Gemma 4 on MLX."""

    model: str = Field(
        default="e2b",
        description="Model preset ('e2b', 'e4b') or full Hugging Face repo ID.",
    )
    max_tokens: int = Field(default=1024, ge=32, le=8192)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    min_p: float = Field(default=0.0, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.05, ge=1.0, le=2.0)
    batch_size: int = Field(
        default=4,
        ge=1,
        le=64,
        description="Concurrent sequences processed in batch_generate (1 = sequential).",
    )
    prefill_batch_size: int = Field(default=4, ge=1, le=32)
    prefill_step_size: int = Field(default=1024, ge=128, le=4096)
    enable_thinking: bool = Field(
        default=False,
        description="Enable Gemma 4 internal thinking tokens (disabled by default for speed).",
    )
    seed: int | None = Field(default=42)
    max_retries: int = Field(
        default=2,
        ge=0,
        le=10,
        description="Number of single-item retries on parse or validation failure.",
    )
    retry_temperature_step: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Temperature increment added per retry attempt.",
    )
    clear_cache_every: int = Field(
        default=8,
        ge=1,
        description="Call mx.clear_cache() every N chunks to keep 16GB unified memory healthy.",
    )

    @property
    def resolved_model(self) -> str:
        return resolve_model_id(self.model)


class RunConfig(BaseModel):
    """Full configuration for a dataset preprocessing batch run."""

    dataset: str = Field(default="gsm8k")
    dataset_config: str | None = Field(default=None)
    split: str = Field(default="train")
    offset: int = Field(default=0, ge=0)
    limit: int | None = Field(default=None, ge=1)
    category: str | None = Field(
        default=None,
        description="Optional category filter (for databricks-dolly-15k).",
    )
    style: str = Field(default="casual_ja")
    output_dir: Path = Field(default=Path("outputs/run"))
    resume: bool = Field(default=True)
    save_raw: bool = Field(default=False)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)

    @property
    def resolved_dataset(self) -> str:
        return resolve_dataset_name(self.dataset)


class SourceRecord(BaseModel):
    """Normalized source record loaded from a dataset."""

    record_id: str
    dataset: str
    split: str
    index: int
    fields: dict[str, str]
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProcessedRecord(BaseModel):
    """Result record written to JSONL during batch execution."""

    record_id: str
    dataset: str
    split: str
    index: int
    status: Literal["ok", "failed"]
    source: dict[str, str]
    translated: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    validation_errors: list[str] = Field(default_factory=list)
    attempts: int = 1
    raw_output: str | None = None
    model: str
    prompt_version: str
    style: str
    elapsed_sec: float = 0.0


class RunSummary(BaseModel):
    """Aggregate metrics saved to run_meta.json."""

    dataset: str
    dataset_config: str | None
    split: str
    model: str
    style: str
    prompt_version: str
    total_target: int
    skipped_resumed: int
    processed_now: int
    succeeded_now: int
    failed_now: int
    total_succeeded: int
    total_failed: int
    elapsed_sec: float
    records_per_sec: float
    peak_memory_gb: float
    output_file: str
    errors_file: str
