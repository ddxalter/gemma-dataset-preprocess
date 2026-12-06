"""CLI entrypoint for Gemma 4 dataset translation and style-transfer batch processing."""

from __future__ import annotations

import threading
import webbrowser
from pathlib import Path
from typing import Literal

import typer
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from gemma_dataset_preprocess.exporter import export_dataset, load_unique_ok_records
from gemma_dataset_preprocess.models import (
    DATASET_ALIASES,
    MODEL_PRESETS,
    GenerationConfig,
    ProcessedRecord,
    RunConfig,
    resolve_dataset_name,
    resolve_model_id,
)
from gemma_dataset_preprocess.prompts import BUILTIN_STYLES
from gemma_dataset_preprocess.runner import retry_failed_records, run_batch

app = typer.Typer(
    name="gemma-preprocess",
    help="Gemma 4 (MLX) dataset Japanese translation & style-transfer batch CLI.",
    no_args_is_help=True,
)
console = Console()


def _load_yaml_config(config_file: Path | None) -> RunConfig:
    if config_file is None:
        return RunConfig()
    raw = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
    return RunConfig.model_validate(raw)


def _print_summary(summary) -> None:
    table = Table(title="Batch Run Summary", show_header=False, box=None)
    table.add_row("Dataset", f"{summary.dataset} (split={summary.split})")
    table.add_row("Model", summary.model)
    table.add_row("Style", f"{summary.style} ({summary.prompt_version})")
    table.add_row("Target records", str(summary.total_target))
    table.add_row("Skipped (resumed)", str(summary.skipped_resumed))
    table.add_row("Processed now", str(summary.processed_now))
    table.add_row("Succeeded (now / total)", f"{summary.succeeded_now} / {summary.total_succeeded}")
    table.add_row("Failed (now / total)", f"{summary.failed_now} / {summary.total_failed}")
    table.add_row("Elapsed", f"{summary.elapsed_sec:.2f}s ({summary.records_per_sec:.2f} rec/s)")
    table.add_row("Peak Memory", f"{summary.peak_memory_gb:.3f} GB")
    table.add_row("Output JSONL", summary.output_file)
    console.print(Panel(table, border_style="green" if summary.failed_now == 0 else "yellow"))


@app.command("run")
def run_command(
    config_file: Path | None = typer.Option(
        None, "--config", "-c", help="Optional YAML preset config file."
    ),
    dataset: str | None = typer.Option(
        None,
        "--dataset",
        "-d",
        help="Dataset alias ('gsm8k', 'dolly15k'), HF ID, or local .jsonl path.",
    ),
    dataset_config: str | None = typer.Option(
        None, "--dataset-config", help="HF dataset config name (e.g. 'main' for gsm8k)."
    ),
    split: str | None = typer.Option(None, "--split", help="Dataset split (e.g. train, test)."),
    offset: int | None = typer.Option(None, "--offset", help="Start index offset."),
    limit: int | None = typer.Option(
        None, "--limit", "-n", help="Limit number of records (for prototyping/debugging)."
    ),
    category: str | None = typer.Option(
        None, "--category", help="Filter Dolly-15k by category (e.g. open_qa, closed_qa)."
    ),
    model: str | None = typer.Option(
        None, "--model", "-m", help="Model preset ('e2b', 'e4b') or full HF repo ID."
    ),
    style: str | None = typer.Option(
        None, "--style", "-s", help="Style preset name ('casual_ja', 'polite_ja') or YAML path."
    ),
    output_dir: Path | None = typer.Option(
        None, "--output-dir", "-o", help="Directory for results.jsonl, errors.jsonl, run_meta.json."
    ),
    batch_size: int | None = typer.Option(
        None, "--batch-size", "-b", help="Batch size for mlx_lm.batch_generate (1 = sequential)."
    ),
    max_tokens: int | None = typer.Option(
        None, "--max-tokens", help="Maximum generated tokens per record."
    ),
    temperature: float | None = typer.Option(
        None, "--temperature", help="Sampling temperature (0.0 = greedy)."
    ),
    max_retries: int | None = typer.Option(
        None, "--max-retries", help="Max corrective retries on parse/validation errors."
    ),
    enable_thinking: bool | None = typer.Option(
        None, "--enable-thinking/--no-enable-thinking", help="Toggle Gemma 4 thinking tokens."
    ),
    resume: bool | None = typer.Option(
        None, "--resume/--no-resume", help="Resume from existing results.jsonl."
    ),
    reprocess_errors: bool = typer.Option(
        False, "--reprocess-errors", help="Also re-run record_ids previously recorded in errors.jsonl."
    ),
    save_raw: bool | None = typer.Option(
        None, "--save-raw/--no-save-raw", help="Store raw model output even for successful rows."
    ),
) -> None:
    """Run batch translation & style transfer with automatic checkpointing and resume."""
    cfg = _load_yaml_config(config_file)
    gen_updates: dict = {}
    run_updates: dict = {}

    if dataset is not None:
        run_updates["dataset"] = dataset
    if dataset_config is not None:
        run_updates["dataset_config"] = dataset_config
    if split is not None:
        run_updates["split"] = split
    if offset is not None:
        run_updates["offset"] = offset
    if limit is not None:
        run_updates["limit"] = limit
    if category is not None:
        run_updates["category"] = category
    if style is not None:
        run_updates["style"] = style
    if output_dir is not None:
        run_updates["output_dir"] = output_dir
    if resume is not None:
        run_updates["resume"] = resume
    if save_raw is not None:
        run_updates["save_raw"] = save_raw

    if model is not None:
        gen_updates["model"] = model
    if batch_size is not None:
        gen_updates["batch_size"] = batch_size
        gen_updates["prefill_batch_size"] = min(batch_size, cfg.generation.prefill_batch_size)
    if max_tokens is not None:
        gen_updates["max_tokens"] = max_tokens
    if temperature is not None:
        gen_updates["temperature"] = temperature
    if max_retries is not None:
        gen_updates["max_retries"] = max_retries
    if enable_thinking is not None:
        gen_updates["enable_thinking"] = enable_thinking

    if gen_updates:
        run_updates["generation"] = cfg.generation.model_copy(update=gen_updates)
    if run_updates:
        cfg = cfg.model_copy(update=run_updates)

    console.print(
        f"[bold]Starting batch run[/bold]: dataset=[cyan]{cfg.resolved_dataset}[/cyan] "
        f"split=[cyan]{cfg.split}[/cyan] model=[magenta]{cfg.generation.resolved_model}[/magenta] "
        f"style=[green]{cfg.style}[/green] batch_size=[yellow]{cfg.generation.batch_size}[/yellow] "
        f"output=[blue]{cfg.output_dir}[/blue]"
    )

    summary = run_batch(cfg, reprocess_errors=reprocess_errors, console=console)
    _print_summary(summary)


@app.command("retry-failed")
def retry_failed_command(
    output_dir: Path = typer.Argument(..., help="Run output directory containing errors.jsonl."),
    model: str = typer.Option("e2b", "--model", "-m", help="Model preset or HF ID to use for retry."),
    style: str = typer.Option("casual_ja", "--style", "-s", help="Style preset name or YAML path."),
    batch_size: int = typer.Option(2, "--batch-size", "-b", help="Batch size for retrying."),
    max_tokens: int = typer.Option(1536, "--max-tokens", help="Max generated tokens."),
    temperature: float = typer.Option(0.3, "--temperature", help="Base retry temperature."),
    max_retries: int = typer.Option(2, "--max-retries", help="Corrective retry attempts per item."),
    enable_thinking: bool = typer.Option(
        False, "--enable-thinking/--no-enable-thinking", help="Toggle Gemma 4 thinking tokens."
    ),
) -> None:
    """Retry only failed records in errors.jsonl and promote fixes into results.jsonl."""
    cfg = RunConfig(
        style=style,
        output_dir=output_dir,
        generation=GenerationConfig(
            model=model,
            batch_size=batch_size,
            prefill_batch_size=min(batch_size, 4),
            max_tokens=max_tokens,
            temperature=temperature,
            max_retries=max_retries,
            enable_thinking=enable_thinking,
        ),
    )
    summary = retry_failed_records(output_dir, config=cfg, console=console)
    _print_summary(summary)


@app.command("inspect")
def inspect_command(
    output_dir: Path = typer.Argument(..., help="Run output directory containing results.jsonl."),
    limit: int = typer.Option(3, "--limit", "-n", help="Number of samples to display."),
    show_errors: bool = typer.Option(False, "--errors", help="Inspect errors.jsonl instead."),
) -> None:
    """Preview translated records or failed records side-by-side with sources."""
    target = output_dir / ("errors.jsonl" if show_errors else "results.jsonl")
    if not target.exists():
        console.print(f"[red]File not found:[/red] {target}")
        raise typer.Exit(code=1)

    records: list[ProcessedRecord] = []
    with target.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(ProcessedRecord.model_validate_json(line))

    console.print(f"Showing {min(limit, len(records))} of {len(records)} records from {target}\n")
    for rec in records[:limit]:
        body_lines = [f"[bold]ID:[/bold] {rec.record_id} | [bold]Status:[/bold] {rec.status} | [bold]Attempts:[/bold] {rec.attempts}"]
        if rec.validation_errors:
            body_lines.append(f"[bold red]Errors:[/bold red] {', '.join(rec.validation_errors)}")
        body_lines.append("\n[bold cyan]--- Source ---[/bold cyan]")
        for k, v in rec.source.items():
            if v:
                body_lines.append(f"[dim]{k}:[/dim] {v}")
        body_lines.append("\n[bold green]--- Translated ---[/bold green]")
        for k, v in rec.translated.items():
            if v:
                body_lines.append(f"[bold]{k}:[/bold] {v}")
        console.print(Panel("\n".join(body_lines), border_style="cyan" if rec.status == "ok" else "red"))


@app.command("export")
def export_command(
    output_dir: Path = typer.Argument(..., help="Run output directory containing results.jsonl."),
    destination: Path = typer.Argument(..., help="Output file path (.jsonl or .parquet)."),
    fmt: Literal["jsonl", "parquet"] | None = typer.Option(
        None, "--format", "-f", help="Export format (inferred from extension if omitted)."
    ),
    include_source: bool = typer.Option(
        False, "--include-source", help="Include original English source columns alongside translated ones."
    ),
) -> None:
    """Export deduplicated successful records to clean JSONL or Parquet."""
    inferred_fmt: Literal["jsonl", "parquet"] = (
        fmt
        if fmt is not None
        else ("parquet" if destination.suffix.lower() == ".parquet" else "jsonl")
    )
    count = export_dataset(
        output_dir / "results.jsonl",
        destination,
        fmt=inferred_fmt,
        include_source=include_source,
    )
    console.print(f"[green]Exported {count} records to {destination} ({inferred_fmt})[/green]")


@app.command("list-presets")
def list_presets_command() -> None:
    """Show available model aliases, dataset aliases, and built-in style presets."""
    m_table = Table(title="Model Presets")
    m_table.add_column("Alias", style="cyan")
    m_table.add_column("Hugging Face Repo")
    for k, v in MODEL_PRESETS.items():
        m_table.add_row(k, v)
    console.print(m_table)

    d_table = Table(title="Dataset Aliases")
    d_table.add_column("Alias", style="cyan")
    d_table.add_column("Dataset ID")
    for k, v in sorted(DATASET_ALIASES.items()):
        if k != v:
            d_table.add_row(k, v)
    console.print(d_table)

    s_table = Table(title="Built-in Styles")
    s_table.add_column("Style", style="green")
    s_table.add_column("Description")
    for name, preset in BUILTIN_STYLES.items():
        s_table.add_row(name, preset.description)
    console.print(s_table)


@app.command("stats")
def stats_command(
    output_dir: Path = typer.Argument(..., help="Run output directory."),
) -> None:
    """Show completion counts and run metadata for an output directory."""
    meta_path = output_dir / "run_meta.json"
    results_path = output_dir / "results.jsonl"
    ok_count = len(load_unique_ok_records(results_path)) if results_path.exists() else 0
    console.print(f"[bold]Unique OK records:[/bold] {ok_count}")
    if meta_path.exists():
        console.print(Panel(meta_path.read_text(encoding="utf-8").strip(), title="run_meta.json"))
    else:
        console.print("[yellow]No run_meta.json found.[/yellow]")


@app.command("handcraft")
def handcraft_command(
    host: str = typer.Option("127.0.0.1", "--host", help="Host interface to bind."),
    port: int = typer.Option(8765, "--port", "-p", help="Port for the local browser tool."),
    output_dir: Path = typer.Option(
        Path("outputs/handcrafted"),
        "--output-dir",
        "-o",
        help="Directory to save submitted handcrafted example batches and seed logs.",
    ),
    dataset: str = typer.Option(
        "gsm8k",
        "--dataset",
        "-d",
        help="Default dataset ('gsm8k', 'dolly15k', or local .jsonl path).",
    ),
    dataset_config: str | None = typer.Option(
        None, "--dataset-config", help="Default HF dataset config (e.g. 'main' for gsm8k)."
    ),
    split: str = typer.Option("train", "--split", help="Default dataset split."),
    style: str = typer.Option("casual_ja", "--style", "-s", help="Default style preset."),
    model: str = typer.Option(
        "e2b", "--model", "-m", help="Default Gemma model preset for quick translation ('e2b' or 'e4b')."
    ),
    open_browser: bool = typer.Option(
        True, "--open/--no-open", help="Automatically open the tool in your default web browser."
    ),
    mock_engine: bool = typer.Option(
        False,
        "--mock-engine",
        help="Use a fast mock translation engine instead of loading MLX weights (for UI dry-runs).",
    ),
    verbose: bool = typer.Option(False, "--verbose", help="Log HTTP requests to stderr."),
) -> None:
    """Launch the local browser UI for creating human handcrafted examples."""
    from gemma_dataset_preprocess.handcraft import QuickTranslator, create_mock_handcraft_engine
    from gemma_dataset_preprocess.web_server import HandcraftAppContext, create_handcraft_server

    translator = (
        QuickTranslator(
            engine_factory=lambda cfg: create_mock_handcraft_engine(cfg.resolved_model),
            default_model=model,
        )
        if mock_engine
        else QuickTranslator(default_model=model)
    )

    context = HandcraftAppContext(
        output_dir=output_dir,
        default_dataset=dataset,
        default_dataset_config=dataset_config,
        default_split=split,
        default_style=style,
        default_model=model,
        translator=translator,
        verbose=verbose,
    )

    server = create_handcraft_server(host, port, context=context)
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}"

    info_table = Table(show_header=False, box=None)
    info_table.add_row("URL", f"[bold cyan]{url}[/bold cyan]")
    info_table.add_row("Default Dataset", f"{resolve_dataset_name(dataset)} (split={split})")
    info_table.add_row(
        "Gemma Assist Model",
        f"{resolve_model_id(model)}{' [mock]' if mock_engine else ' (lazy load)'}",
    )
    info_table.add_row("Default Style", style)
    info_table.add_row("Output Directory", str(output_dir))
    console.print(
        Panel(
            info_table,
            title="Gemma Handcraft Studio",
            subtitle="Press Ctrl+C to stop",
            border_style="cyan",
        )
    )

    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopping Gemma Handcraft Studio...[/yellow]")
    finally:
        server.server_close()
        translator.unload()


__all__ = ["app", "resolve_dataset_name", "resolve_model_id"]
