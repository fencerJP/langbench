"""CLI entrypoint for LangBench."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from langbench.backends.llama_cpp import LlamaCppClient
from langbench.consensus import fill_dataset_gaps
from langbench.dataset_builder import (
    DEFAULT_DATA_DIR,
    DEFAULT_MANIFEST_DIR,
    build_unified_corpus,
    generate_manifests,
)
from langbench.download import DEFAULT_DATABANK_DIR, download_all
from langbench.judge import judge_predictions_file
from langbench.languages import ALL_ISOS
from langbench.prompts import (
    PROMPT_TEMPLATES,
    build_track1_messages,
    detect_adapter_name,
    parse_track1_response,
)
from langbench.report import summarize_model, write_report
from langbench.runner import rescore_predictions, run_benchmark

app = typer.Typer(help="LangBench: Non-English-pivoted many-to-many translation benchmark.")
console = Console()


@app.callback()
def main() -> None:
    """LangBench CLI."""


@app.command()
def download(
    out: Path = typer.Option(DEFAULT_DATABANK_DIR, "--out", help="Destination databank directory."),
) -> None:
    """Download base FLORES, NTREX-128, and WMT24++ datasets for all 14 languages."""
    console.print(f"[bold]Downloading base datasets to:[/bold] {out}")
    summary = download_all(out)

    for name in ("flores", "ntrex", "wmt24pp"):
        info = summary[name]
        table = Table(title=f"{name.upper()} ({info['repo']})")
        table.add_column("ISO")
        table.add_column("Rows", justify="right")
        for iso, cnt in info["row_counts"].items():
            table.add_row(iso, str(cnt))
        console.print(table)

    bq = summary["bouquet_check"]
    if bq["accessible"]:
        console.print(f"[green]Optional BOUQuET accessible ({bq['file_count']} files).[/green]")
    else:
        console.print(
            "[yellow]Notice: facebook/bouquet is gated/unavailable; continuing with complete "
            "ungated FLORES, NTREX-128, and WMT24++ datasets.[/yellow]"
        )


@app.command("build-manifests")
def build_manifests(
    databank: Path = typer.Option(DEFAULT_DATABANK_DIR, "--databank", help="Base dataset folder."),
    out_dir: Path = typer.Option(DEFAULT_DATA_DIR, "--out-dir", help="Output data directory."),
    seed: int = typer.Option(20261203, "--seed", help="Deterministic sampling seed."),
) -> None:
    """Build unified 14-way corpus and smoke/fast/full evaluation manifests."""
    unified_path = out_dir / "unified_nway.jsonl"
    records = build_unified_corpus(databank_dir=databank, out_jsonl=unified_path)
    console.print(f"[green]Built unified 14-way corpus:[/green] {len(records)} items -> {unified_path}")

    summary = generate_manifests(records, manifest_dir=out_dir / "manifests", seed=seed)
    table = Table(title="Generated Evaluation Manifests")
    table.add_column("Tier")
    table.add_column("Total Prompts", justify="right")
    table.add_column("Track 1", justify="right")
    table.add_column("Track 2 (3-way)", justify="right")
    table.add_column("Track 3 (Hard)", justify="right")
    table.add_column("Target Evals", justify="right")
    for tier, stats in summary.items():
        table.add_row(
            tier,
            str(stats["total_prompts"]),
            str(stats["track1_prompts"]),
            str(stats["track2_prompts"]),
            str(stats.get("track3_prompts", 0)),
            str(stats["total_target_evals"]),
        )
    console.print(table)


@app.command("fill-gaps")
def fill_gaps(
    input_jsonl: Path = typer.Argument(..., help="Incomplete N-way JSONL file."),
    output_jsonl: Path = typer.Argument(..., help="Output JSONL with consensus-filled references."),
    model_paths: list[Path] = typer.Option(..., "--model", help="At least 3 GGUF model paths for MBR consensus."),
    ngl: Optional[int] = typer.Option(None, "--ngl", help="Override -ngl for all models."),
) -> None:
    """Fill missing references in an incomplete parallel dataset via multi-model chrF++ MBR consensus."""
    if len(model_paths) < 3:
        raise typer.BadParameter("Provide at least 3 --model paths for consensus merging.")

    # Load all items first, then query each model sequentially so only 1 model runs at a time.
    rows = [json.loads(line) for line in input_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Collect needed (row_idx, anchor_iso, anchor_text, tgt_iso)
    candidates_per_gap: dict[tuple[int, str], dict[str, str]] = {}
    gap_anchors: dict[tuple[int, str], tuple[str, str]] = {}
    for idx, rec in enumerate(rows):
        trans = rec.get("translations", {})
        avail = [iso for iso in trans if trans[iso].strip()]
        if not avail:
            continue
        non_en = [iso for iso in avail if iso != "en"]
        anchor_iso = non_en[0] if non_en else avail[0]
        for tgt in ALL_ISOS:
            if not trans.get(tgt, "").strip():
                key = (idx, tgt)
                gap_anchors[key] = (anchor_iso, trans[anchor_iso])
                candidates_per_gap[key] = {}

    if not gap_anchors:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        output_jsonl.write_text(input_jsonl.read_text(encoding="utf-8"), encoding="utf-8")
        console.print("[green]No gaps found; copied input directly.[/green]")
        return

    for mp in model_paths:
        adapter = detect_adapter_name(mp.name)
        with LlamaCppClient(model_path=mp, adapter=adapter, ngl=ngl) as client:
            for key, (_, anchor_text) in gap_anchors.items():
                _, tgt = key
                msgs = build_track1_messages(anchor_text, tgt, adapter=adapter)
                res = client.chat(msgs, max_tokens=512, temperature=0.0)
                candidates_per_gap[key][mp.stem] = parse_track1_response(res.text)

    def _lookup_fn(model_name: str):
        # Match by anchor_text + tgt via precomputed dictionary
        by_pair = {
            (gap_anchors[k][1], k[1]): candidates_per_gap[k][model_name]
            for k in gap_anchors
        }
        return lambda text, _src, tgt: by_pair[(text, tgt)]

    translators = {mp.stem: _lookup_fn(mp.stem) for mp in model_paths}
    stats = fill_dataset_gaps(
        input_jsonl=input_jsonl,
        output_jsonl=output_jsonl,
        target_isos=list(ALL_ISOS),
        model_translators=translators,
        min_models=3,
    )
    console.print(f"[green]Consensus complete:[/green] {stats}")


@app.command("list-templates")
def list_templates() -> None:
    """List available prompt templates, aliases, thinking defaults, and supported models."""
    table = Table(title="Available Prompt Templates")
    table.add_column("Template (--template)")
    table.add_column("Aliases")
    table.add_column("Thinking Off Default")
    table.add_column("System Role")
    table.add_column("Example Models")
    for spec in PROMPT_TEMPLATES.values():
        table.add_row(
            spec.name,
            ", ".join(spec.aliases),
            "yes" if spec.disable_thinking_default else "no",
            "yes" if spec.uses_system_role else "no",
            spec.example_models,
        )
    console.print(table)


@app.command()
def run(
    tier: str = typer.Option("smoke", "--tier", help="Manifest tier: smoke, fast, or full."),
    model: Optional[Path] = typer.Option(None, "--model", help="Path to local GGUF model."),
    base_url: Optional[str] = typer.Option(None, "--base-url", help="External OpenAI-compatible server URL."),
    name: Optional[str] = typer.Option(None, "--name", help="Model label in reports."),
    template: Optional[str] = typer.Option(
        None, "--template", "--adapter", help="Prompt template name or alias (see list-templates)."
    ),
    disable_thinking: Optional[bool] = typer.Option(
        None,
        "--disable-thinking/--enable-thinking",
        help="Override --reasoning off / --reasoning-budget 0 on llama-server.",
    ),
    no_system_prompt: bool = typer.Option(
        False, "--no-system-prompt", help="Flatten system instructions into the user turn."
    ),
    ngl: Optional[int] = typer.Option(None, "--ngl", help="Override -ngl GPU layer count."),
    threads: int = typer.Option(8, "--threads", help="CPU threads for llama-server."),
    ctx_size: int = typer.Option(4096, "--ctx-size", help="Context size for llama-server."),
    limit: Optional[int] = typer.Option(None, "--limit", help="Limit total manifest prompts."),
    max_per_track: Optional[int] = typer.Option(
        None, "--max-per-track", help="Limit prompts per track (balanced T1/T2/T3 slice)."
    ),
    out: Optional[Path] = typer.Option(None, "--out", help="Output JSONL path."),
    manifest_dir: Path = typer.Option(DEFAULT_MANIFEST_DIR, "--manifest-dir", help="Manifest directory."),
) -> None:
    """Run LangBench evaluation against a local GGUF model or running server."""
    if model is None and base_url is None:
        raise typer.BadParameter("Provide either --model or --base-url.")

    manifest_path = manifest_dir / f"{tier}.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}. Run build-manifests first.")

    model_label = name or (model.stem if model else "external-server")
    out_jsonl = out or Path("results") / f"{tier}_{model_label}.jsonl"
    records = run_benchmark(
        manifest_path=manifest_path,
        out_jsonl=out_jsonl,
        model_path=model,
        base_url=base_url,
        model_label=model_label,
        adapter=template,
        ngl=ngl,
        ctx_size=ctx_size,
        threads=threads,
        limit=limit,
        max_per_track=max_per_track,
        disable_thinking=disable_thinking,
        no_system_prompt=no_system_prompt,
    )
    summary = summarize_model(records)
    console.print(f"[bold green]Finished {model_label}[/bold green] -> {out_jsonl}")
    console.print_json(data=summary)


@app.command()
def rescore(
    jsonl_path: Path = typer.Argument(..., help="Existing prediction JSONL file to rescore in-place."),
) -> None:
    """Re-parse raw_response and re-compute metrics for an existing results JSONL."""
    records = rescore_predictions(jsonl_path)
    summary = summarize_model(records)
    console.print(f"[green]Rescored {len(records)} items -> {jsonl_path}[/green]")
    console.print_json(data=summary)


@app.command()
def judge(
    jsonl_paths: list[Path] = typer.Argument(..., help="One or more prediction JSONL files to score."),
    model: Optional[Path] = typer.Option(None, "--model", help="Path to local judge GGUF model."),
    base_url: Optional[str] = typer.Option(None, "--base-url", help="External OpenAI-compatible judge server URL."),
    api_key_file: Optional[Path] = typer.Option(None, "--api-key-file", help="Path to Bearer API key file."),
    remote_model: Optional[str] = typer.Option(
        None, "--remote-model", help="Model ID for remote API (defaults to google/gemini-4-hydrogen with --api-key-file)."
    ),
    judge_name: Optional[str] = typer.Option(None, "--judge-name", help="Explicit judge model name recorded in results."),
    adapter: str = typer.Option("qwen_nothink", "--adapter", help="Judge model prompt adapter."),
    ngl: Optional[int] = typer.Option(None, "--ngl", help="Override -ngl GPU layer count."),
    threads: int = typer.Option(8, "--threads", help="CPU threads for llama-server."),
    concurrency: int = typer.Option(1, "--concurrency", help="Concurrent judge API requests (use 8 for OpenRouter)."),
    limit: Optional[int] = typer.Option(None, "--limit", help="Limit number of items to judge per file."),
    max_per_track: Optional[int] = typer.Option(
        None, "--max-per-track", help="Limit judged items per track per file."
    ),
) -> None:
    """Run MQM semantic adequacy & fluency scoring and record judge attribution."""
    if model is None and base_url is None:
        raise typer.BadParameter("Provide either --model or --base-url.")
    api_key = api_key_file.read_text(encoding="utf-8").strip() if api_key_file else None
    effective_remote_model = remote_model or ("google/gemini-4-hydrogen" if api_key_file else None)
    resolved_name = judge_name or (
        f"{effective_remote_model} (OpenRouter)" if effective_remote_model else (model.stem if model else "external-judge")
    )
    with LlamaCppClient(
        model_path=model,
        base_url=base_url,
        adapter=adapter,
        ngl=ngl,
        threads=threads,
        ctx_size=2048,
        api_key=api_key,
        remote_model=effective_remote_model,
    ) as client:
        for jp in jsonl_paths:
            stats = judge_predictions_file(
                jp,
                client=client,
                judge_model_name=resolved_name,
                limit=limit,
                max_per_track=max_per_track,
                concurrency=concurrency,
            )
            console.print(f"[green]Judge scoring complete ({resolved_name}):[/green] {stats}")


@app.command()
def report(
    results: list[Path] = typer.Argument(..., help="Result JSONL files to compare."),
    out_md: Path = typer.Option(Path("results/report.md"), "--out-md", help="Output Markdown path."),
    out_json: Optional[Path] = typer.Option(Path("results/report.json"), "--out-json", help="Output JSON path."),
    title: str = typer.Option("LangBench Translation Accuracy Report", "--title", help="Report title."),
) -> None:
    """Generate a comparative Markdown and JSON leaderboard report from result files."""
    summaries = write_report(results, out_md=out_md, out_json=out_json, title=title)
    console.print(f"[green]Wrote report for {len(summaries)} models -> {out_md}[/green]")
