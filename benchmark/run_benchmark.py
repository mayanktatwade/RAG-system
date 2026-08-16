"""
Benchmark Orchestrator
======================
Main CLI that runs the full comparative RAG benchmark:
  1. Loads the prepared dataset (benchmark/datasets/ragbench_prepared.json)
  2. Runs selected systems on all (or N) questions
  3. Optionally runs RAGAS-equivalent LLM scoring
  4. Writes raw outputs + scores.csv
  5. Generates benchmark_report.md

Usage::

    # Full benchmark, all 4 systems
    python benchmark/run_benchmark.py

    # Smoke test: 5 questions, 2 systems, no LLM judge
    python benchmark/run_benchmark.py --questions 5 --systems naive,mine --no-llm-judge

    # All systems, noise experiment with 3 distractors
    python benchmark/run_benchmark.py --systems naive,langchain,llamaindex,mine --noise 3

    # Just re-generate report from existing raw outputs
    python benchmark/run_benchmark.py --report-only
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# Force UTF-8 output on Windows (avoids cp1252 crash with Rich/unicode chars)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from rich import box

# Path setup
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT))

# Suppress noisy INFO logs from embedding/retrieval libs
if "LOG_LEVEL" not in os.environ:
    os.environ["LOG_LEVEL"] = "WARNING"

from benchmark.benchmark_config import (
    PREPARED_DATASET,
    RAW_OUTPUTS_DIR,
    SCORES_CSV,
    REPORT_MD,
    RESULTS_DIR,
    validate_config,
)
from benchmark.score_custom import compute_system_scores, append_scores_csv
from benchmark.generate_report import generate_report

logging.basicConfig(level=logging.WARNING)
app     = typer.Typer(name="run_benchmark", add_completion=False)
console = Console()

# ── System registry ───────────────────────────────────────────────────────────

AVAILABLE_SYSTEMS = {
    "naive":       ("naive_rag",      "benchmark.systems.run_naive_rag"),
    "langchain":   ("langchain_rag",  "benchmark.systems.run_langchain_rag"),
    "llamaindex":  ("llamaindex_rag", "benchmark.systems.run_llamaindex_rag"),
    "mine":        ("my_system",      "benchmark.systems.run_my_system"),
}

SYSTEM_LABELS = {
    "naive_rag":      "Naive RAG",
    "langchain_rag":  "LangChain",
    "llamaindex_rag": "LlamaIndex",
    "my_system":      "Your Hybrid RAG",
}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_dataset(limit: Optional[int]) -> tuple[list[dict], dict[str, dict]]:
    """Load prepared dataset. Returns (questions, index_by_id)."""
    if not PREPARED_DATASET.exists():
        console.print(
            f"[red]❌ Dataset not found: {PREPARED_DATASET}[/red]\n"
            "Run first: python benchmark/datasets/prepare_dataset.py"
        )
        raise typer.Exit(1)

    with open(PREPARED_DATASET, encoding="utf-8") as f:
        questions = json.load(f)

    if limit:
        questions = questions[:limit]

    golden_index = {q["id"]: q for q in questions}
    return questions, golden_index


def _resolve_systems(systems_str: str) -> list[tuple[str, str]]:
    """Parse comma-separated system keys into [(system_name, module_path)]."""
    keys = [s.strip().lower() for s in systems_str.split(",")]
    resolved = []
    for k in keys:
        if k not in AVAILABLE_SYSTEMS:
            console.print(f"[red]Unknown system: {k!r}. Available: {list(AVAILABLE_SYSTEMS)}[/red]")
            raise typer.Exit(1)
        resolved.append(AVAILABLE_SYSTEMS[k])
    return resolved


def _import_runner(module_path: str):
    """Dynamically import a system runner module and return its run_query fn."""
    import importlib
    mod = importlib.import_module(module_path)
    return mod.run_query


def _run_system(
    system_name: str,
    module_path: str,
    questions: list[dict],
    noise_n: int,
    golden_index: dict[str, dict],
    run_llm_judge: bool,
) -> list[dict]:
    """Run a single system on all questions. Returns list of result dicts."""
    from benchmark.score_ragas_equiv import score_result

    try:
        run_query = _import_runner(module_path)
    except ImportError as e:
        console.print(f"[red]❌ Could not import {system_name}: {e}[/red]")
        console.print("[yellow]   Install missing packages: pip install -r benchmark/requirements.txt[/yellow]")
        return []

    results: list[dict] = []

    label = SYSTEM_LABELS.get(system_name, system_name)
    with Progress(
        SpinnerColumn(),
        TextColumn(f"[cyan]{label}[/cyan] {{task.description}}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("running queries…", total=len(questions))

        for q in questions:
            progress.update(task, description=f"Q{q['id']}: {q['question'][:50]}…")
            try:
                result = run_query(q["question"])
                result["id"] = q["id"]

                # RAGAS-equivalent scoring
                expected_sources = golden_index.get(q["id"], {}).get("expected_sources", [])
                ragas = score_result(result, expected_sources, run_llm_judge=run_llm_judge)
                result["ragas_scores"] = ragas

                results.append(result)
            except Exception as exc:
                console.print(f"[red]   Error on Q{q['id']}: {exc}[/red]")
                results.append({
                    "id":        q["id"],
                    "system":    system_name,
                    "question":  q["question"],
                    "answer":    f"ERROR: {exc}",
                    "sources":   [],
                    "chunks":    [],
                    "latency_s": 0.0,
                    "refused":   False,
                    "ragas_scores": {},
                })
            progress.advance(task)

    return results


def _save_raw_results(system_name: str, results: list[dict]) -> Path:
    """Save raw results JSON for a system."""
    RAW_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    fpath = RAW_OUTPUTS_DIR / f"{system_name}_results.json"
    with open(fpath, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return fpath


def _print_summary_table(all_scores: list[dict]) -> None:
    """Print a Rich table of system scores to the console."""
    table = Table(
        title="Benchmark Results Summary",
        box=box.ROUNDED,
        show_lines=True,
    )
    table.add_column("System",           style="bold cyan", no_wrap=True)
    table.add_column("Recall@5",         justify="center")
    table.add_column("MRR",              justify="center")
    table.add_column("Refusal Acc.",     justify="center")
    table.add_column("Faithfulness",     justify="center")
    table.add_column("Ans. Relevancy",   justify="center")
    table.add_column("p50 Latency",      justify="center")

    for s in all_scores:
        def _p(v):
            try: return f"{float(v)*100:.1f}%"
            except: return str(v)
        def _ms(v):
            try: return f"{float(v)*1000:.0f}ms"
            except: return str(v)

        table.add_row(
            SYSTEM_LABELS.get(s["system"], s["system"]),
            _p(s.get("recall_at_5")),
            _p(s.get("mrr")),
            _p(s.get("refusal_accuracy")),
            _p(s.get("faithfulness")),
            _p(s.get("answer_relevancy")),
            _ms(s.get("latency_p50_s")),
        )

    console.print(table)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

@app.command()
def main(
    systems: str = typer.Option(
        "naive,mine",
        "--systems", "-s",
        help="Comma-separated systems: naive, langchain, llamaindex, mine",
    ),
    questions: Optional[int] = typer.Option(
        None,
        "--questions", "-n",
        help="Limit to first N questions (omit for full dataset)",
    ),
    noise: int = typer.Option(
        0,
        "--noise",
        help="Number of distractor chunks to inject for noise experiment (0 = disabled)",
    ),
    no_llm_judge: bool = typer.Option(
        False,
        "--no-llm-judge",
        help="Skip LLM-based RAGAS metrics (faster, no API calls for scoring)",
    ),
    report_only: bool = typer.Option(
        False,
        "--report-only",
        help="Skip running systems — just re-generate report from existing outputs",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Re-run all systems even if raw output files already exist",
    ),
) -> None:
    """
    Run the RAG comparative benchmark.

    All systems use the same benchmark ChromaDB collection (bench_documents)
    and the same Groq LLM — only the retrieval/pipeline differs.
    The live RAG system's data/chroma collection is never touched.
    """
    console.rule("[bold cyan]RAG Benchmarking Suite[/bold cyan]")

    # Validate config
    errs = validate_config()
    if errs:
        for e in errs:
            console.print(f"[red]❌ {e}[/red]")
        raise typer.Exit(1)

    # Report-only mode
    if report_only:
        console.print("[cyan]Generating report from existing scores…[/cyan]")
        generate_report()
        console.print(f"[green]✓ Report written to {REPORT_MD}[/green]")
        return

    # Load dataset
    dataset, golden_index = _load_dataset(questions)
    console.print(
        f"[bold]Dataset:[/bold] {len(dataset)} questions "
        f"(refusal={sum(1 for q in dataset if q.get('should_refuse'))})"
    )

    # Resolve systems
    selected = _resolve_systems(systems)
    console.print(f"[bold]Systems:[/bold] {[s[0] for s in selected]}")
    console.print(f"[bold]LLM judge:[/bold] {'disabled (--no-llm-judge)' if no_llm_judge else 'Groq ' + __import__('benchmark.benchmark_config', fromlist=['BENCH_GROQ_MODEL']).BENCH_GROQ_MODEL}")
    if noise > 0:
        console.print(f"[bold]Noise experiment:[/bold] {noise} distractor chunks")
    console.print()

    # Noise context setup
    from benchmark.noise_injection import noise_context

    all_scores: list[dict] = []

    # Helper to run all systems (optionally inside noise context)
    def _run_all_in_context(noise_n: int = 0, noise_suffix: str = "") -> None:
        for sys_name, mod_path in selected:
            raw_fpath = RAW_OUTPUTS_DIR / f"{sys_name}{noise_suffix}_results.json"
            if raw_fpath.exists() and not force:
                console.print(
                    f"[yellow]ℹ {raw_fpath.name} already exists — skipping "
                    f"(use --force to re-run)[/yellow]"
                )
                with open(raw_fpath, encoding="utf-8") as f:
                    results = json.load(f)
            else:
                results = _run_system(
                    sys_name, mod_path, dataset, noise_n, golden_index,
                    run_llm_judge=not no_llm_judge,
                )
                # Save with noise suffix if applicable
                _save_raw_results(sys_name + noise_suffix, results)

            if results:
                scores = compute_system_scores(sys_name, results, golden_index)
                all_scores.append(scores)
                # Save to scores CSV (different file for noise experiments)
                if noise_suffix:
                    noise_csv = RESULTS_DIR / f"noise_{noise_n}_scores.csv"
                    import csv as _csv
                    noise_csv.parent.mkdir(parents=True, exist_ok=True)
                    write_header = not noise_csv.exists()
                    with open(noise_csv, "a", newline="", encoding="utf-8") as f:
                        fieldnames = list(scores.keys())
                        w = _csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                        if write_header:
                            w.writeheader()
                        w.writerow(scores)
                else:
                    append_scores_csv(scores)

    # Run baseline (no noise)
    console.print("[bold underline]Phase 1: Standard benchmark[/bold underline]")
    _run_all_in_context(noise_n=0)

    # Run noise experiment if requested
    if noise > 0:
        console.print(f"\n[bold underline]Phase 2: Noise experiment ({noise} distractors)[/bold underline]")
        with noise_context(noise):
            _run_all_in_context(noise_n=noise, noise_suffix=f"_noise{noise}")

    # Print summary
    console.print()
    if all_scores:
        _print_summary_table(all_scores)

    # Generate report
    console.print()
    generate_report()
    console.print(f"\n[bold green]✓ Benchmark complete! Report: {REPORT_MD}[/bold green]")


if __name__ == "__main__":
    app()
