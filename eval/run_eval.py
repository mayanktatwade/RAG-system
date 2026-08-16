"""
RAG Evaluation Runner
=====================
Runs the full golden eval set through the RAG pipeline, scores every answer,
and produces:
  - eval/results/eval_YYYYMMDD_HHMMSS.json  — raw per-question results
  - eval/results/scores.csv                  — appended history row
  - eval/results/report.html                 — rich visual HTML report

Usage::

    # Full eval
    python eval/run_eval.py

    # CI mode: exits 1 if any metric falls below threshold
    python eval/run_eval.py --fail-on-regression

    # Quick smoke: first N questions only
    python eval/run_eval.py --questions 5

    # Skip LLM judge (faster, cheaper)
    python eval/run_eval.py --no-llm-judge
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

# ── Path setup ────────────────────────────────────────────────────────────────
EVAL_DIR     = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Keep CLI output clean: suppress INFO/DEBUG logging to stderr
# (Can still override with LOG_LEVEL=DEBUG env var)
if "LOG_LEVEL" not in os.environ:
    os.environ["LOG_LEVEL"] = "WARNING"

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.table import Table
from rich import box

from src.config import settings
from src.pipeline import RAGPipeline
from eval.metrics import (
    recall_at_k, reciprocal_rank, compute_mrr,
    answer_contains, refusal_correct, citation_correct,
    llm_correctness_score,
)

app     = typer.Typer(name="run_eval", add_completion=False)
console = Console()

RESULTS_DIR    = EVAL_DIR / "results"
GOLDEN_SET     = EVAL_DIR / "golden_set.json"
THRESHOLDS     = EVAL_DIR / "thresholds.json"
SCORES_CSV     = RESULTS_DIR / "scores.csv"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_golden(path: Path, limit: Optional[int]) -> list:
    with open(path) as f:
        data = json.load(f)
    if limit:
        data = data[:limit]
    return data


def _load_thresholds(path: Path) -> dict:
    with open(path) as f:
        t = json.load(f)
    t.pop("_comment", None)
    return t


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


# ─────────────────────────────────────────────────────────────────────────────
# Per-question scorer
# ─────────────────────────────────────────────────────────────────────────────

def score_one(
    q: dict,
    pipeline: RAGPipeline,
    use_llm_judge: bool,
    judge_provider: str,
) -> dict:
    """Run a single golden-set question through the pipeline and score it."""
    t0 = time.perf_counter()
    try:
        answer = pipeline.query(q["question"])
        elapsed = time.perf_counter() - t0

        retrieved_sources = [c.source for c in answer.all_chunks]
        cited_sources     = [c.source for c in answer.citations]

        r_at_5 = recall_at_k(retrieved_sources, q["expected_sources"], k=5)
        rr     = reciprocal_rank(retrieved_sources, q["expected_sources"])
        a_cont = answer_contains(answer.text, q["expected_answer_contains"])
        ref_ok = refusal_correct(answer.refused, q["should_refuse"])
        cit_ok = citation_correct(cited_sources, q["expected_sources"], q["should_refuse"])

        if use_llm_judge:
            llm_score, llm_reason = llm_correctness_score(
                question      = q["question"],
                answer_text   = answer.text,
                expected_facts= q["expected_answer_contains"],
                should_refuse = q["should_refuse"],
                provider      = judge_provider,
            )
        else:
            llm_score, llm_reason = -1.0, "skipped"

        return {
            "id":               q["id"],
            "category":         q["category"],
            "question":         q["question"],
            "should_refuse":    q["should_refuse"],
            "answer":           answer.text,
            "refused":          answer.refused,
            "retrieved_sources":retrieved_sources,
            "cited_sources":    cited_sources,
            "recall_at_5":      round(r_at_5, 4),
            "rr":               round(rr, 4),
            "answer_contains":  round(a_cont, 4),
            "refusal_correct":  ref_ok,
            "citation_correct": round(cit_ok, 4),
            "llm_score":        round(llm_score, 4),
            "llm_reason":       llm_reason,
            "elapsed_s":        round(elapsed, 2),
            "error":            None,
        }

    except Exception as exc:
        return {
            "id":               q["id"],
            "category":         q["category"],
            "question":         q["question"],
            "should_refuse":    q["should_refuse"],
            "answer":           "",
            "refused":          False,
            "retrieved_sources":[],
            "cited_sources":    [],
            "recall_at_5":      0.0,
            "rr":               0.0,
            "answer_contains":  0.0,
            "refusal_correct":  False,
            "citation_correct": 0.0,
            "llm_score":        0.0,
            "llm_reason":       "",
            "elapsed_s":        round(time.perf_counter() - t0, 2),
            "error":            str(exc),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Aggregate scoring
# ─────────────────────────────────────────────────────────────────────────────

def aggregate(results: List[dict], use_llm_judge: bool) -> dict:
    n = len(results)
    if n == 0:
        return {}

    recall_scores     = [r["recall_at_5"]     for r in results]
    rr_scores         = [r["rr"]              for r in results]
    contains_scores   = [r["answer_contains"] for r in results]
    refusal_corrects  = [r["refusal_correct"] for r in results]
    citation_scores   = [r["citation_correct"]for r in results]
    llm_scores        = [r["llm_score"]       for r in results if r["llm_score"] >= 0]

    agg = {
        "n":                    n,
        "recall_at_5":          round(sum(recall_scores) / n, 4),
        "mrr":                  round(compute_mrr(rr_scores), 4),
        "answer_contains_rate": round(sum(contains_scores) / n, 4),
        "refusal_accuracy":     round(sum(1 for x in refusal_corrects if x) / n, 4),
        "citation_accuracy":    round(sum(citation_scores) / n, 4),
        "llm_correctness":      round(sum(llm_scores) / len(llm_scores), 4) if llm_scores else -1.0,
        "avg_latency_s":        round(sum(r["elapsed_s"] for r in results) / n, 2),
        "errors":               sum(1 for r in results if r["error"]),
    }
    return agg


# ─────────────────────────────────────────────────────────────────────────────
# Output: CSV history
# ─────────────────────────────────────────────────────────────────────────────

CSV_FIELDS = [
    "timestamp", "commit",
    "recall_at_5", "mrr", "answer_contains_rate",
    "refusal_accuracy", "citation_accuracy", "llm_correctness",
    "avg_latency_s", "n", "errors", "passed",
]

def _append_csv(scores: dict, commit: str, passed: bool) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_header = not SCORES_CSV.exists()
    with open(SCORES_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            w.writeheader()
        w.writerow({
            "timestamp":            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "commit":               commit,
            "recall_at_5":          scores["recall_at_5"],
            "mrr":                  scores["mrr"],
            "answer_contains_rate": scores["answer_contains_rate"],
            "refusal_accuracy":     scores["refusal_accuracy"],
            "citation_accuracy":    scores["citation_accuracy"],
            "llm_correctness":      scores["llm_correctness"],
            "avg_latency_s":        scores["avg_latency_s"],
            "n":                    scores["n"],
            "errors":               scores["errors"],
            "passed":               passed,
        })


# ─────────────────────────────────────────────────────────────────────────────
# Output: Terminal table
# ─────────────────────────────────────────────────────────────────────────────

def _print_summary(scores: dict, thresholds: dict, passed: bool) -> None:
    table = Table(
        title="📊 Eval Results",
        box=box.ROUNDED,
        show_header=True,
        header_style="bold cyan",
        border_style="dim",
    )
    table.add_column("Metric",    style="white", min_width=22)
    table.add_column("Score",     justify="right", min_width=8)
    table.add_column("Threshold", justify="right", min_width=10)
    table.add_column("Status",    justify="center", min_width=8)

    metric_display = {
        "recall_at_5":          "Recall@5",
        "mrr":                  "MRR",
        "answer_contains_rate": "Answer Key Facts",
        "refusal_accuracy":     "Refusal Accuracy",
        "citation_accuracy":    "Citation Accuracy",
        "llm_correctness":      "LLM Correctness",
    }

    for key, label in metric_display.items():
        score     = scores.get(key, -1.0)
        threshold = thresholds.get(key, 0.0)
        if score < 0:
            table.add_row(label, "[dim]skipped[/dim]", f"{threshold:.2f}", "[dim]—[/dim]")
            continue
        ok     = score >= threshold
        status = "[bold green]✓ PASS[/bold green]" if ok else "[bold red]✗ FAIL[/bold red]"
        score_color = "green" if ok else "red"
        table.add_row(
            label,
            f"[{score_color}]{score:.4f}[/{score_color}]",
            f"{threshold:.2f}",
            status,
        )

    console.print()
    console.print(table)

    info_color = "green" if passed else "red"
    console.print(
        f"\n[bold {info_color}]{'✓ All thresholds passed' if passed else '✗ One or more thresholds failed'}[/bold {info_color}] "
        f"| n={scores['n']} | errors={scores['errors']} | avg_latency={scores['avg_latency_s']:.1f}s"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Output: HTML report
# ─────────────────────────────────────────────────────────────────────────────

def _generate_html_report(
    results: List[dict],
    scores: dict,
    thresholds: dict,
    passed: bool,
    commit: str,
    timestamp: str,
) -> Path:
    """Generate a rich self-contained HTML report."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    metric_display = {
        "recall_at_5":          "Recall@5",
        "mrr":                  "MRR",
        "answer_contains_rate": "Answer Key Facts",
        "refusal_accuracy":     "Refusal Accuracy",
        "citation_accuracy":    "Citation Accuracy",
        "llm_correctness":      "LLM Correctness",
    }

    # ── Score cards HTML ─────────────────────────────────────────────────────
    cards_html = ""
    for key, label in metric_display.items():
        score = scores.get(key, -1.0)
        thresh = thresholds.get(key, 0.0)
        if score < 0:
            color = "#64748b"; status = "Skipped"; bar_pct = 0
        elif score >= thresh:
            color = "#10b981"; status = "PASS"; bar_pct = int(score * 100)
        elif score >= thresh - 0.05:
            color = "#f59e0b"; status = "NEAR"; bar_pct = int(score * 100)
        else:
            color = "#ef4444"; status = "FAIL"; bar_pct = int(score * 100)
        cards_html += f"""
        <div class="score-card">
          <div class="score-label">{label}</div>
          <div class="score-value" style="color:{color}">{score:.4f}</div>
          <div class="score-bar-bg"><div class="score-bar-fill" style="width:{bar_pct}%;background:{color}"></div></div>
          <div class="score-thresh">threshold: {thresh:.2f}</div>
          <div class="score-status" style="color:{color}; font-weight:700">{status}</div>
        </div>"""

    # ── Per-question table HTML ───────────────────────────────────────────────
    rows_html = ""
    for r in results:
        ref_icon = "✓" if r["refusal_correct"] else "✗"
        ref_col  = "#10b981" if r["refusal_correct"] else "#ef4444"
        llm_val  = f"{r['llm_score']:.2f}" if r["llm_score"] >= 0 else "—"
        cat_colors = {
            "factual": "#6366f1", "multi_chunk": "#06b6d4",
            "refusal": "#f59e0b", "ambiguous":   "#8b5cf6",
        }
        cat_color = cat_colors.get(r["category"], "#64748b")
        answer_excerpt = (r["answer"] or "")[:200].replace("<", "&lt;").replace(">", "&gt;")
        rows_html += f"""
        <tr>
          <td><span style="font-size:11px;color:#94a3b8">{r['id']}</span></td>
          <td><span style="font-size:11px;background:{cat_color}22;color:{cat_color};
              border:1px solid {cat_color}44;border-radius:4px;padding:1px 6px">{r['category']}</span></td>
          <td style="max-width:240px;font-size:12px">{r['question']}</td>
          <td style="font-size:11px;color:#94a3b8;max-width:260px">{answer_excerpt}{'…' if len(r['answer'])>200 else ''}</td>
          <td style="text-align:center;color:{'#10b981' if r['recall_at_5']==1 else '#ef4444'}">{r['recall_at_5']:.2f}</td>
          <td style="text-align:center;color:{'#10b981' if r['answer_contains']>=0.5 else '#ef4444'}">{r['answer_contains']:.2f}</td>
          <td style="text-align:center;color:{ref_col}">{ref_icon}</td>
          <td style="text-align:center;color:{'#10b981' if r['citation_correct']>=0.5 else '#64748b'}">{r['citation_correct']:.2f}</td>
          <td style="text-align:center">{llm_val}</td>
          <td style="text-align:center;color:#64748b;font-size:11px">{r['elapsed_s']:.1f}s</td>
        </tr>"""

    overall_color = "#10b981" if passed else "#ef4444"
    overall_label = "ALL THRESHOLDS PASSED" if passed else "THRESHOLDS FAILED"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RAG Eval Report — {timestamp}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:'Inter',sans-serif;background:#0d0d1a;color:#e2e8f0;padding:2rem;line-height:1.6}}
  .header{{margin-bottom:2rem}}
  .header h1{{font-size:1.8rem;font-weight:700;
    background:linear-gradient(135deg,#a78bfa,#60a5fa);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent}}
  .header .meta{{color:#64748b;font-size:13px;margin-top:0.3rem}}
  .overall-badge{{display:inline-block;padding:4px 16px;border-radius:20px;
    font-size:12px;font-weight:700;letter-spacing:.05em;
    background:{overall_color}22;border:1px solid {overall_color}44;
    color:{overall_color};margin-top:0.8rem}}
  .cards{{display:flex;flex-wrap:wrap;gap:1rem;margin-bottom:2rem}}
  .score-card{{background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.07);
    border-radius:12px;padding:1rem 1.2rem;min-width:160px;flex:1}}
  .score-label{{font-size:11px;color:#64748b;text-transform:uppercase;letter-spacing:.08em;margin-bottom:.3rem}}
  .score-value{{font-size:1.6rem;font-weight:700;margin-bottom:.4rem}}
  .score-bar-bg{{background:rgba(255,255,255,.06);border-radius:3px;height:4px;margin-bottom:.3rem}}
  .score-bar-fill{{height:4px;border-radius:3px;transition:width .3s}}
  .score-thresh{{font-size:10px;color:#475569}}
  .score-status{{font-size:11px;margin-top:.2rem}}
  .section-title{{font-size:.75rem;color:#64748b;text-transform:uppercase;
    letter-spacing:.1em;font-weight:600;margin-bottom:1rem}}
  table{{width:100%;border-collapse:collapse;font-size:12px;background:rgba(255,255,255,.02);
    border:1px solid rgba(255,255,255,.06);border-radius:10px;overflow:hidden}}
  th{{background:rgba(255,255,255,.05);color:#94a3b8;font-weight:600;
    padding:.6rem .8rem;text-align:left;font-size:11px;letter-spacing:.05em}}
  td{{padding:.55rem .8rem;border-top:1px solid rgba(255,255,255,.04);vertical-align:top}}
  tr:hover td{{background:rgba(255,255,255,.02)}}
  .footer{{margin-top:2rem;font-size:11px;color:#334155;text-align:center}}
</style>
</head>
<body>
<div class="header">
  <h1>RAG Evaluation Report</h1>
  <div class="meta">
    Timestamp: {timestamp} &nbsp;|&nbsp; Commit: {commit} &nbsp;|&nbsp;
    Questions: {scores['n']} &nbsp;|&nbsp; Avg latency: {scores['avg_latency_s']:.1f}s &nbsp;|&nbsp;
    Errors: {scores['errors']}
  </div>
  <div class="overall-badge">{overall_label}</div>
</div>

<div class="section-title">Score Summary</div>
<div class="cards">{cards_html}</div>

<div class="section-title" style="margin-top:1rem">Per-Question Breakdown</div>
<table>
<thead>
<tr>
  <th>ID</th><th>Category</th><th>Question</th><th>Answer</th>
  <th>Recall@5</th><th>Facts</th><th>Refusal</th><th>Citation</th>
  <th>LLM Judge</th><th>Latency</th>
</tr>
</thead>
<tbody>{rows_html}</tbody>
</table>

<div class="footer">
  Generated by eval/run_eval.py &nbsp;·&nbsp; RAG System Phase 3
</div>
</body>
</html>"""

    out_path = RESULTS_DIR / "report.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# Main CLI
# ─────────────────────────────────────────────────────────────────────────────

@app.command()
def main(
    questions: Optional[int] = typer.Option(
        None, "--questions", "-n",
        help="Limit to first N questions (quick smoke test).",
    ),
    fail_on_regression: bool = typer.Option(
        False, "--fail-on-regression",
        help="Exit code 1 if any metric falls below threshold (CI mode).",
    ),
    no_llm_judge: bool = typer.Option(
        False, "--no-llm-judge",
        help="Skip LLM-as-judge scoring (faster, no extra API calls).",
    ),
    judge_provider: str = typer.Option(
        None, "--judge-provider",
        help="LLM provider for judge ('groq', 'openai', 'anthropic'). Default: from settings.",
    ),
) -> None:
    """Run the golden eval set through the RAG pipeline and report metrics."""
    console.rule("[bold cyan]RAG System — Phase 3 Evaluation[/bold cyan]")
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ts_file   = datetime.now().strftime("%Y%m%d_%H%M%S")
    commit    = _git_commit()

    _judge_provider = judge_provider or settings.llm_provider
    use_llm_judge   = not no_llm_judge

    # Load eval set and thresholds
    golden    = _load_golden(GOLDEN_SET, questions)
    thresholds = _load_thresholds(THRESHOLDS)
    console.print(f"[dim]Questions: {len(golden)} | Judge: {'LLM (' + _judge_provider + ')' if use_llm_judge else 'disabled'} | Commit: {commit}[/dim]")
    console.print()

    # Init pipeline once
    with console.status("[bold green]Initialising pipeline (loading models)…[/bold green]"):
        pipeline = RAGPipeline()

    # Run eval
    results: List[dict] = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Evaluating…", total=len(golden))
        for q in golden:
            progress.update(task, description=f"[dim]{q['id']}[/dim] {q['question'][:55]}…")
            result = score_one(q, pipeline, use_llm_judge, _judge_provider)
            results.append(result)
            progress.advance(task)

    # Aggregate
    scores = aggregate(results, use_llm_judge)

    # Check thresholds
    failed_metrics = []
    for key, threshold in thresholds.items():
        if key not in scores:
            continue
        score = scores[key]
        if score < 0:
            continue  # skipped (llm judge disabled)
        if score < threshold:
            failed_metrics.append(f"{key}={score:.4f} < {threshold}")

    passed = len(failed_metrics) == 0

    # Print terminal summary
    _print_summary(scores, thresholds, passed)
    if failed_metrics:
        console.print(f"\n[bold red]Failed:[/bold red] {', '.join(failed_metrics)}")

    # Save raw results JSON
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = RESULTS_DIR / f"eval_{ts_file}.json"
    with open(raw_path, "w") as f:
        json.dump({
            "timestamp": timestamp,
            "commit": commit,
            "scores": scores,
            "thresholds": thresholds,
            "passed": passed,
            "results": results,
        }, f, indent=2)
    console.print(f"\n[dim]Raw results → {raw_path}[/dim]")

    # Append CSV history
    _append_csv(scores, commit, passed)
    console.print(f"[dim]Scores history → {SCORES_CSV}[/dim]")

    # Generate HTML report
    report_path = _generate_html_report(results, scores, thresholds, passed, commit, timestamp)
    console.print(f"[dim]HTML report  → {report_path}[/dim]")

    # CI gate
    if fail_on_regression and not passed:
        console.print("\n[bold red]CI gate: FAILING BUILD (--fail-on-regression)[/bold red]")
        raise SystemExit(1)

    console.print("\n[bold green]✓ Eval complete![/bold green]")


if __name__ == "__main__":
    app()
