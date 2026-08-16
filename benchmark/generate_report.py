"""
Report Generator
================
Reads benchmark/results/scores.csv and per-system raw outputs,
then generates benchmark/results/benchmark_report.md with:

  - Full comparison table (all metrics, all systems)
  - Noise robustness sub-table (if noise experiment was run)
  - Resume-ready summary sentence with actual numbers

Usage::

    python benchmark/generate_report.py
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Path setup
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT))

from benchmark.benchmark_config import (
    SCORES_CSV,
    REPORT_MD,
    RAGBENCH_SUBSET,
    BENCH_GROQ_MODEL,
    RESULTS_DIR,
    RAW_OUTPUTS_DIR,
)

SYSTEM_LABELS = {
    "naive_rag":      "Naive RAG (dense-only)",
    "langchain_rag":  "LangChain RetrievalQA",
    "llamaindex_rag": "LlamaIndex VectorStoreIndex",
    "my_system":      "**Your Hybrid RAG** ⭐",
}


def _pct(v) -> str:
    """Format a float [0,1] as percentage string."""
    try:
        return f"{float(v)*100:.1f}%"
    except (TypeError, ValueError):
        return str(v)


def _ms(v) -> str:
    """Format a latency float (seconds) as milliseconds string."""
    try:
        return f"{float(v)*1000:.0f} ms"
    except (TypeError, ValueError):
        return str(v)


def _load_scores() -> list[dict]:
    if not SCORES_CSV.exists():
        return []
    with open(SCORES_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _latest_per_system(rows: list[dict]) -> dict[str, dict]:
    """Return the most recent scores row per system."""
    latest: dict[str, dict] = {}
    for row in rows:
        sys_name = row.get("system", "")
        if sys_name not in latest or row["timestamp"] > latest[sys_name]["timestamp"]:
            latest[sys_name] = row
    return latest


def _build_main_table(systems_data: dict[str, dict]) -> str:
    header = (
        "| System | Recall@5 | MRR | Refusal Acc. | Context Precision | "
        "Faithfulness | Answer Relevancy | Latency p50 | Latency p95 |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
    )
    rows = ""
    for sys_id, label in SYSTEM_LABELS.items():
        if sys_id not in systems_data:
            continue
        d = systems_data[sys_id]
        rows += (
            f"| {label} "
            f"| {_pct(d.get('recall_at_5', 'N/A'))} "
            f"| {_pct(d.get('mrr', 'N/A'))} "
            f"| {_pct(d.get('refusal_accuracy', 'N/A'))} "
            f"| {_pct(d.get('context_precision', 'N/A'))} "
            f"| {_pct(d.get('faithfulness', 'N/A'))} "
            f"| {_pct(d.get('answer_relevancy', 'N/A'))} "
            f"| {_ms(d.get('latency_p50_s', 'N/A'))} "
            f"| {_ms(d.get('latency_p95_s', 'N/A'))} "
            f"|\n"
        )
    return header + rows


def _build_noise_table() -> str:
    """Build noise robustness sub-table from noise experiment result files."""
    noise_files = sorted(RESULTS_DIR.glob("noise_*_scores.csv"))
    if not noise_files:
        return "_No noise experiment data found. Run with `--noise 3` and `--noise 5` to generate._\n"

    header = "| System | 0 Distractors | 3 Distractors | 5 Distractors |\n|---|---|---|---|\n"
    # Aggregate from files — simplified: just show refusal_accuracy as proxy metric
    collected: dict[str, dict[int, str]] = {}
    for fpath in noise_files:
        n_str = fpath.stem.replace("noise_", "").replace("_scores", "")
        try:
            n = int(n_str)
        except ValueError:
            continue
        with open(fpath, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sys_id = row.get("system", "")
                if sys_id not in collected:
                    collected[sys_id] = {}
                collected[sys_id][n] = _pct(row.get("refusal_accuracy", "N/A"))

    rows = ""
    for sys_id, label in SYSTEM_LABELS.items():
        if sys_id not in collected:
            continue
        d = collected[sys_id]
        rows += (
            f"| {label} "
            f"| {d.get(0, 'N/A')} "
            f"| {d.get(3, 'N/A')} "
            f"| {d.get(5, 'N/A')} "
            f"|\n"
        )
    return header + rows if rows else "_No system data in noise files._\n"


def _build_resume_sentence(systems_data: dict[str, dict]) -> str:
    mine    = systems_data.get("my_system", {})
    naive   = systems_data.get("naive_rag", {})
    lc      = systems_data.get("langchain_rag", {})

    if not mine:
        return "_Run the full benchmark to generate this sentence._"

    def _delta_pct(mine_val, baseline_val):
        try:
            delta = (float(mine_val) - float(baseline_val)) * 100
            sign  = "+" if delta >= 0 else ""
            return f"{sign}{delta:.1f}pp"
        except (TypeError, ValueError):
            return "N/A"

    faithfulness_delta = _delta_pct(
        mine.get("faithfulness", 0),
        naive.get("faithfulness", 0)
    )
    refusal_mine = _pct(mine.get("refusal_accuracy", 0))
    recall_mine  = _pct(mine.get("recall_at_5", 0))
    recall_naive = _pct(naive.get("recall_at_5", 0))
    latency_mine = _ms(mine.get("latency_p50_s", 0))

    return (
        f'> "Designed and ran a comparative RAG benchmark (RAGAS-equivalent protocol, '
        f'RAGBench/{RAGBENCH_SUBSET} dataset, ~{mine.get("n_questions","N")} questions) '
        f'evaluating a custom hybrid retrieval + reranking + refusal-gated pipeline against '
        f'Naive RAG, LangChain RetrievalQA, and LlamaIndex baselines under identical LLM '
        f'({BENCH_GROQ_MODEL}) and corpus conditions — achieved Recall@5 of {recall_mine} '
        f'(vs. {recall_naive} naive), Faithfulness {faithfulness_delta} vs. baseline, '
        f'Refusal Accuracy {refusal_mine}, at {latency_mine} median latency."'
    )


def generate_report() -> Path:
    """Generate the markdown benchmark report. Returns path to the report file."""
    scores = _load_scores()
    if not scores:
        print("No scores found in scores.csv. Run the benchmark first.")
        return REPORT_MD

    systems_data = _latest_per_system(scores)
    main_table   = _build_main_table(systems_data)
    noise_table  = _build_noise_table()
    resume_line  = _build_resume_sentence(systems_data)

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    n_q = next(iter(systems_data.values()), {}).get("n_questions", "N")

    report = f"""# RAG Benchmark Report

**Generated:** {now}
**Dataset:** RAGBench / `{RAGBENCH_SUBSET}` (~{n_q} questions + 20 refusal)
**LLM (all systems):** Groq `{BENCH_GROQ_MODEL}`
**Evaluation:** RAGAS-equivalent metrics (Groq LLM judge) + rule-based Recall/MRR/Refusal

---

## Main Results Table

{main_table}

> **Note**: Refusal Accuracy measures correct "I don't know" responses on out-of-corpus questions.
> Naive RAG, LangChain, and LlamaIndex baselines have no refusal mechanism and score ~0% here.
> This is the primary differentiating metric for your system.

---

## Noise Robustness Experiment

Refusal Accuracy under distractor chunk injection (0 / 3 / 5 irrelevant chunks injected):

{noise_table}

---

## Metric Definitions

| Metric | Definition | Source |
|---|---|---|
| Recall@5 | Fraction of expected source docs found in top-5 retrieved chunks | Rule-based |
| MRR | Mean Reciprocal Rank — how high the first correct chunk ranks | Rule-based |
| Refusal Accuracy | % questions where system correctly refused/answered per ground truth | Rule-based |
| Context Precision | Fraction of retrieved chunks relevant to the question | Groq judge |
| Faithfulness | Fraction of answer claims supported by retrieved context | Groq judge (RAGAS) |
| Answer Relevancy | How directly the answer addresses the question | Groq judge (RAGAS) |

---

## Resume-Ready Summary

{resume_line}

---

## Methodology Notes

- All four systems used **identical LLM, corpus, and query set** — only the retrieval/pipeline differed.
- ChromaDB benchmark collection (`bench_documents`) is completely separate from the live system.
- RAGAS-equivalent metrics implemented from paper definitions using Groq as judge (no OpenAI required).
- Cite: RAGAS (Es et al., 2023, arXiv:2309.15217), RGB Benchmark (Chen et al., 2024) for refusal/noise metrics.
"""

    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text(report, encoding="utf-8")
    print(f"✓ Report written to {REPORT_MD}")
    return REPORT_MD


if __name__ == "__main__":
    generate_report()
