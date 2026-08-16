"""
Custom Metrics Aggregator
=========================
Aggregates per-query raw results into system-level summary metrics:

  - Recall@5        : fraction of expected sources found in top-5 retrieved chunks
  - MRR             : Mean Reciprocal Rank across the query set
  - Refusal Accuracy: correct refusal behaviour (yes/no match with should_refuse)
  - Citation Accuracy: fraction of expected sources correctly cited
  - Latency p50/p95 : percentile latencies across all queries
  - Faithfulness    : mean RAGAS faithfulness score
  - Answer Relevancy: mean RAGAS answer relevancy score
  - Context Precision: mean RAGAS context precision score
  - Context Recall  : mean RAGAS context recall score

Writes results to benchmark/results/scores.csv (one row per system per run).
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

# Path setup
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT))

from benchmark.benchmark_config import SCORES_CSV, RAW_OUTPUTS_DIR


# ─────────────────────────────────────────────────────────────────────────────
# Rule-based helpers (no LLM calls)
# ─────────────────────────────────────────────────────────────────────────────

def _recall_at_k(retrieved_sources: list[str], expected_sources: list[str], k: int = 5) -> float:
    if not expected_sources:
        return 1.0
    top_k = set(retrieved_sources[:k])
    hits  = sum(1 for s in expected_sources if s in top_k)
    return hits / len(expected_sources)


def _reciprocal_rank(retrieved_sources: list[str], expected_sources: list[str]) -> float:
    if not expected_sources:
        return 1.0
    for rank, src in enumerate(retrieved_sources, start=1):
        if src in expected_sources:
            return 1.0 / rank
    return 0.0


def _refusal_correct(answer_refused: bool, should_refuse: bool) -> bool:
    return answer_refused == should_refuse


def _citation_correct(cited_sources: list[str], expected_sources: list[str], should_refuse: bool) -> float:
    if should_refuse:
        return 1.0 if not cited_sources else 0.0
    if not expected_sources:
        return 1.0
    cited_set = set(cited_sources)
    hits = sum(1 for s in expected_sources if s in cited_set)
    return hits / len(expected_sources)


def _percentile(values: list[float], pct: float) -> float:
    """Simple percentile via linear interpolation."""
    if not values:
        return 0.0
    sorted_v = sorted(values)
    idx = (pct / 100.0) * (len(sorted_v) - 1)
    lo, hi = int(idx), min(int(idx) + 1, len(sorted_v) - 1)
    frac = idx - lo
    return sorted_v[lo] + frac * (sorted_v[hi] - sorted_v[lo])


# ─────────────────────────────────────────────────────────────────────────────
# Main aggregator
# ─────────────────────────────────────────────────────────────────────────────

def compute_system_scores(
    system_name: str,
    results: list[dict],
    golden_index: dict[str, dict],
) -> dict:
    """
    Aggregate per-query results into system-level metric dict.

    Args:
        system_name:  e.g. "naive_rag", "langchain_rag", "my_system"
        results:      List of query result dicts (from any runner)
        golden_index: Dict[question_id -> golden_set row] (from prepared dataset)

    Returns:
        dict with all aggregate metrics, ready to write as a CSV row.
    """
    recall_scores: list[float]     = []
    rr_scores: list[float]         = []
    refusal_correct_list: list[bool] = []
    citation_scores: list[float]   = []
    latencies: list[float]         = []

    # RAGAS-equivalent (already computed per-query in run_benchmark.py)
    faith_scores: list[float]      = []
    relevancy_scores: list[float]  = []
    precision_scores: list[float]  = []
    recall_ragas_scores: list[float] = []

    for r in results:
        q_id    = r.get("id", "")
        golden  = golden_index.get(q_id, {})
        exp_src = golden.get("expected_sources", [])
        should_refuse = golden.get("should_refuse", False)

        retrieved_srcs = r.get("sources", [])
        refused        = r.get("refused", False)

        recall_scores.append(_recall_at_k(retrieved_srcs, exp_src))
        rr_scores.append(_reciprocal_rank(retrieved_srcs, exp_src))
        refusal_correct_list.append(_refusal_correct(refused, should_refuse))
        citation_scores.append(_citation_correct(retrieved_srcs, exp_src, should_refuse))
        latencies.append(r.get("latency_s", 0.0))

        # RAGAS scores (pre-computed)
        ragas = r.get("ragas_scores", {})
        if ragas:
            faith_scores.append(ragas.get("faithfulness", 0.0))
            relevancy_scores.append(ragas.get("answer_relevancy", 0.0))
            precision_scores.append(ragas.get("context_precision", 0.0))
            recall_ragas_scores.append(ragas.get("context_recall", 0.0))

    def _mean(lst):
        return round(statistics.mean(lst), 4) if lst else 0.0

    n = len(results)
    return {
        "system":            system_name,
        "timestamp":         datetime.now(timezone.utc).isoformat(),
        "n_questions":       n,
        "recall_at_5":       _mean(recall_scores),
        "mrr":               _mean(rr_scores),
        "refusal_accuracy":  round(sum(refusal_correct_list) / n, 4) if n else 0.0,
        "citation_accuracy": _mean(citation_scores),
        "latency_p50_s":     round(_percentile(latencies, 50), 3),
        "latency_p95_s":     round(_percentile(latencies, 95), 3),
        # RAGAS-equivalent
        "faithfulness":      _mean(faith_scores) if faith_scores else "N/A",
        "answer_relevancy":  _mean(relevancy_scores) if relevancy_scores else "N/A",
        "context_precision": _mean(precision_scores) if precision_scores else "N/A",
        "context_recall":    _mean(recall_ragas_scores) if recall_ragas_scores else "N/A",
    }


# ─────────────────────────────────────────────────────────────────────────────
# CSV writer
# ─────────────────────────────────────────────────────────────────────────────

_CSV_FIELDNAMES = [
    "system", "timestamp", "n_questions",
    "recall_at_5", "mrr", "refusal_accuracy", "citation_accuracy",
    "latency_p50_s", "latency_p95_s",
    "faithfulness", "answer_relevancy", "context_precision", "context_recall",
]


def append_scores_csv(scores: dict) -> None:
    """Append a scores row to benchmark/results/scores.csv."""
    SCORES_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = not SCORES_CSV.exists()

    with open(SCORES_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDNAMES, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(scores)


def load_raw_results(system_name: str) -> list[dict]:
    """Load raw result JSON for a system from benchmark/results/raw_outputs/."""
    fpath = RAW_OUTPUTS_DIR / f"{system_name}_results.json"
    if not fpath.exists():
        return []
    with open(fpath, encoding="utf-8") as f:
        return json.load(f)
