"""
Benchmark Configuration
=======================
Self-contained config for the benchmark suite.
Reads API keys from the shared .env but uses benchmark-specific
paths/collections so the live RAG system is never touched.

No import from src.config — fully isolated.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# ── Sys.path fix ──────────────────────────────────────────────────────────────
# When scripts inside benchmark/ are run directly (e.g. run_benchmark.py),
# Python adds the benchmark/ directory to sys.path[0]. This causes
# `benchmark/datasets/__init__.py` to shadow the HuggingFace `datasets`
# library, breaking `sentence_transformers` which does `from datasets import Dataset`.
# Solution: strip the benchmark/ dir from sys.path before any library imports.
_HERE = Path(__file__).resolve().parent   # benchmark/
_benchmark_dir_str = str(_HERE)
sys.path = [p for p in sys.path if p != _benchmark_dir_str]

# ── Load shared .env (API keys only — read-only) ──────────────────────────────
# Walk up from this file to find the project root .env
_HERE = Path(__file__).resolve().parent          # benchmark/
_ROOT = _HERE.parent                              # project root
load_dotenv(_ROOT / ".env", override=False)

# ── Benchmark-specific paths (separate from live system) ─────────────────────
BENCH_DIR        = _HERE
BENCH_DATA_DIR   = BENCH_DIR / "data"
BENCH_CHROMA_PATH = BENCH_DATA_DIR / "chroma_bench"
BENCH_COLLECTION  = "bench_documents"

DATASETS_DIR     = BENCH_DIR / "datasets"
CORPUS_DIR       = DATASETS_DIR / "corpus"
CACHE_DIR        = DATASETS_DIR / "cache"
PREPARED_DATASET = DATASETS_DIR / "ragbench_prepared.json"

RESULTS_DIR      = BENCH_DIR / "results"
RAW_OUTPUTS_DIR  = RESULTS_DIR / "raw_outputs"
SCORES_CSV       = RESULTS_DIR / "scores.csv"
REPORT_MD        = RESULTS_DIR / "benchmark_report.md"

# ── RAGBench dataset settings ─────────────────────────────────────────────────
RAGBENCH_DATASET  = "rungalileo/ragbench"
RAGBENCH_SUBSET   = "covidqa"          # alternatives: techqa, finqa, etc.
RAGBENCH_SPLIT    = "test"
RAGBENCH_MAX_QUESTIONS = 150

# ── LLM settings (Groq — no OpenAI required) ─────────────────────────────────
BENCH_LLM_PROVIDER = "groq"
# Primary key (whitespace stripped — .env may have leading spaces after '=')
BENCH_GROQ_API_KEY  = os.getenv("GROQ_API_KEY",  "").strip()
BENCH_GROQ_API_KEY2 = os.getenv("GROQ_API_KEY2", "").strip()
BENCH_GROQ_API_KEY3 = os.getenv("GROQ_API_KEY3", "").strip()
# All available keys for rotation (non-empty only)
BENCH_GROQ_API_KEYS = [k for k in [BENCH_GROQ_API_KEY, BENCH_GROQ_API_KEY2, BENCH_GROQ_API_KEY3] if k]
BENCH_GROQ_MODEL   = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
BENCH_LLM_MAX_TOKENS = 1024
BENCH_LLM_TEMPERATURE = 0.1

# ── Embedding settings ───────────────────────────────────────────────────────
# Use CUDA if available, otherwise fall back to CPU
# The main system's EMBED_DEVICE from .env is intentionally ignored here.
BENCH_EMBED_MODEL  = os.getenv("EMBED_MODEL", "BAAI/bge-base-en-v1.5")
try:
    import torch
    BENCH_EMBED_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    BENCH_EMBED_DEVICE = "cpu"

# ── Retrieval settings ────────────────────────────────────────────────────────
BENCH_TOP_K = 5

# ── Noise injection settings ──────────────────────────────────────────────────
NOISE_LEVELS = [0, 3, 5]   # number of distractor chunks to inject per experiment

# ── Validate essential config ─────────────────────────────────────────────────
def validate_config() -> list[str]:
    """Return a list of missing/invalid config items. Empty = all good."""
    errors = []
    if not BENCH_GROQ_API_KEYS:
        errors.append(
            "No Groq API keys found. Set GROQ_API_KEY (and optionally "
            "GROQ_API_KEY2, GROQ_API_KEY3) in .env"
        )
    else:
        import logging as _log
        _log.getLogger(__name__).info(
            "Groq key pool: %d key(s) available for rotation.",
            len(BENCH_GROQ_API_KEYS),
        )
    return errors


if __name__ == "__main__":
    # Quick config check
    errs = validate_config()
    if errs:
        print("[FAIL] Config errors:")
        for e in errs:
            print(f"   * {e}")
    else:
        print("[OK] Benchmark config valid")
        print(f"   Chroma path  : {BENCH_CHROMA_PATH}")
        print(f"   Collection   : {BENCH_COLLECTION}")
        print(f"   LLM provider : {BENCH_LLM_PROVIDER}")
        print(f"   LLM model    : {BENCH_GROQ_MODEL}")
        print(f"   Embed model  : {BENCH_EMBED_MODEL}")
        print(f"   RAGBench     : {RAGBENCH_DATASET} / {RAGBENCH_SUBSET}")

