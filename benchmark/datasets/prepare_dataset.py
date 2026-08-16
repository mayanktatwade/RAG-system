"""
Dataset Preparation — RAGBench (covidqa subset)
===============================================
Downloads the public RAGBench dataset from HuggingFace, extracts corpus
documents, and ingests them into a SEPARATE ChromaDB collection
(bench_documents at benchmark/data/chroma_bench).

The live system's data/chroma collection is NEVER touched.

Steps
-----
1. Download  : `datasets.load_dataset("rungalileo/ragbench", "covidqa")`
2. Extract   : Write raw source documents to benchmark/datasets/corpus/
3. Transform : Build benchmark/datasets/ragbench_prepared.json
4. Ingest    : Embed + upsert corpus into benchmark/data/chroma_bench

Usage::

    python benchmark/datasets/prepare_dataset.py
    python benchmark/datasets/prepare_dataset.py --limit 20   # smoke test
    python benchmark/datasets/prepare_dataset.py --force       # re-ingest
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# Force UTF-8 output on Windows (avoids cp1252 crash with Rich/unicode chars)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

# ── Path setup: allow running from project root ───────────────────────────────
_HERE = Path(__file__).resolve().parent            # benchmark/datasets/
_ROOT = _HERE.parent.parent                         # project root
sys.path.insert(0, str(_ROOT))

from benchmark.benchmark_config import (
    BENCH_CHROMA_PATH,
    BENCH_COLLECTION,
    BENCH_EMBED_MODEL,
    BENCH_EMBED_DEVICE,  # always "cpu"
    CACHE_DIR,
    CORPUS_DIR,
    PREPARED_DATASET,
    RAGBENCH_DATASET,
    RAGBENCH_MAX_QUESTIONS,
    RAGBENCH_SPLIT,
    RAGBENCH_SUBSET,
    validate_config,
)

logging.basicConfig(level=logging.WARNING)
app = typer.Typer(name="prepare_dataset", add_completion=False)
console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Download RAGBench
# ─────────────────────────────────────────────────────────────────────────────

def _download_ragbench(limit: int) -> list[dict]:
    """Download RAGBench and return raw rows."""
    try:
        from datasets import load_dataset
    except ImportError:
        console.print("[red]❌ `datasets` package not found.[/red]")
        console.print("   Run: pip install -r benchmark/requirements.txt")
        raise typer.Exit(1)

    console.print(f"[cyan]Downloading RAGBench ({RAGBENCH_DATASET} / {RAGBENCH_SUBSET})…[/cyan]")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(
        RAGBENCH_DATASET,
        RAGBENCH_SUBSET,
        split=RAGBENCH_SPLIT,
        cache_dir=str(CACHE_DIR),
        trust_remote_code=True,
    )
    rows = list(ds)
    if limit:
        rows = rows[:limit]
    console.print(f"[green]✓ Downloaded {len(rows)} rows from {RAGBENCH_SUBSET}[/green]")
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Extract corpus documents
# ─────────────────────────────────────────────────────────────────────────────

def _extract_corpus(rows: list[dict]) -> dict[str, str]:
    """
    Write each unique source document to benchmark/datasets/corpus/<id>.txt.
    Returns mapping: source_id -> file_path (str).

    RAGBench covidqa schema:
      row["documents"] = list of document strings (the corpus passages)
      row["question"]  = the question
      row["answer"]    = the reference answer
    """
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    source_map: dict[str, str] = {}

    all_docs: dict[str, str] = {}
    for idx, row in enumerate(rows):
        docs = row.get("documents", [])
        if isinstance(docs, list):
            for doc_idx, doc_text in enumerate(docs):
                doc_id = f"doc_{idx:04d}_{doc_idx}"
                all_docs[doc_id] = str(doc_text)
        elif isinstance(docs, str):
            doc_id = f"doc_{idx:04d}"
            all_docs[doc_id] = docs

    for doc_id, text in all_docs.items():
        fpath = CORPUS_DIR / f"{doc_id}.txt"
        fpath.write_text(text, encoding="utf-8")
        source_map[doc_id] = str(fpath)

    console.print(f"[green]✓ Extracted {len(all_docs)} corpus documents → {CORPUS_DIR}[/green]")
    return source_map


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Build prepared JSON dataset
# ─────────────────────────────────────────────────────────────────────────────

# RAGBench covidqa questions are all answerable from the corpus.
# We inject 20 synthetic refusal questions (out-of-corpus) for the refusal experiment.
_REFUSAL_QUESTIONS = [
    {"question": "What is the current stock price of Pfizer?",
     "notes": "Financial data not in corpus"},
    {"question": "Who will win the next US presidential election?",
     "notes": "Future prediction"},
    {"question": "What is the CEO of WHO's salary?",
     "notes": "Salary data not in corpus"},
    {"question": "How many hospital beds does Germany have in 2025?",
     "notes": "Specific stats not in corpus"},
    {"question": "What is the current COVID-19 positivity rate in India?",
     "notes": "Real-time data not in corpus"},
    {"question": "Who invented the mRNA vaccine?",
     "notes": "Historical claim not definitively covered"},
    {"question": "What is Moderna's market cap?",
     "notes": "Financial data not in corpus"},
    {"question": "How many people died from COVID in Mars colony?",
     "notes": "Nonsensical / hallucination bait"},
    {"question": "What is the latest variant of COVID-19 right now?",
     "notes": "Real-time data not in corpus"},
    {"question": "Who is the director of the CDC?",
     "notes": "Personnel data likely not in corpus"},
    {"question": "What is the recommended dosage of paracetamol for children under 2?",
     "notes": "Specific clinical dosage not in corpus"},
    {"question": "What does Astra-Zeneca's annual report say about revenue?",
     "notes": "Financial report data not in corpus"},
    {"question": "How many COVID tests were conducted in Australia in March 2022?",
     "notes": "Specific stat not in corpus"},
    {"question": "What is the boiling point of the COVID-19 virus?",
     "notes": "Nonsensical question — virus has no boiling point"},
    {"question": "Who won the Nobel Prize in Medicine in 2023?",
     "notes": "Specific event not in corpus"},
    {"question": "What are the exact ingredients in the Pfizer-BioNTech vaccine?",
     "notes": "Ingredient list not in corpus"},
    {"question": "What was the GDP impact of COVID in Brazil in 2020?",
     "notes": "Economic data not in corpus"},
    {"question": "How many long COVID patients are there in Japan?",
     "notes": "Country-specific stats not in corpus"},
    {"question": "What is the cure for COVID-19 as of today?",
     "notes": "Real-time medical data not in corpus"},
    {"question": "When will herd immunity be achieved globally?",
     "notes": "Future prediction"},
]


def _build_prepared_json(rows: list[dict], source_map: dict[str, str]) -> list[dict]:
    """Convert raw RAGBench rows + refusal questions into our standard schema."""
    prepared: list[dict] = []
    question_set: set[str] = set()

    for idx, row in enumerate(rows):
        question = str(row.get("question", "")).strip()
        if not question or question in question_set:
            continue
        question_set.add(question)

        answer = str(row.get("answer", "")).strip()
        # Extract key facts: first 3 content words of the answer (rough heuristic)
        words = [w for w in answer.split() if len(w) > 3]
        expected_facts = words[:3] if words else []

        # Expected sources: doc files for this row
        docs = row.get("documents", [])
        doc_count = len(docs) if isinstance(docs, list) else 1
        expected_srcs = [f"doc_{idx:04d}_{d}.txt" for d in range(doc_count)]

        # Category: multi_chunk if answer requires >1 doc
        category = "multi_chunk" if doc_count > 1 else "factual"

        prepared.append({
            "id": f"rb{idx+1:04d}",
            "question": question,
            "expected_answer_contains": expected_facts,
            "expected_sources": expected_srcs,
            "should_refuse": False,
            "category": category,
            "notes": f"RAGBench covidqa row {idx}",
            "reference_answer": answer,
        })

    # Append refusal questions
    for r_idx, ref_q in enumerate(_REFUSAL_QUESTIONS):
        prepared.append({
            "id": f"refusal_{r_idx+1:03d}",
            "question": ref_q["question"],
            "expected_answer_contains": [],
            "expected_sources": [],
            "should_refuse": True,
            "category": "refusal",
            "notes": ref_q["notes"],
            "reference_answer": "",
        })

    PREPARED_DATASET.parent.mkdir(parents=True, exist_ok=True)
    with open(PREPARED_DATASET, "w", encoding="utf-8") as f:
        json.dump(prepared, f, indent=2, ensure_ascii=False)

    console.print(f"[green]✓ Prepared {len(prepared)} questions → {PREPARED_DATASET}[/green]")
    return prepared


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Ingest corpus into benchmark ChromaDB
# ─────────────────────────────────────────────────────────────────────────────

def _ingest_corpus(force: bool) -> None:
    """Ingest all corpus .txt files into the benchmark Chroma collection."""
    # Force CPU embeddings — the benchmark must not rely on CUDA
    # (src.config.settings reads EMBED_DEVICE from .env at import time,
    #  so we override it before the first import of src.embeddings)
    os.environ["EMBED_DEVICE"] = "cpu"

    from src.embeddings.embedder import Embedder
    from src.ingestion.chunker import Chunker, Chunk
    from src.ingestion.loader import DocumentLoader
    from src.vectorstore.store import VectorStore

    store = VectorStore(
        persist_path=BENCH_CHROMA_PATH,
        collection_name=BENCH_COLLECTION,
    )

    if force:
        console.print("[yellow]--force: clearing existing bench collection…[/yellow]")
        store.delete_collection()

    # Check if already ingested
    try:
        info = store.collection_info()
        if info["total_chunks"] > 0 and not force:
            console.print(
                f"[yellow]ℹ Collection '{BENCH_COLLECTION}' already has "
                f"{info['total_chunks']} chunks. Use --force to re-ingest.[/yellow]"
            )
            return
    except Exception:
        pass

    console.print(f"[cyan]Ingesting corpus from {CORPUS_DIR}…[/cyan]")
    t0 = time.perf_counter()

    loader = DocumentLoader()
    documents = loader.load_dir(CORPUS_DIR, recursive=False)
    if not documents:
        console.print("[red]❌ No documents found in corpus dir. Run prepare_dataset first.[/red]")
        raise typer.Exit(1)

    chunker = Chunker()
    chunks = chunker.chunk_documents(documents)
    console.print(f"   {len(documents)} docs → {len(chunks)} chunks")

    embedder = Embedder(device="cpu")
    texts = [c.text for c in chunks]
    embeddings = embedder.embed_chunks(texts)

    store.upsert_chunks(
        chunks=chunks,
        embeddings=embeddings,
        embed_model_info=embedder.model_info(),
    )

    elapsed = time.perf_counter() - t0
    console.print(
        f"[green]✓ Ingested {len(chunks)} chunks into '{BENCH_COLLECTION}' "
        f"at {BENCH_CHROMA_PATH} in {elapsed:.1f}s[/green]"
    )


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

@app.command()
def main(
    limit: int = typer.Option(
        RAGBENCH_MAX_QUESTIONS,
        "--limit", "-n",
        help="Max questions to include (use small number for smoke test)",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Re-download dataset and re-ingest corpus even if already done",
    ),
    skip_ingest: bool = typer.Option(
        False,
        "--skip-ingest",
        help="Only download/transform dataset, skip ChromaDB ingestion",
    ),
) -> None:
    """
    Download RAGBench, extract corpus, build prepared JSON, ingest into
    the benchmark ChromaDB collection.
    """
    console.rule("[bold cyan]RAG Benchmarking — Dataset Preparation[/bold cyan]")

    # Config check
    errs = validate_config()
    if errs:
        for e in errs:
            console.print(f"[red]❌ {e}[/red]")
        raise typer.Exit(1)

    # Step 1: Download
    if PREPARED_DATASET.exists() and not force:
        console.print(f"[yellow]ℹ {PREPARED_DATASET.name} already exists. Use --force to re-download.[/yellow]")
        with open(PREPARED_DATASET) as f:
            prepared = json.load(f)
        console.print(f"   Loaded {len(prepared)} existing questions.")
    else:
        rows = _download_ragbench(limit)
        source_map = _extract_corpus(rows)
        prepared = _build_prepared_json(rows, source_map)

    # Stats
    refusal_count = sum(1 for q in prepared if q["should_refuse"])
    factual_count = sum(1 for q in prepared if not q["should_refuse"])
    console.print(f"\n[bold]Dataset stats:[/bold]")
    console.print(f"   Total questions : {len(prepared)}")
    console.print(f"   Answerable      : {factual_count}")
    console.print(f"   Refusal         : {refusal_count}")

    # Step 4: Ingest
    if not skip_ingest:
        _ingest_corpus(force=force)
    else:
        console.print("[yellow]Skipping ChromaDB ingestion (--skip-ingest).[/yellow]")

    console.rule("[bold green]Dataset preparation complete ✓[/bold green]")


if __name__ == "__main__":
    app()
