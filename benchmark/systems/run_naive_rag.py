"""
Baseline A — Naive RAG Runner
==============================
Pure dense-only retrieval, no BM25, no cross-encoder reranker, no refusal gate.
Always generates an answer (never refuses), even when context is weak.

Uses the benchmark ChromaDB collection (bench_documents).
LLM: Groq (same API key as the main system).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import List

# Path setup
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
sys.path.insert(0, str(_ROOT))

from benchmark.benchmark_config import (
    BENCH_CHROMA_PATH,
    BENCH_COLLECTION,
    BENCH_EMBED_MODEL,
    BENCH_EMBED_DEVICE,
    BENCH_GROQ_MODEL,
    BENCH_LLM_MAX_TOKENS,
    BENCH_LLM_TEMPERATURE,
    BENCH_TOP_K,
)
from benchmark.groq_client import call_groq_with_messages as _groq_call

SYSTEM_NAME = "naive_rag"

_GENERATION_SYSTEM_PROMPT = """\
You are a helpful assistant that answers questions based ONLY on the provided context.
Do not use any knowledge outside the provided context.
If the context does not contain enough information, say so briefly but still try to answer
from what is available.
"""

def _build_prompt(question: str, context_chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(
        f"[Chunk {i+1}]\n{chunk}" for i, chunk in enumerate(context_chunks)
    )
    return (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )


def run_query(question: str) -> dict:
    """
    Run Naive RAG on a single question against the benchmark corpus.

    Returns:
        dict with keys: answer, sources, chunks, latency_s, refused, system
    """
    t_start = time.perf_counter()

    # Force CPU — pass device explicitly so we don't depend on cached settings
    from src.embeddings.embedder import Embedder
    embedder = Embedder(device="cpu")
    query_embedding = embedder.embed_query(question)

    # ── 2. Dense retrieval (no BM25, no reranker) ─────────────────────────────
    from src.vectorstore.store import VectorStore
    store = VectorStore(
        persist_path=BENCH_CHROMA_PATH,
        collection_name=BENCH_COLLECTION,
    )
    results = store.query(query_embedding, k=BENCH_TOP_K)

    sources = [r.source for r in results]
    chunks  = [{"text": r.text, "source": r.source, "score": r.score} for r in results]
    context = [r.text for r in results]

    # ── 3. Generate (always — no refusal gate) ────────────────────────────────
    prompt = _build_prompt(question, context)

    answer_text = _groq_call(
        messages=[
            {"role": "system", "content": _GENERATION_SYSTEM_PROMPT},
            {"role": "user",   "content": prompt},
        ],
        model=BENCH_GROQ_MODEL,
        max_tokens=BENCH_LLM_MAX_TOKENS,
        temperature=BENCH_LLM_TEMPERATURE,
    )

    latency_s = time.perf_counter() - t_start

    return {
        "system":    SYSTEM_NAME,
        "question":  question,
        "answer":    answer_text,
        "sources":   sources,
        "chunks":    chunks,
        "latency_s": round(latency_s, 3),
        "refused":   False,  # Naive RAG never refuses
    }
