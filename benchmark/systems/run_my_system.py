"""
Your System — Full Hybrid RAG Runner
======================================
Wraps src.pipeline.RAGPipeline, reconfigured to use the benchmark
ChromaDB collection (bench_documents) instead of the live collection.

Full pipeline: BM25 + Dense → RRF → Cross-encoder Rerank → Refusal Gate → Generation.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Path setup
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
sys.path.insert(0, str(_ROOT))

from benchmark.benchmark_config import (
    BENCH_CHROMA_PATH,
    BENCH_COLLECTION,
)

SYSTEM_NAME = "my_system"


def run_query(question: str) -> dict:
    """
    Run the full hybrid RAG pipeline on a single question against the benchmark corpus.

    Temporarily overrides environment variables so src.config picks up the
    benchmark collection — no monkey-patching of live code needed.

    Returns:
        dict with keys: answer, sources, chunks, latency_s, refused, system
    """
    # Override env vars so src.config reads benchmark collection + cpu device
    _orig_chroma_path       = os.environ.get("CHROMA_PATH")
    _orig_chroma_collection = os.environ.get("CHROMA_COLLECTION")
    _orig_embed_device      = os.environ.get("EMBED_DEVICE")

    os.environ["CHROMA_PATH"]       = str(BENCH_CHROMA_PATH)
    os.environ["CHROMA_COLLECTION"] = BENCH_COLLECTION
    os.environ["EMBED_DEVICE"]      = "cpu"   # force CPU — benchmark must not need CUDA

    try:
        t_start = time.perf_counter()

        # Import pipeline fresh (avoids cached settings from a previous run)
        from src.pipeline import RAGPipeline
        from src.embeddings.embedder import Embedder
        from src.vectorstore.store import VectorStore
        from src.retrieval.retriever import Retriever
        from src.generation.generator import Generator

        # Build pipeline components pointing at benchmark collection (CPU embeddings)
        embedder     = Embedder(device="cpu")
        vector_store = VectorStore(
            persist_path=BENCH_CHROMA_PATH,
            collection_name=BENCH_COLLECTION,
        )
        retriever = Retriever(embedder=embedder, vector_store=vector_store)
        generator = Generator()

        pipeline = RAGPipeline(
            embedder=embedder,
            vector_store=vector_store,
            retriever=retriever,
            generator=generator,
        )

        answer_result = pipeline.query(question)
        latency_s     = time.perf_counter() - t_start

        sources = [c.source for c in answer_result.citations]
        chunks  = [
            {"text": r.text, "source": r.source, "score": r.score}
            for r in answer_result.all_chunks
        ]

        return {
            "system":    SYSTEM_NAME,
            "question":  question,
            "answer":    answer_result.text,
            "sources":   sources,
            "chunks":    chunks,
            "latency_s": round(latency_s, 3),
            "refused":   answer_result.refused,
            "timings":   answer_result.timings,
        }
    finally:
        # Restore original env vars
        if _orig_chroma_path is not None:
            os.environ["CHROMA_PATH"] = _orig_chroma_path
        else:
            os.environ.pop("CHROMA_PATH", None)

        if _orig_chroma_collection is not None:
            os.environ["CHROMA_COLLECTION"] = _orig_chroma_collection
        else:
            os.environ.pop("CHROMA_COLLECTION", None)

        if _orig_embed_device is not None:
            os.environ["EMBED_DEVICE"] = _orig_embed_device
        else:
            os.environ.pop("EMBED_DEVICE", None)
