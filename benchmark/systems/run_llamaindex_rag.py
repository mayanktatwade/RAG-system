"""
Baseline C — LlamaIndex VectorStoreIndex Runner
================================================
Uses LlamaIndex's VectorStoreIndex with:
  - HuggingFace local embeddings (no OpenAI embedding API cost)
  - Groq LLM (no OpenAI LLM cost)
  - Documents loaded from benchmark/datasets/corpus/

No reranking, no refusal gate — vanilla query engine.

Requires:
    pip install llama-index-core llama-index-llms-groq llama-index-embeddings-huggingface
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Path setup
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
sys.path.insert(0, str(_ROOT))

from benchmark.benchmark_config import (
    BENCH_EMBED_MODEL,
    BENCH_EMBED_DEVICE,
    BENCH_GROQ_MODEL,
    BENCH_LLM_MAX_TOKENS,
    BENCH_LLM_TEMPERATURE,
    BENCH_TOP_K,
    CORPUS_DIR,
)
from benchmark.groq_client import get_current_key, rotate_key

SYSTEM_NAME = "llamaindex_rag"

# Module-level cache so index is built only once per process
_INDEX = None
_QUERY_ENGINE = None


def _check_imports() -> None:
    missing = []
    try:
        import llama_index.core  # noqa: F401
    except ImportError:
        missing.append("llama-index-core")
    try:
        import llama_index.llms.groq  # noqa: F401
    except ImportError:
        missing.append("llama-index-llms-groq")
    try:
        import llama_index.embeddings.huggingface  # noqa: F401
    except ImportError:
        missing.append("llama-index-embeddings-huggingface")
    if missing:
        raise ImportError(
            f"Missing packages for LlamaIndex baseline: {missing}\n"
            f"Run: pip install -r benchmark/requirements.txt"
        )


def _build_index(api_key: str | None = None):
    """Build (or return cached) LlamaIndex VectorStoreIndex from corpus."""
    global _INDEX, _QUERY_ENGINE
    if _INDEX is not None and api_key is None:
        return _QUERY_ENGINE

    from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
    from llama_index.llms.groq import Groq as LlamaGroq
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    _key = api_key or get_current_key()

    # Override LlamaIndex global settings (no OpenAI)
    Settings.llm = LlamaGroq(
        api_key=_key,
        model=BENCH_GROQ_MODEL,
        max_tokens=BENCH_LLM_MAX_TOKENS,
        temperature=BENCH_LLM_TEMPERATURE,
    )
    Settings.embed_model = HuggingFaceEmbedding(
        model_name=BENCH_EMBED_MODEL,
        device=BENCH_EMBED_DEVICE,
    )
    Settings.chunk_size = 600
    Settings.chunk_overlap = 80

    if not CORPUS_DIR.exists() or not list(CORPUS_DIR.glob("*.txt")):
        raise FileNotFoundError(
            f"Corpus directory empty or missing: {CORPUS_DIR}\n"
            "Run: python benchmark/datasets/prepare_dataset.py"
        )

    documents = SimpleDirectoryReader(str(CORPUS_DIR)).load_data()
    _INDEX = VectorStoreIndex.from_documents(documents)
    _QUERY_ENGINE = _INDEX.as_query_engine(similarity_top_k=BENCH_TOP_K)
    return _QUERY_ENGINE


def run_query(question: str) -> dict:
    """
    Run LlamaIndex VectorStoreIndex query engine on a single question.

    Returns:
        dict with keys: answer, sources, chunks, latency_s, refused, system
    """
    _check_imports()
    t_start = time.perf_counter()

    from llama_index.llms.groq import Groq as LlamaGroq
    from llama_index.core import Settings

    # Try query with rate-limit-aware key rotation
    max_retries = 6
    last_exc = None
    response = None
    for attempt in range(max_retries):
        try:
            query_engine = _build_index()
            response = query_engine.query(question)
            break
        except Exception as exc:
            exc_str = str(exc).lower()
            if "rate_limit" in exc_str or "429" in exc_str or "rate limit" in exc_str:
                last_exc = exc
                import logging as _log
                _log.getLogger(__name__).warning(
                    "LlamaIndex rate limit (attempt %d/%d). Rotating key.",
                    attempt + 1, max_retries,
                )
                new_key = rotate_key(f"llamaindex attempt {attempt+1}")
                # Rebuild LLM in LlamaIndex Settings with the new key
                Settings.llm = LlamaGroq(
                    api_key=new_key,
                    model=BENCH_GROQ_MODEL,
                    max_tokens=BENCH_LLM_MAX_TOKENS,
                    temperature=BENCH_LLM_TEMPERATURE,
                )
                import time as _time
                _time.sleep(2.0)
            else:
                raise
    if response is None:
        raise RuntimeError(
            f"LlamaIndex query failed after {max_retries} attempts: {last_exc}"
        ) from last_exc

    answer_text = str(response).strip()
    source_nodes = response.source_nodes if hasattr(response, "source_nodes") else []

    sources = []
    chunks  = []
    for node in source_nodes:
        meta   = node.metadata or {}
        source = meta.get("file_name", meta.get("source", ""))
        sources.append(source)
        chunks.append({
            "text":   node.text,
            "source": source,
            "score":  float(node.score) if node.score is not None else 0.0,
        })

    latency_s = time.perf_counter() - t_start

    return {
        "system":    SYSTEM_NAME,
        "question":  question,
        "answer":    answer_text,
        "sources":   sources,
        "chunks":    chunks,
        "latency_s": round(latency_s, 3),
        "refused":   False,  # LlamaIndex default query engine has no refusal
    }
