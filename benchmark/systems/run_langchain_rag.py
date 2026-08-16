"""
Baseline B — LangChain-style RetrievalQA Runner
=================================================
Demonstrates a "LangChain-style" RAG pipeline using:
  - ChromaDB directly for retrieval (avoids langchain-community version conflicts)
  - langchain_groq.ChatGroq as the LLM
  - langchain_core LCEL chain for prompt + generation

Why chromadb directly instead of langchain_community.vectorstores.Chroma?
  langchain-community pins langchain<0.4.0 which conflicts with other packages
  already present in the environment. Querying chromadb directly gives identical
  behaviour — it's what LangChain wraps anyway.

No reranking, no refusal gate — matches a default LangChain RetrievalQA setup.

Requires:
    langchain-groq (installed via benchmark/requirements.txt)
    chromadb      (already in root requirements.txt)
"""

from __future__ import annotations

import sys
import time
import logging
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
from benchmark.groq_client import get_current_key, rotate_key

SYSTEM_NAME = "langchain_rag"

_PROMPT_TEMPLATE = (
    "Answer the following question based ONLY on the provided context.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)


def _check_imports() -> None:
    missing = []
    try:
        import langchain_groq  # noqa: F401
    except ImportError:
        missing.append("langchain-groq")
    try:
        from langchain_core.prompts import ChatPromptTemplate  # noqa: F401
    except ImportError:
        missing.append("langchain-core")
    if missing:
        raise ImportError(
            f"Missing packages for LangChain baseline: {missing}\n"
            "Run: pip install -r benchmark/requirements.txt"
        )


def run_query(question: str) -> dict:
    """
    Run a LangChain-style RetrievalQA pipeline on a single question.

    Retrieval: chromadb native query (same behaviour as LangChain's Chroma wrapper).
    LLM:       langchain_groq.ChatGroq (no OpenAI required).
    Chain:     LCEL stuff-documents chain.

    Returns:
        dict with keys: answer, sources, chunks, latency_s, refused, system
    """
    _check_imports()
    t_start = time.perf_counter()

    # Force CPU — pass device explicitly so we don't depend on cached settings
    from src.embeddings.embedder import Embedder
    embedder = Embedder(device="cpu")
    query_embedding = embedder.embed_query(question)

    # ── 2. Query ChromaDB directly (same result as langchain-community Chroma) ─
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    BENCH_CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(BENCH_CHROMA_PATH),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    collection = client.get_or_create_collection(
        name=BENCH_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )

    n_results = min(BENCH_TOP_K, collection.count() or 1)
    raw = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    retrieved_texts  = raw["documents"][0]
    retrieved_metas  = raw["metadatas"][0]
    sources = [m.get("source", "") for m in retrieved_metas]
    chunks  = [
        {
            "text":   t,
            "source": m.get("source", ""),
            "score":  round(1.0 - d, 4),
        }
        for t, m, d in zip(retrieved_texts, retrieved_metas, raw["distances"][0])
    ]

    # ── 3. Build LangChain LCEL stuff chain ─────────────────────────────────
    from langchain_groq import ChatGroq
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from groq import RateLimitError as GroqRateLimitError

    context_str = "\n\n---\n\n".join(
        f"[Doc {i+1}]\n{text}" for i, text in enumerate(retrieved_texts)
    )
    prompt = ChatPromptTemplate.from_template(_PROMPT_TEMPLATE)

    # Retry with key rotation on rate limit
    max_retries = 6
    last_exc = None
    for attempt in range(max_retries):
        try:
            llm = ChatGroq(
                api_key=get_current_key(),
                model_name=BENCH_GROQ_MODEL,
                max_tokens=BENCH_LLM_MAX_TOKENS,
                temperature=BENCH_LLM_TEMPERATURE,
            )
            chain = prompt | llm | StrOutputParser()
            answer_text = chain.invoke({"context": context_str, "question": question})
            break
        except GroqRateLimitError as exc:
            last_exc = exc
            logging.getLogger(__name__).warning(
                "LangChain Groq rate limit (attempt %d/%d). Rotating key.",
                attempt + 1, max_retries,
            )
            rotate_key(f"langchain rate limit attempt {attempt+1}")
            time.sleep(2.0)
        except Exception as exc:
            last_exc = exc
            logging.getLogger(__name__).warning(
                "LangChain Groq error (attempt %d/%d): %s", attempt + 1, max_retries, exc
            )
            time.sleep(5.0 * (2 ** min(attempt, 3)))
    else:
        raise RuntimeError(
            f"LangChain chain failed after {max_retries} attempts: {last_exc}"
        ) from last_exc

    latency_s = time.perf_counter() - t_start

    return {
        "system":    SYSTEM_NAME,
        "question":  question,
        "answer":    answer_text,
        "sources":   sources,
        "chunks":    chunks,
        "latency_s": round(latency_s, 3),
        "refused":   False,  # No refusal mechanism in this baseline
    }
