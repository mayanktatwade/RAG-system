"""
Noise Injection — Distractor Chunk Experiment
=============================================
Inserts N distractor (irrelevant) text chunks into the benchmark ChromaDB
collection to test noise robustness.

Used as a context manager that automatically removes injected chunks afterward.

Usage::

    from benchmark.noise_injection import noise_context

    with noise_context(n=3) as injected_ids:
        results = run_all_systems(questions)
    # Chunks automatically removed after the block
"""

from __future__ import annotations

import uuid
import logging
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, List

# Path setup
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT))

from benchmark.benchmark_config import (
    BENCH_CHROMA_PATH,
    BENCH_COLLECTION,
    BENCH_EMBED_MODEL,
    BENCH_EMBED_DEVICE,
)

logger = logging.getLogger(__name__)


# ── Pre-written distractor texts (factually unrelated to covidqa) ─────────────

_DISTRACTOR_TEXTS = [
    (
        "The Amazon rainforest covers over 5.5 million square kilometres and is home "
        "to an estimated 10% of all species on Earth. Deforestation rates have increased "
        "significantly in recent years due to agricultural expansion."
    ),
    (
        "The Eiffel Tower was constructed between 1887 and 1889 as the entrance arch "
        "for the 1889 World's Fair. It stands 330 metres tall and receives approximately "
        "7 million visitors annually, making it the most visited monument in the world."
    ),
    (
        "The Mars Perseverance rover landed on February 18, 2021, in the Jezero Crater. "
        "Its primary mission is to seek signs of ancient microbial life, collect rock "
        "samples, and test oxygen production from the Martian atmosphere."
    ),
    (
        "Quantum computing uses quantum mechanical phenomena such as superposition and "
        "entanglement to process information. Unlike classical bits, qubits can exist "
        "in multiple states simultaneously, enabling exponential parallelism."
    ),
    (
        "The global smartphone market is dominated by Apple and Samsung. In Q4 2023, "
        "Apple's iPhone 15 series accounted for approximately 24% of global shipments, "
        "while Samsung maintained an 18% share."
    ),
    (
        "The Great Barrier Reef, located off the coast of Queensland, Australia, is the "
        "world's largest coral reef system. It stretches over 2,300 kilometres and is "
        "visible from outer space. Rising sea temperatures have caused repeated bleaching "
        "events in recent decades."
    ),
    (
        "Leonardo da Vinci painted the Mona Lisa between approximately 1503 and 1519. "
        "The painting is housed in the Louvre Museum in Paris and is protected behind "
        "bulletproof glass. It draws over 9 million visitors per year."
    ),
    (
        "The global electric vehicle market grew by 35% in 2023, with China accounting "
        "for 60% of all EV sales worldwide. Battery costs have fallen by 89% since 2010, "
        "making EVs increasingly competitive with internal combustion vehicles."
    ),
    (
        "Mount Everest, located in the Himalayas on the border of Nepal and Tibet, is "
        "the Earth's highest mountain at 8,848.86 metres above sea level. The first "
        "confirmed ascent was by Sir Edmund Hillary and Tenzing Norgay on 29 May 1953."
    ),
    (
        "The Python programming language was created by Guido van Rossum and first "
        "released in 1991. It emphasises code readability and uses significant indentation. "
        "As of 2024, Python is consistently ranked as the most popular programming language "
        "globally across multiple developer surveys."
    ),
]


def _get_distractor_chunks(n: int) -> list[dict]:
    """Return n distractor chunk dicts with unique IDs."""
    texts = (_DISTRACTOR_TEXTS * (n // len(_DISTRACTOR_TEXTS) + 1))[:n]
    return [
        {
            "id":   f"noise_{uuid.uuid4().hex[:12]}",
            "text": t,
            "meta": {
                "source":      "__noise__",
                "file_path":   "__noise__",
                "doc_type":    "txt",
                "chunk_index": 0,
                "page":        None,
                "section":     None,
            },
        }
        for t in texts
    ]


def inject_noise(n: int) -> list[str]:
    """
    Inject n distractor chunks into the benchmark ChromaDB collection.

    Returns:
        List of injected chunk IDs (for later cleanup).
    """
    if n <= 0:
        return []

    from src.embeddings.embedder import Embedder
    from src.vectorstore.store import VectorStore

    chunks_data = _get_distractor_chunks(n)
    texts = [c["text"] for c in chunks_data]
    ids   = [c["id"]   for c in chunks_data]

    embedder = Embedder()
    embeddings = embedder.embed_chunks(texts)

    store = VectorStore(
        persist_path=BENCH_CHROMA_PATH,
        collection_name=BENCH_COLLECTION,
    )

    # Directly upsert raw data (bypass Chunk dataclass for noise)
    store.collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=[c["meta"] for c in chunks_data],
    )

    logger.info("Injected %d noise chunks into '%s'", n, BENCH_COLLECTION)
    return ids


def remove_noise(injected_ids: list[str]) -> None:
    """Remove previously injected noise chunks from the collection."""
    if not injected_ids:
        return

    from src.vectorstore.store import VectorStore
    store = VectorStore(
        persist_path=BENCH_CHROMA_PATH,
        collection_name=BENCH_COLLECTION,
    )
    store.collection.delete(ids=injected_ids)
    logger.info("Removed %d noise chunks from '%s'", len(injected_ids), BENCH_COLLECTION)


@contextmanager
def noise_context(n: int) -> Generator[list[str], None, None]:
    """
    Context manager that injects n distractor chunks, yields injected IDs,
    then removes them automatically on exit.

    Usage::

        with noise_context(n=3) as ids:
            # run benchmark queries here
            pass
        # noise automatically cleaned up
    """
    injected_ids = inject_noise(n)
    try:
        yield injected_ids
    finally:
        remove_noise(injected_ids)
