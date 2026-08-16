"""
BM25 Index
==========
Lightweight in-memory BM25 (sparse/keyword) index built from all chunk texts
stored in ChromaDB.  Used alongside the dense vector search in hybrid retrieval.

The index is built lazily on the first call to ``search()`` and can be rebuilt
explicitly by calling ``rebuild()``.

Usage::

    from src.retrieval.bm25_index import BM25Index
    from src.vectorstore.store import VectorStore

    store = VectorStore()
    idx = BM25Index()
    idx.build_from_store(store)

    hits = idx.search("cricket LBW rule", k=20)
    for chunk_id, score in hits:
        print(chunk_id, score)
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# BM25 Index
# ─────────────────────────────────────────────────────────────────────────────

class BM25Index:
    """In-memory BM25 index over the current ChromaDB corpus.

    The corpus is loaded by calling ``build_from_store()``.  Internally we use
    ``rank_bm25.BM25Okapi``.  Scores are normalised to [0, 1] so they can be
    compared with dense cosine-similarity scores inside Reciprocal Rank Fusion.

    Args:
        None — call ``build_from_store()`` before ``search()``.
    """

    def __init__(self) -> None:
        self._bm25 = None          # rank_bm25.BM25Okapi instance
        self._chunk_ids: List[str] = []   # parallel list to BM25 corpus
        self._built = False

    # ── Public API ────────────────────────────────────────────────────────────

    def build_from_store(self, vector_store) -> None:
        """Load all chunks from ``vector_store`` and build the BM25 index.

        Args:
            vector_store: A ``VectorStore`` instance with documents already
                          ingested.  If the collection is empty the index is
                          still considered built (will return no results).
        """
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as exc:
            raise ImportError(
                "rank-bm25 is required for hybrid retrieval. "
                "Install it with: pip install rank-bm25"
            ) from exc

        logger.info("Building BM25 index from ChromaDB corpus …")

        # Fetch ALL documents + IDs from Chroma (no embedding needed)
        collection = vector_store.collection
        total = collection.count()
        if total == 0:
            logger.warning("BM25: collection is empty — index built but empty.")
            self._chunk_ids = []
            self._bm25 = None
            self._built = True
            return

        raw = collection.get(
            include=["documents"],
            limit=total,
        )
        ids: List[str] = raw["ids"]
        docs: List[str] = raw["documents"]

        tokenised = [self._tokenize(text) for text in docs]
        self._chunk_ids = ids
        self._bm25 = BM25Okapi(tokenised)
        self._built = True
        logger.info("BM25 index built: %d documents indexed.", total)

    def rebuild(self, vector_store) -> None:
        """Force a full rebuild of the BM25 index."""
        self._built = False
        self.build_from_store(vector_store)

    def search(
        self,
        query: str,
        k: int = 20,
    ) -> List[Tuple[str, float]]:
        """Return the top-k chunk IDs and normalised BM25 scores for *query*.

        Args:
            query: The raw user question (tokenised internally).
            k:     Maximum number of results to return.

        Returns:
            List of ``(chunk_id, score)`` tuples, sorted by score descending.
            Scores are normalised to [0, 1] relative to the top result.
            Returns an empty list if the index has no documents.
        """
        if not self._built:
            raise RuntimeError(
                "BM25Index has not been built yet. "
                "Call build_from_store(vector_store) first."
            )
        if self._bm25 is None or not self._chunk_ids:
            return []

        tokens = self._tokenize(query)
        raw_scores = self._bm25.get_scores(tokens)

        # Pair (chunk_id, raw_score) and take top-k
        scored = list(zip(self._chunk_ids, raw_scores))
        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:k]

        # Normalise: divide by max score so scores are in [0, 1]
        max_score = top[0][1] if top else 1.0
        if max_score <= 0:
            # All scores are 0 — no keyword match at all
            return [(cid, 0.0) for cid, _ in top]

        return [(cid, float(score / max_score)) for cid, score in top]

    # ── Internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Simple whitespace + punctuation tokeniser (lowercase)."""
        text = text.lower()
        tokens = re.findall(r"\b[a-z0-9]+(?:[-'][a-z0-9]+)*\b", text)
        return tokens or [""]
