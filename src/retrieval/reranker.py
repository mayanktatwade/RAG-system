"""
Reranker
========
Cross-encoder neural re-ranker using ``BAAI/bge-reranker-base`` (or any other
HuggingFace cross-encoder model) via ``sentence-transformers.CrossEncoder``.

A cross-encoder scores (query, passage) pairs jointly, which is much more
accurate than the bi-encoder used during retrieval — at the cost of being
O(n) in the number of candidates.  We therefore retrieve a large candidate
pool (default 20) and re-rank down to a smaller final set (default 5).

Uses ``sentence_transformers.CrossEncoder`` (already a dependency) rather than
FlagEmbedding, which has C-extension compatibility issues on some systems.

Usage::

    from src.retrieval.reranker import Reranker
    from src.retrieval.retriever import RetrievalResult

    reranker = Reranker()
    top5 = reranker.rerank(query="What is LBW?", candidates=results, top_n=5)
"""

from __future__ import annotations

import dataclasses
import logging
from typing import List, Optional

from src.config import settings

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Reranker
# ─────────────────────────────────────────────────────────────────────────────

class Reranker:
    """BGE cross-encoder re-ranker using sentence-transformers.CrossEncoder.

    Accepts a list of ``RetrievalResult`` objects and returns them sorted by
    the cross-encoder score, optionally filtered by ``rerank_threshold``.

    Args:
        model_name: HuggingFace model ID (default from ``settings.rerank_model``).
        device:     ``"cpu"`` or ``"cuda"`` (default from ``settings.rerank_device``).
        top_n:      Number of results to keep (default from ``settings.rerank_top_n``).
        threshold:  Minimum score to include a chunk (0 = no filtering).
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        top_n: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> None:
        self.model_name = model_name or settings.rerank_model
        self.device     = device     or settings.rerank_device
        self.top_n      = top_n      if top_n      is not None else settings.rerank_top_n
        self.threshold  = threshold  if threshold  is not None else settings.rerank_threshold
        self._model     = None
        logger.info(
            "Reranker configured: model=%s device=%s top_n=%d threshold=%.2f",
            self.model_name,
            self.device,
            self.top_n,
            self.threshold,
        )

    # ── Lazy model loader ─────────────────────────────────────────────────────

    @property
    def model(self):
        """Load the CrossEncoder model on first use (lazy)."""
        if self._model is None:
            logger.info("Loading CrossEncoder model: %s on %s …", self.model_name, self.device)
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(
                self.model_name,
                device=self.device,
                max_length=512,
            )
            logger.info("CrossEncoder loaded: %s", self.model_name)
        return self._model

    # ── Public API ────────────────────────────────────────────────────────────

    def rerank(
        self,
        query: str,
        candidates: list,
        top_n: Optional[int] = None,
    ) -> list:
        """Re-rank a list of candidates using the cross-encoder.

        Attaches ``rerank_score`` (float in [0, 1] via sigmoid) to each
        candidate using ``dataclasses.replace``.

        Args:
            query:      The user's query string.
            candidates: List of ``RetrievalResult`` (or any dataclass with a
                        ``text`` attribute).
            top_n:      Override the instance-level ``top_n``.

        Returns:
            List of candidates (same type as input) sorted by ``rerank_score``
            descending, with ``rerank_score`` set.  May be shorter than
            ``top_n`` if ``rerank_threshold > 0``.
        """
        _top_n = top_n if top_n is not None else self.top_n

        if not candidates:
            return []

        # Build (query, passage) pairs
        pairs = [(query, c.text) for c in candidates]

        # Score — CrossEncoder.predict returns numpy array of raw logits;
        # apply_softmax=False gives raw scores which we sigmoid-normalise.
        import math
        raw_scores = self.model.predict(pairs, apply_softmax=False, show_progress_bar=False)

        # Sigmoid normalisation → [0, 1]
        def sigmoid(x: float) -> float:
            return 1.0 / (1.0 + math.exp(-float(x)))

        # Attach rerank_score to each candidate (create new dataclass instance)
        scored: list = []
        for result, score in zip(candidates, raw_scores):
            normalised = sigmoid(score)
            enriched   = dataclasses.replace(result, rerank_score=normalised)
            scored.append(enriched)

        # Sort by rerank_score descending
        scored.sort(key=lambda r: r.rerank_score, reverse=True)

        # Apply threshold filter
        if self.threshold > 0.0:
            scored = [r for r in scored if r.rerank_score >= self.threshold]

        result = scored[:_top_n]
        logger.info(
            "Reranking complete: %d → %d chunks (top score=%.4f)",
            len(candidates),
            len(result),
            result[0].rerank_score if result else 0.0,
        )
        return result
