"""
Embedder
========
Wraps ``sentence-transformers`` to produce dense vector embeddings for chunks
and queries, using ``BAAI/bge-base-en-v1.5`` by default.

Why bge-base?
    - Best-in-class open embedding model for English retrieval tasks
    - 768-dimensional vectors, cosine-similarity friendly
    - Runs fully locally — no API calls, no cost per token
    - bge models require a specific query prefix for asymmetric retrieval

Usage::

    from src.embeddings.embedder import Embedder
    embedder = Embedder()
    vectors = embedder.embed_chunks(["chunk text 1", "chunk text 2"])
    query_vec = embedder.embed_query("What is the rate limit?")
"""

from __future__ import annotations

import logging
from functools import cached_property
from typing import List

from src.config import settings

logger = logging.getLogger(__name__)

# bge models need a special prefix for queries (not for documents)
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


# ─────────────────────────────────────────────────────────────────────────────
# Embedder
# ─────────────────────────────────────────────────────────────────────────────

class Embedder:
    """Local embedding model backed by sentence-transformers.

    The model is loaded lazily on first use to avoid slowing down import time.

    Args:
        model_name: HuggingFace model ID (default from ``settings.embed_model``).
        device:     ``"cpu"`` or ``"cuda"`` (default from ``settings.embed_device``).
    """

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
    ) -> None:
        self.model_name: str = model_name or settings.embed_model
        self.device: str = device or settings.embed_device
        self._use_bge_prefix: bool = "bge" in self.model_name.lower()
        logger.info(
            "Embedder configured: model=%s, device=%s, bge_prefix=%s",
            self.model_name,
            self.device,
            self._use_bge_prefix,
        )

    # ── Lazy model loading ────────────────────────────────────────────────────

    @cached_property
    def _model(self):
        """Load the sentence-transformers model (only once, then cached)."""
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "sentence-transformers is required. "
                "Install it with: pip install sentence-transformers"
            ) from e

        logger.info("Loading embedding model %s onto %s …", self.model_name, self.device)
        model = SentenceTransformer(self.model_name, device=self.device)
        logger.info("Embedding model loaded. Dimension: %d", model.get_sentence_embedding_dimension())
        return model

    @property
    def embedding_dim(self) -> int:
        """Dimensionality of the embedding vectors."""
        return self._model.get_sentence_embedding_dimension()  # type: ignore[return-value]

    # ── Public API ────────────────────────────────────────────────────────────

    def embed_chunks(self, texts: List[str], batch_size: int = 64) -> List[List[float]]:
        """Embed document chunks.

        Chunks are embedded WITHOUT the bge query prefix — they represent
        *passages* rather than queries.

        Args:
            texts:      List of chunk texts to embed.
            batch_size: Batch size for the embedding model.

        Returns:
            List of embedding vectors (one per input text).
        """
        if not texts:
            return []

        logger.debug("Embedding %d chunk(s) …", len(texts))
        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 100,
            normalize_embeddings=True,   # cosine sim = dot product on L2-norm vectors
            convert_to_numpy=True,
        )
        logger.debug("Chunk embedding complete.")
        return [v.tolist() for v in vectors]

    def embed_query(self, query: str) -> List[float]:
        """Embed a single query string.

        For bge models, applies the required query prefix for asymmetric
        retrieval (query → passage).

        Args:
            query: The user's question.

        Returns:
            Embedding vector as a list of floats.
        """
        if self._use_bge_prefix:
            query = _BGE_QUERY_PREFIX + query

        vector = self._model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vector.tolist()  # type: ignore[union-attr]

    # ── Metadata for reproducibility ──────────────────────────────────────────

    def model_info(self) -> dict:
        """Return model metadata to store alongside the vector collection."""
        return {
            "embed_model": self.model_name,
            "embed_device": self.device,
            "embed_dim": str(self.embedding_dim),
        }
