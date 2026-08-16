"""
Vector Store
============
ChromaDB wrapper providing idempotent upsert and nearest-neighbour search.

Design decisions:
    - Collection stores chunk text + all metadata + pre-computed embeddings.
    - Upsert is keyed on ``chunk_id`` — re-ingesting the same file is safe.
    - Embedding model metadata is persisted in the collection's metadata dict
      so you know which model was used and can detect staleness.
    - Distance metric: cosine (Chroma normalises internally).

Usage::

    from src.vectorstore.store import VectorStore
    store = VectorStore()
    store.upsert_chunks(chunks, embeddings)
    results = store.query(query_embedding, k=5)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import settings
from src.ingestion.chunker import Chunk

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Data Model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SearchResult:
    """A single result from a vector similarity search.

    Attributes:
        chunk_id:    UUID of the matched chunk.
        text:        The chunk text.
        source:      Filename of the source document.
        file_path:   Absolute path to the source file.
        page:        Page number (or None).
        section:     Section heading (or None).
        doc_type:    File type string.
        chunk_index: Position within the source document.
        score:       Cosine similarity score (higher = more similar).
        metadata:    All raw metadata returned by Chroma.
    """

    chunk_id: str
    text: str
    source: str
    file_path: str
    page: Optional[int]
    section: Optional[str]
    doc_type: str
    chunk_index: int
    score: float
    metadata: Dict[str, Any]

    def citation_label(self) -> str:
        """Human-readable citation label for this chunk."""
        parts = [self.source]
        if self.page:
            parts.append(f"p.{self.page}")
        if self.section:
            parts.append(self.section)
        return " — ".join(parts)

    def __repr__(self) -> str:  # pragma: no cover
        snippet = self.text[:60].replace("\n", " ")
        return (
            f"SearchResult(id={self.chunk_id[:8]}…, score={self.score:.3f}, "
            f"source={self.source!r}, text={snippet!r}…)"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Vector Store
# ─────────────────────────────────────────────────────────────────────────────

class VectorStore:
    """ChromaDB-backed vector store for chunk embeddings.

    Args:
        persist_path:    Directory for ChromaDB persistence (default from settings).
        collection_name: Name of the Chroma collection (default from settings).
    """

    def __init__(
        self,
        persist_path: Optional[Path] = None,
        collection_name: Optional[str] = None,
    ) -> None:
        self._persist_path = Path(persist_path or settings.chroma_path)
        self._collection_name = collection_name or settings.chroma_collection
        self._client = None
        self._collection = None

    # ── Lazy initialisation ───────────────────────────────────────────────────

    def _ensure_client(self) -> None:
        """Initialise the Chroma client and collection if not already done."""
        if self._client is not None:
            return

        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
        except ImportError as e:
            raise ImportError(
                "chromadb is required. Install it with: pip install chromadb"
            ) from e

        self._persist_path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self._persist_path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        logger.info(
            "ChromaDB client initialised at %s (collection=%s)",
            self._persist_path,
            self._collection_name,
        )

    def _get_or_create_collection(self, embed_model_info: Optional[dict] = None):
        """Get or create the named collection, optionally setting model metadata."""
        self._ensure_client()
        import chromadb

        metadata: Dict[str, str] = {"hnsw:space": "cosine"}
        if embed_model_info:
            metadata.update(embed_model_info)

        self._collection = self._client.get_or_create_collection(  # type: ignore[union-attr]
            name=self._collection_name,
            metadata=metadata,
        )
        return self._collection

    @property
    def collection(self):
        if self._collection is None:
            return self._get_or_create_collection()
        return self._collection

    # ── Public API ────────────────────────────────────────────────────────────

    def upsert_chunks(
        self,
        chunks: List[Chunk],
        embeddings: List[List[float]],
        embed_model_info: Optional[dict] = None,
        batch_size: int = 512,
    ) -> None:
        """Upsert chunks and their embeddings into the collection.

        Idempotent — upserting the same chunk_id overwrites the existing entry.

        Args:
            chunks:           List of ``Chunk`` objects.
            embeddings:       Parallel list of embedding vectors.
            embed_model_info: Model metadata dict (from ``Embedder.model_info()``).
            batch_size:       Number of chunks per Chroma upsert batch.

        Raises:
            ValueError: If chunks and embeddings lists have different lengths.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings."
            )
        if not chunks:
            logger.warning("upsert_chunks called with empty list — nothing to do.")
            return

        collection = self._get_or_create_collection(embed_model_info)

        # Process in batches for memory efficiency
        total = len(chunks)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch_chunks = chunks[start:end]
            batch_embs = embeddings[start:end]

            collection.upsert(
                ids=[c.chunk_id for c in batch_chunks],
                embeddings=batch_embs,
                documents=[c.text for c in batch_chunks],
                metadatas=[c.to_chroma_metadata() for c in batch_chunks],
            )
            logger.debug(
                "Upserted batch %d–%d / %d",
                start + 1,
                end,
                total,
            )

        logger.info(
            "Upserted %d chunk(s) into collection %r.",
            total,
            self._collection_name,
        )

    def query(
        self,
        query_embedding: List[float],
        k: Optional[int] = None,
    ) -> List[SearchResult]:
        """Find the k most similar chunks for a query embedding.

        Args:
            query_embedding: Query vector from ``Embedder.embed_query()``.
            k:               Number of results to return (default from settings).

        Returns:
            List of ``SearchResult`` objects, sorted by score descending.
        """
        k = k or settings.top_k

        raw = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(k, self.collection.count() or 1),
            include=["documents", "metadatas", "distances"],
        )

        results: List[SearchResult] = []
        ids = raw["ids"][0]
        docs = raw["documents"][0]
        metas = raw["metadatas"][0]
        distances = raw["distances"][0]

        for chunk_id, text, meta, dist in zip(ids, docs, metas, distances):
            # Chroma returns L2/cosine distance → convert to similarity [0, 1]
            score = 1.0 - dist  # works for cosine distance ∈ [0, 2]
            results.append(
                SearchResult(
                    chunk_id=chunk_id,
                    text=text,
                    source=meta.get("source", ""),
                    file_path=meta.get("file_path", ""),
                    page=int(meta["page"]) if meta.get("page") else None,
                    section=meta.get("section") or None,
                    doc_type=meta.get("doc_type", ""),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    score=score,
                    metadata=meta,
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        logger.debug("Query returned %d result(s) (k=%d).", len(results), k)
        return results

    def collection_info(self) -> dict:
        """Return stats about the current collection."""
        meta = self.collection.metadata or {}
        count = self.collection.count()
        return {
            "collection_name": self._collection_name,
            "persist_path": str(self._persist_path),
            "total_chunks": count,
            "embed_model": meta.get("embed_model", "unknown"),
            "embed_dim": meta.get("embed_dim", "unknown"),
        }

    def delete_collection(self) -> None:
        """Drop and recreate the collection (for re-ingestion from scratch)."""
        self._ensure_client()
        try:
            self._client.delete_collection(self._collection_name)  # type: ignore[union-attr]
            logger.warning("Deleted collection %r.", self._collection_name)
        except Exception:
            pass
        self._collection = None
