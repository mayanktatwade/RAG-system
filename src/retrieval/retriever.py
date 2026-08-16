"""
Retriever
=========
Phase 2 orchestrator: hybrid retrieval (BM25 + dense) with Reciprocal Rank
Fusion, followed by BGE cross-encoder re-ranking and optional refusal gating.

Flow
----
1. [optional] Query rewriting via LLM
2. Dense (vector) search → top ``hybrid_top_k`` candidates
3. BM25 (keyword) search → top ``hybrid_top_k`` candidates  (hybrid mode only)
4. Reciprocal Rank Fusion (RRF) → merged candidate list
5. Fetch full texts for any candidates not already in memory
6. Cross-encoder re-ranking → keep top ``rerank_top_n``
7. Refusal gate: if top score < ``refusal_threshold`` → return empty list

Usage::

    from src.retrieval.retriever import Retriever

    retriever = Retriever()
    results = retriever.retrieve("What is the LBW rule?")
    for r in results:
        print(r.rerank_score, r.source, r.text[:80])
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.config import settings
from src.embeddings.embedder import Embedder
from src.vectorstore.store import SearchResult, VectorStore

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Data Model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RetrievalResult:
    """Enriched retrieval result passed to the generator.

    Attributes:
        chunk_id:         UUID of the matched chunk (used for inline citation).
        text:             The chunk text.
        source:           Filename of the source document.
        file_path:        Absolute path.
        page:             Page number or None.
        section:          Section heading or None.
        doc_type:         File type.
        chunk_index:      Position within the document.
        score:            Cosine similarity from dense search [0, 1].
        citation:         Human-readable citation label.
        bm25_score:       BM25 normalised score [0, 1] (0 if dense-only).
        rrf_score:        Reciprocal Rank Fusion combined score.
        rerank_score:     Cross-encoder score [0, 1] (None if not re-ranked).
        retrieval_method: Which retriever(s) found this chunk.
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
    citation: str
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None
    retrieval_method: str = "dense"

    @classmethod
    def from_search_result(cls, sr: SearchResult, **kwargs) -> "RetrievalResult":
        return cls(
            chunk_id=sr.chunk_id,
            text=sr.text,
            source=sr.source,
            file_path=sr.file_path,
            page=sr.page,
            section=sr.section,
            doc_type=sr.doc_type,
            chunk_index=sr.chunk_index,
            score=sr.score,
            citation=sr.citation_label(),
            **kwargs,
        )

    def __repr__(self) -> str:  # pragma: no cover
        snippet = self.text[:60].replace("\n", " ")
        return (
            f"RetrievalResult(rerank={self.rerank_score}, dense={self.score:.3f}, "
            f"bm25={self.bm25_score:.3f}, citation={self.citation!r}, "
            f"text={snippet!r}…)"
        )


# ─────────────────────────────────────────────────────────────────────────────
# RRF Fusion
# ─────────────────────────────────────────────────────────────────────────────

def _reciprocal_rank_fusion(
    dense_hits: List[Tuple[str, float]],   # (chunk_id, dense_score)
    bm25_hits: List[Tuple[str, float]],    # (chunk_id, bm25_score)
    k: int = 60,
) -> List[Tuple[str, float, float, float]]:
    """Merge dense and BM25 ranked lists using Reciprocal Rank Fusion.

    RRF score = 1/(k + rank_dense) + 1/(k + rank_bm25)

    Args:
        dense_hits: Ranked list of (chunk_id, score) from dense search.
        bm25_hits:  Ranked list of (chunk_id, score) from BM25 search.
        k:          RRF smoothing constant (default 60, standard value).

    Returns:
        List of (chunk_id, rrf_score, dense_score, bm25_score) sorted by
        rrf_score descending.
    """
    # Build rank maps (1-indexed)
    dense_rank = {cid: i + 1 for i, (cid, _) in enumerate(dense_hits)}
    bm25_rank  = {cid: i + 1 for i, (cid, _) in enumerate(bm25_hits)}
    dense_scores = {cid: s for cid, s in dense_hits}
    bm25_scores  = {cid: s for cid, s in bm25_hits}

    all_ids = set(dense_rank) | set(bm25_rank)
    n_dense = len(dense_hits)
    n_bm25  = len(bm25_hits)

    fused: List[Tuple[str, float, float, float]] = []
    for cid in all_ids:
        rr_dense = 1.0 / (k + dense_rank[cid]) if cid in dense_rank else 1.0 / (k + n_dense + 1)
        rr_bm25  = 1.0 / (k + bm25_rank[cid])  if cid in bm25_rank  else 1.0 / (k + n_bm25 + 1)
        rrf = rr_dense + rr_bm25
        fused.append((cid, rrf, dense_scores.get(cid, 0.0), bm25_scores.get(cid, 0.0)))

    fused.sort(key=lambda x: x[1], reverse=True)
    return fused


# ─────────────────────────────────────────────────────────────────────────────
# Retriever
# ─────────────────────────────────────────────────────────────────────────────

class Retriever:
    """Phase 2 hybrid retriever: BM25 + dense → RRF → cross-encoder rerank.

    Args:
        embedder:     ``Embedder`` instance (created lazily if not provided).
        vector_store: ``VectorStore`` instance (created lazily if not provided).
        top_k:        Final number of chunks to return (after reranking).
    """

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        vector_store: Optional[VectorStore] = None,
        top_k: Optional[int] = None,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._bm25_index = None      # built lazily
        self._reranker = None        # loaded lazily
        self._query_rewriter = None  # loaded lazily
        self.top_k = top_k or settings.top_k

    # ── Lazy component accessors ──────────────────────────────────────────────

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder()
        return self._embedder

    @property
    def vector_store(self) -> VectorStore:
        if self._vector_store is None:
            self._vector_store = VectorStore()
        return self._vector_store

    @property
    def bm25_index(self):
        if self._bm25_index is None:
            from src.retrieval.bm25_index import BM25Index
            self._bm25_index = BM25Index()
            self._bm25_index.build_from_store(self.vector_store)
        return self._bm25_index

    @property
    def reranker(self):
        if self._reranker is None:
            from src.retrieval.reranker import Reranker
            self._reranker = Reranker()
        return self._reranker

    @property
    def query_rewriter(self):
        if self._query_rewriter is None:
            from src.retrieval.query_rewriter import QueryRewriter
            self._query_rewriter = QueryRewriter()
        return self._query_rewriter

    # ── Public API ────────────────────────────────────────────────────────────

    def retrieve(
        self,
        question: str,
        k: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """Retrieve the most relevant chunks for a question.

        Steps:
            1. [optional] LLM query rewriting
            2. Dense vector search → candidate pool
            3. BM25 keyword search → candidate pool (hybrid mode only)
            4. RRF fusion → merged, deduplicated ranking
            5. Cross-encoder re-ranking → top rerank_top_n
            6. Refusal gating → return [] if top score < threshold

        Args:
            question: The user's natural-language question.
            k:        Override the default top_k for this call.

        Returns:
            List of ``RetrievalResult`` objects sorted by rerank_score descending.
            Returns empty list if collection is empty or refusal gate fires.
        """
        k = k or self.top_k

        # Guard: empty collection
        info = self.vector_store.collection_info()
        if info["total_chunks"] == 0:
            logger.warning("Vector store is empty — no documents have been ingested yet.")
            return []

        # ── Step 1: Query rewriting (optional) ───────────────────────────────
        effective_query = question
        if settings.enable_query_rewrite:
            effective_query = self.query_rewriter.rewrite(question)

        # ── Step 2: Dense search ──────────────────────────────────────────────
        candidate_k = settings.hybrid_top_k
        query_vector = self.embedder.embed_query(effective_query)
        dense_results = self.vector_store.query(query_vector, k=candidate_k)
        dense_hits = [(sr.chunk_id, sr.score) for sr in dense_results]
        dense_map: Dict[str, SearchResult] = {sr.chunk_id: sr for sr in dense_results}

        logger.info(
            "Dense search: %d candidates (top score=%.3f)",
            len(dense_hits),
            dense_hits[0][1] if dense_hits else 0.0,
        )

        # ── Step 3: BM25 search (hybrid mode only) ────────────────────────────
        bm25_hits: List[Tuple[str, float]] = []
        if settings.retrieval_mode == "hybrid":
            bm25_hits = self.bm25_index.search(effective_query, k=candidate_k)
            logger.info(
                "BM25 search: %d candidates (top score=%.3f)",
                len(bm25_hits),
                bm25_hits[0][1] if bm25_hits else 0.0,
            )

        # ── Step 4: RRF fusion ────────────────────────────────────────────────
        if settings.retrieval_mode == "hybrid" and bm25_hits:
            fused = _reciprocal_rank_fusion(dense_hits, bm25_hits)
            logger.info("RRF fusion: %d unique candidates.", len(fused))
        else:
            # Dense-only: create synthetic fused list
            fused = [
                (cid, score, score, 0.0)
                for cid, score in dense_hits
            ]

        # ── Step 5: Resolve full texts for fused candidates ───────────────────
        # dense_map already has all texts for dense hits.
        # BM25 may surface chunks not in dense; we need their texts from Chroma.
        missing_ids = [
            cid for cid, _, _, _ in fused
            if cid not in dense_map
        ]
        if missing_ids:
            extra_results = self._fetch_by_ids(missing_ids)
            dense_map.update(extra_results)

        # Build RetrievalResult list from fused ranking
        candidates: List[RetrievalResult] = []
        for cid, rrf_score, d_score, b_score in fused:
            if cid not in dense_map:
                continue  # shouldn't happen, but guard anyway
            sr = dense_map[cid]
            # Determine which retriever(s) found this chunk
            in_dense = any(c == cid for c, _ in dense_hits)
            in_bm25  = any(c == cid for c, _ in bm25_hits)
            if in_dense and in_bm25:
                method = "hybrid"
            elif in_bm25:
                method = "bm25"
            else:
                method = "dense"

            candidates.append(
                RetrievalResult.from_search_result(
                    sr,
                    bm25_score=b_score,
                    rrf_score=rrf_score,
                    retrieval_method=method,
                )
            )

        # ── Step 6: Cross-encoder re-ranking ─────────────────────────────────
        reranked = self.reranker.rerank(
            query=effective_query,
            candidates=candidates,
            top_n=k,
        )

        if not reranked:
            logger.warning("Re-ranking returned no results above threshold.")
            return []

        # ── Step 7: Refusal gate ──────────────────────────────────────────────
        if settings.refusal_threshold > 0.0:
            top_score = reranked[0].rerank_score or 0.0
            if top_score < settings.refusal_threshold:
                logger.info(
                    "Refusal gate fired: top rerank score %.4f < threshold %.4f",
                    top_score,
                    settings.refusal_threshold,
                )
                return []

        logger.info(
            "Retrieval complete: %d chunks returned. "
            "Top rerank=%.4f, dense=%.3f, bm25=%.3f, method=%s",
            len(reranked),
            reranked[0].rerank_score or 0.0,
            reranked[0].score,
            reranked[0].bm25_score,
            reranked[0].retrieval_method,
        )
        return reranked

    def invalidate_bm25(self) -> None:
        """Force a BM25 index rebuild on next query (call after re-ingestion)."""
        self._bm25_index = None
        logger.info("BM25 index invalidated — will rebuild on next query.")

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _fetch_by_ids(self, chunk_ids: List[str]) -> Dict[str, SearchResult]:
        """Fetch chunk texts+metadata from Chroma by exact IDs."""
        if not chunk_ids:
            return {}
        try:
            raw = self.vector_store.collection.get(
                ids=chunk_ids,
                include=["documents", "metadatas"],
            )
            result_map: Dict[str, SearchResult] = {}
            for cid, text, meta in zip(raw["ids"], raw["documents"], raw["metadatas"]):
                result_map[cid] = SearchResult(
                    chunk_id=cid,
                    text=text,
                    source=meta.get("source", ""),
                    file_path=meta.get("file_path", ""),
                    page=int(meta["page"]) if meta.get("page") else None,
                    section=meta.get("section") or None,
                    doc_type=meta.get("doc_type", ""),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    score=0.0,  # no dense score for BM25-only hits
                    metadata=meta,
                )
            return result_map
        except Exception as exc:
            logger.warning("Failed to fetch chunks by ID: %s", exc)
            return {}
