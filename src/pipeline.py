"""
RAG Pipeline
============
Top-level orchestrator that wires together all Phase 2 components:
Ingestion → Chunking → Embedding → Vector Store → Hybrid Retrieval
→ BM25 + Dense → RRF → Cross-encoder Rerank → Refusal Gate → Generation
→ [optional] Faithfulness Check.

This is the single entry point for both the Streamlit app and the CLI scripts.

Usage::

    from src.pipeline import RAGPipeline

    pipeline = RAGPipeline()

    # One-time ingestion
    pipeline.ingest("docs/raw")

    # Query
    answer = pipeline.query("What is the retry policy?")
    print(answer.text)
    for citation in answer.citations:
        print(citation)
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

from src.config import settings
from src.embeddings.embedder import Embedder
from src.generation.generator import AnswerResult, Generator
from src.ingestion.chunker import Chunker
from src.ingestion.loader import DocumentLoader
from src.retrieval.retriever import Retriever
from src.vectorstore.store import VectorStore

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────

class RAGPipeline:
    """End-to-end RAG orchestrator (Phase 2).

    All components are created lazily to avoid loading models until actually
    needed.

    Args:
        embedder:     Override the default ``Embedder``.
        vector_store: Override the default ``VectorStore``.
        retriever:    Override the default ``Retriever``.
        generator:    Override the default ``Generator``.
    """

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        vector_store: Optional[VectorStore] = None,
        retriever: Optional[Retriever] = None,
        generator: Optional[Generator] = None,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._retriever = retriever
        self._generator = generator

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
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = Retriever(
                embedder=self.embedder,
                vector_store=self.vector_store,
            )
        return self._retriever

    @property
    def generator(self) -> Generator:
        if self._generator is None:
            self._generator = Generator()
        return self._generator

    # ── Public API ────────────────────────────────────────────────────────────

    def ingest(
        self,
        directory: str | Path,
        clear_existing: bool = False,
        recursive: bool = True,
    ) -> dict:
        """Ingest all supported documents from a directory.

        Steps:
            1. Load documents (PDF, DOCX, Markdown, HTML, TXT)
            2. Chunk documents
            3. Embed chunks
            4. Upsert into ChromaDB
            5. Invalidate BM25 index (rebuilt on next query)

        Args:
            directory:      Path to the directory containing documents.
            clear_existing: If True, drop the existing collection first
                            (full re-ingest).  Defaults to False (incremental).
            recursive:      Recurse into sub-directories.

        Returns:
            Summary dict with counts and timings.
        """
        directory = Path(directory)
        logger.info("=" * 60)
        logger.info("Starting ingestion from: %s", directory)
        t_start = time.perf_counter()

        if clear_existing:
            logger.warning("Clearing existing collection before re-ingest …")
            self.vector_store.delete_collection()

        # 1. Load
        t0 = time.perf_counter()
        loader = DocumentLoader()
        documents = loader.load_dir(directory, recursive=recursive)
        t_load = time.perf_counter() - t0
        logger.info("Loaded %d document(s) in %.2fs", len(documents), t_load)

        if not documents:
            logger.warning("No documents found in %s — ingestion aborted.", directory)
            return {"documents": 0, "chunks": 0, "elapsed_s": 0.0}

        # 2. Chunk
        t0 = time.perf_counter()
        chunker = Chunker()
        chunks = chunker.chunk_documents(documents)
        t_chunk = time.perf_counter() - t0
        logger.info("Produced %d chunk(s) in %.2fs", len(chunks), t_chunk)

        if not chunks:
            logger.warning("No chunks produced — ingestion aborted.")
            return {"documents": len(documents), "chunks": 0, "elapsed_s": 0.0}

        # 3. Embed
        t0 = time.perf_counter()
        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_chunks(texts)
        t_embed = time.perf_counter() - t0
        logger.info("Embedded %d chunk(s) in %.2fs", len(chunks), t_embed)

        # 4. Upsert
        t0 = time.perf_counter()
        self.vector_store.upsert_chunks(
            chunks=chunks,
            embeddings=embeddings,
            embed_model_info=self.embedder.model_info(),
        )
        t_upsert = time.perf_counter() - t0
        t_total = time.perf_counter() - t_start

        # 5. Invalidate BM25 index so it rebuilds on next query
        self.retriever.invalidate_bm25()

        logger.info(
            "Ingestion complete: %d docs, %d chunks in %.2fs "
            "(load=%.2fs, chunk=%.2fs, embed=%.2fs, upsert=%.2fs)",
            len(documents),
            len(chunks),
            t_total,
            t_load,
            t_chunk,
            t_embed,
            t_upsert,
        )

        return {
            "documents": len(documents),
            "chunks": len(chunks),
            "elapsed_s": round(t_total, 2),
            "timings": {
                "load_s": round(t_load, 2),
                "chunk_s": round(t_chunk, 2),
                "embed_s": round(t_embed, 2),
                "upsert_s": round(t_upsert, 2),
            },
        }

    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
    ) -> AnswerResult:
        """Answer a question using retrieved document context.

        Phase 2 steps:
            1. [optional] LLM query rewriting
            2. Hybrid retrieval: BM25 + dense → RRF → cross-encoder rerank
            3. Refusal gate: if empty results → return refusal (no LLM call)
            4. Generate grounded answer with the LLM
            5. [optional] Faithfulness check

        Args:
            question: The user's natural-language question.
            top_k:    Override the default number of final chunks.

        Returns:
            ``AnswerResult`` with answer text, citations, scores, and timings.
        """
        logger.info("=" * 60)
        logger.info("Query: %r", question[:100])
        t_start = time.perf_counter()

        # ── Retrieve (hybrid + rerank) ────────────────────────────────────────
        t0 = time.perf_counter()
        results = self.retriever.retrieve(question, k=top_k)
        t_retrieve = time.perf_counter() - t0

        # ── Refusal gate: empty results after reranking ───────────────────────
        if not results:
            t_total = time.perf_counter() - t_start
            logger.info(
                "Query refused in %.2fs (retrieve=%.2fs) — no chunks passed.",
                t_total,
                t_retrieve,
            )
            return AnswerResult(
                question=question,
                text=(
                    "I don't have enough information in the provided documents "
                    "to answer this question."
                ),
                citations=[],
                all_chunks=[],
                model=self.generator.model,
                provider=self.generator.provider,
                refused=True,
                timings={
                    "retrieve_s": round(t_retrieve, 2),
                    "generate_s": 0.0,
                    "faithfulness_s": 0.0,
                    "total_s": round(t_total, 2),
                },
            )

        # ── Generate ──────────────────────────────────────────────────────────
        t0 = time.perf_counter()
        answer = self.generator.generate(question, results)
        t_generate = time.perf_counter() - t0

        # ── Faithfulness check (optional) ─────────────────────────────────────
        t0 = time.perf_counter()
        if settings.faithfulness_check and not answer.refused:
            from src.generation.faithfulness import FaithfulnessChecker
            checker = FaithfulnessChecker()
            faith_result = checker.check(answer.text, results)
            answer.faithfulness = faith_result
            if not faith_result.is_faithful and not faith_result.skipped:
                logger.warning(
                    "Faithfulness check FAILED: %s", faith_result.explanation
                )
                answer.refused = True
                answer.text = (
                    f"⚠ The generated answer could not be verified against the "
                    f"source documents.\n\n"
                    f"Faithfulness check: {faith_result.explanation}"
                )
        t_faithfulness = time.perf_counter() - t0

        t_total = time.perf_counter() - t_start
        answer.timings = {
            "retrieve_s": round(t_retrieve, 2),
            "generate_s": round(t_generate, 2),
            "faithfulness_s": round(t_faithfulness, 2),
            "total_s": round(t_total, 2),
        }

        logger.info(
            "Query answered in %.2fs (retrieve=%.2fs, generate=%.2fs) | "
            "chunks=%d | citations=%d | refused=%s | mode=%s",
            t_total,
            t_retrieve,
            t_generate,
            len(results),
            len(answer.citations),
            answer.refused,
            settings.retrieval_mode,
        )

        return answer

    def collection_stats(self) -> dict:
        """Return statistics about the current vector store collection."""
        return self.vector_store.collection_info()
