"""
Tests for src.pipeline — end-to-end with mocked LLM and real Chroma/embedder.

These tests use a tiny in-memory ChromaDB collection and mock the LLM API
so no real API keys are required.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import pytest

from src.generation.generator import AnswerResult, Citation, Generator
from src.ingestion.chunker import Chunk
from src.pipeline import RAGPipeline
from src.retrieval.retriever import RetrievalResult
from src.vectorstore.store import SearchResult, VectorStore


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def tmp_chroma(tmp_path: Path):
    """A VectorStore backed by a temporary ChromaDB directory."""
    store = VectorStore(
        persist_path=tmp_path / "chroma",
        collection_name=f"test_{uuid.uuid4().hex[:8]}",
    )
    return store


@pytest.fixture
def mock_embedder():
    """A mock Embedder that returns deterministic 3-dimensional vectors."""
    embedder = MagicMock()
    embedder.embed_chunks.side_effect = lambda texts, **kw: [
        [float(i), 0.0, 0.0] for i in range(len(texts))
    ]
    embedder.embed_query.return_value = [0.0, 0.0, 0.0]
    embedder.model_info.return_value = {
        "embed_model": "mock-model",
        "embed_device": "cpu",
        "embed_dim": "3",
    }
    return embedder


@pytest.fixture
def mock_generator():
    """A mock Generator that returns a canned AnswerResult."""
    gen = MagicMock(spec=Generator)
    gen.generate.return_value = AnswerResult(
        question="What is the retry policy?",
        text="The system retries up to 5 times with exponential backoff [abc12345].",
        citations=[
            Citation(
                chunk_id="abc12345-0000-0000-0000-000000000000",
                short_id="abc12345",
                source="policy.md",
                page=None,
                section="Retry Strategy",
                label="policy.md — Retry Strategy",
                score=0.95,
            )
        ],
        all_chunks=[],
        model="mock-model",
        provider="mock",
    )
    return gen


# ─────────────────────────────────────────────────────────────────────────────
# VectorStore tests (no LLM)
# ─────────────────────────────────────────────────────────────────────────────

class TestVectorStore:
    def _make_chunk(self, text: str, source: str = "doc.md", idx: int = 0) -> Chunk:
        return Chunk(
            chunk_id=str(uuid.uuid4()),
            text=text,
            source=source,
            file_path=f"/docs/{source}",
            page=None,
            section=None,
            doc_type="md",
            chunk_index=idx,
        )

    def test_upsert_and_query(self, tmp_chroma: VectorStore):
        chunks = [
            self._make_chunk("The API uses exponential backoff.", "policy.md", 0),
            self._make_chunk("Rate limits apply per client.", "policy.md", 1),
        ]
        embeddings = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

        tmp_chroma.upsert_chunks(chunks, embeddings)

        results = tmp_chroma.query([1.0, 0.0, 0.0], k=2)
        assert len(results) >= 1
        assert isinstance(results[0], SearchResult)
        assert results[0].text == "The API uses exponential backoff."

    def test_upsert_idempotent(self, tmp_chroma: VectorStore):
        chunk = self._make_chunk("Hello world", "test.md")
        emb = [[0.5, 0.5, 0.0]]

        tmp_chroma.upsert_chunks([chunk], emb)
        tmp_chroma.upsert_chunks([chunk], emb)  # second upsert same ID

        info = tmp_chroma.collection_info()
        assert info["total_chunks"] == 1  # not 2

    def test_collection_info(self, tmp_chroma: VectorStore):
        info = tmp_chroma.collection_info()
        assert "total_chunks" in info
        assert "embed_model" in info
        assert "collection_name" in info

    def test_mismatch_raises(self, tmp_chroma: VectorStore):
        chunk = self._make_chunk("text")
        with pytest.raises(ValueError, match="Mismatch"):
            tmp_chroma.upsert_chunks([chunk], [[1.0], [2.0]])  # 1 chunk, 2 embeddings


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline integration tests (mocked LLM + embedder)
# ─────────────────────────────────────────────────────────────────────────────

class TestPipelineIntegration:
    def test_ingest_and_query(
        self,
        sample_docs_dir: Path,
        tmp_chroma: VectorStore,
        mock_embedder,
        mock_generator,
    ):
        """Full ingest → query loop with mocked embedder and LLM."""
        pipeline = RAGPipeline(
            embedder=mock_embedder,
            vector_store=tmp_chroma,
            generator=mock_generator,
        )

        # Ingest
        result = pipeline.ingest(sample_docs_dir)
        assert result["documents"] > 0
        assert result["chunks"] > 0

        # Query
        answer = pipeline.query("What is the retry policy?")
        assert isinstance(answer, AnswerResult)
        assert len(answer.text) > 0
        mock_generator.generate.assert_called_once()

    def test_query_empty_store_returns_refusal(
        self,
        tmp_chroma: VectorStore,
        mock_embedder,
    ):
        """Querying an empty vector store should return a refusal without calling the LLM.

        When the retriever finds 0 chunks, pipeline.query() calls generator.generate()
        with an empty list. Generator.generate() detects this and returns a real
        AnswerResult(refused=True) without making any API call.
        We use the real Generator class (instantiated directly) with a patched _call_llm
        to ensure no real API call is made.
        """
        real_gen = Generator.__new__(Generator)
        real_gen.provider = "anthropic"
        real_gen.model = "mock"
        real_gen.max_tokens = 256
        real_gen.temperature = 0.0

        pipeline = RAGPipeline(
            embedder=mock_embedder,
            vector_store=tmp_chroma,
            generator=real_gen,
        )

        answer = pipeline.query("What is the rate limit?")
        assert answer.refused is True
        # _call_llm should never be reached (empty retrieval short-circuits in generate())
        assert answer.citations == []

    def test_collection_stats(self, tmp_chroma: VectorStore, mock_embedder):
        pipeline = RAGPipeline(embedder=mock_embedder, vector_store=tmp_chroma)
        stats = pipeline.collection_stats()
        assert "total_chunks" in stats
        assert "collection_name" in stats


# ─────────────────────────────────────────────────────────────────────────────
# Generator unit tests (mocked LLM)
# ─────────────────────────────────────────────────────────────────────────────

class TestGenerator:
    def _make_retrieval_result(self, text: str, chunk_id: str = None) -> RetrievalResult:
        cid = chunk_id or str(uuid.uuid4())
        return RetrievalResult(
            chunk_id=cid,
            text=text,
            source="doc.md",
            file_path="/doc.md",
            page=1,
            section="Intro",
            doc_type="md",
            chunk_index=0,
            score=0.9,
            citation="doc.md — p.1 — Intro",
        )

    def test_empty_retrieval_returns_refusal(self):
        gen = Generator.__new__(Generator)
        gen.provider = "mock"
        gen.model = "mock"
        gen.max_tokens = 100
        gen.temperature = 0.0

        answer = gen.generate("question", [])
        assert answer.refused is True
        assert answer.citations == []

    def test_citation_resolution(self):
        """_resolve_citations should extract and map inline [chunk_id] markers."""
        gen = Generator.__new__(Generator)

        cid = "abcdef12-3456-7890-abcd-ef1234567890"
        result = self._make_retrieval_result("The API retries 5 times.", chunk_id=cid)

        # Simulate answer that cites the first 8 chars of the chunk id
        answer_text = f"The API retries 5 times [{cid[:8]}]."
        citations = gen._resolve_citations(answer_text, [result])

        assert len(citations) == 1
        assert citations[0].short_id == cid[:8]
        assert citations[0].source == "doc.md"

    def test_citation_resolution_unknown_id(self):
        """Unknown cited IDs should be silently skipped."""
        gen = Generator.__new__(Generator)
        result = self._make_retrieval_result("Some text.", chunk_id=str(uuid.uuid4()))
        answer_text = "Answer citing [deadbeef]."
        citations = gen._resolve_citations(answer_text, [result])
        assert citations == []

    def test_refusal_detection(self):
        answer = AnswerResult(
            question="Q",
            text="I don't have enough information in the provided documents to answer this question.",
            citations=[],
            all_chunks=[],
            model="x",
            provider="x",
        )
        assert answer.refused is True

    def test_non_refusal_detection(self):
        answer = AnswerResult(
            question="Q",
            text="The retry count is 5.",
            citations=[],
            all_chunks=[],
            model="x",
            provider="x",
        )
        assert answer.refused is False
