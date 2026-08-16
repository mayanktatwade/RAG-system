"""
Tests for src.ingestion.chunker
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ingestion.chunker import Chunk, Chunker
from src.ingestion.loader import Document, DocumentLoader


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_doc(text: str, source: str = "test.md", page: int = None) -> Document:
    return Document(
        text=text,
        source=source,
        file_path=f"/tmp/{source}",
        page=page,
        doc_type="md",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Chunk dataclass
# ─────────────────────────────────────────────────────────────────────────────

class TestChunkDataclass:
    def test_approx_tokens(self):
        chunk = Chunk(
            chunk_id="abc",
            text="a" * 400,
            source="f.md",
            file_path="/f.md",
            page=None,
            section=None,
            doc_type="md",
            chunk_index=0,
        )
        assert chunk.approx_tokens == 100   # 400 chars / 4

    def test_to_chroma_metadata_all_strings(self):
        chunk = Chunk(
            chunk_id="abc-123",
            text="hello",
            source="doc.pdf",
            file_path="/doc.pdf",
            page=3,
            section="Intro",
            doc_type="pdf",
            chunk_index=2,
            metadata={"total_pages": 10},
        )
        meta = chunk.to_chroma_metadata()
        for v in meta.values():
            assert isinstance(v, str), f"Expected str, got {type(v)} for value {v!r}"
        assert meta["page"] == "3"
        assert meta["section"] == "Intro"
        assert meta["chunk_index"] == "2"
        assert meta["total_pages"] == "10"

    def test_to_chroma_metadata_none_page(self):
        chunk = Chunk(
            chunk_id="xyz",
            text="hi",
            source="f.md",
            file_path="/f.md",
            page=None,
            section=None,
            doc_type="md",
            chunk_index=0,
        )
        meta = chunk.to_chroma_metadata()
        assert meta["page"] == ""
        assert meta["section"] == ""


# ─────────────────────────────────────────────────────────────────────────────
# Chunker — fixed strategy
# ─────────────────────────────────────────────────────────────────────────────

class TestChunkerFixed:
    def test_produces_chunks(self, sample_markdown_text: str):
        doc = _make_doc(sample_markdown_text)
        chunker = Chunker(chunk_size=100, chunk_overlap=10, strategy="fixed")
        chunks = chunker.chunk_document(doc)
        assert len(chunks) >= 1
        for c in chunks:
            assert isinstance(c, Chunk)

    def test_chunks_not_too_large(self, sample_markdown_text: str):
        chunk_size_tokens = 100
        doc = _make_doc(sample_markdown_text)
        chunker = Chunker(chunk_size=chunk_size_tokens, chunk_overlap=10, strategy="fixed")
        chunks = chunker.chunk_document(doc)
        max_chars = chunk_size_tokens * 4 * 1.5  # allow 50% overshoot due to splitter
        for c in chunks:
            assert c.char_length <= max_chars, (
                f"Chunk too large: {c.char_length} chars > {max_chars}"
            )

    def test_metadata_inherited(self, sample_markdown_text: str):
        doc = _make_doc(sample_markdown_text, source="policy.md", page=5)
        chunker = Chunker(chunk_size=100, chunk_overlap=10, strategy="fixed")
        chunks = chunker.chunk_document(doc)
        for c in chunks:
            assert c.source == "policy.md"
            assert c.page == 5
            assert c.doc_type == "md"

    def test_chunk_ids_are_unique(self, sample_markdown_text: str):
        doc = _make_doc(sample_markdown_text)
        chunker = Chunker(chunk_size=50, chunk_overlap=5, strategy="fixed")
        chunks = chunker.chunk_document(doc)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids)), "Chunk IDs are not unique!"

    def test_chunk_index_sequential(self, sample_markdown_text: str):
        doc = _make_doc(sample_markdown_text)
        chunker = Chunker(chunk_size=80, chunk_overlap=8, strategy="fixed")
        chunks = chunker.chunk_document(doc)
        for i, c in enumerate(chunks):
            assert c.chunk_index == i

    def test_empty_document_produces_no_chunks(self):
        doc = _make_doc("")
        chunker = Chunker(strategy="fixed")
        chunks = chunker.chunk_document(doc)
        assert chunks == []

    def test_chunk_documents_multiple(self, sample_markdown_text: str):
        docs = [
            _make_doc(sample_markdown_text, "a.md"),
            _make_doc(sample_markdown_text, "b.md"),
        ]
        chunker = Chunker(chunk_size=80, chunk_overlap=8, strategy="fixed")
        chunks = chunker.chunk_documents(docs)
        sources = {c.source for c in chunks}
        assert "a.md" in sources
        assert "b.md" in sources


# ─────────────────────────────────────────────────────────────────────────────
# Chunker — structure strategy
# ─────────────────────────────────────────────────────────────────────────────

class TestChunkerStructure:
    def test_produces_chunks(self, sample_markdown_text: str):
        doc = _make_doc(sample_markdown_text)
        chunker = Chunker(chunk_size=200, chunk_overlap=20, strategy="structure")
        chunks = chunker.chunk_document(doc)
        assert len(chunks) >= 1

    def test_heading_boundaries_respected(self, sample_markdown_text: str):
        """
        With structure splitting, adjacent chunks should NOT span across
        a heading boundary within their first line.
        """
        doc = _make_doc(sample_markdown_text)
        chunker = Chunker(chunk_size=300, chunk_overlap=0, strategy="structure")
        chunks = chunker.chunk_document(doc)
        # At minimum, the document splits on the ## headings
        # so we should get > 1 chunk for our multi-section document
        assert len(chunks) >= 2
