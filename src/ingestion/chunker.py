"""
Chunker
=======
Splits ``Document`` objects into ``Chunk`` objects suitable for embedding.

Two strategies are supported, switchable via ``config.chunk_strategy``:

``fixed``
    Uses ``RecursiveCharacterTextSplitter`` with configurable token-approximate
    size and overlap.  Fast, predictable, and works well for most document
    types.

``structure``
    Splits first on Markdown headings / double-newline paragraph boundaries,
    then falls back to fixed-size splitting for oversized paragraphs.
    Produces semantically coherent chunks but is more expensive.

Every ``Chunk`` inherits full metadata from its parent ``Document`` so that
citations can be traced back to the exact source file + page.

Usage::

    from src.ingestion.chunker import Chunker
    from src.ingestion.loader import DocumentLoader

    docs = DocumentLoader().load_dir("docs/raw")
    chunks = Chunker().chunk_documents(docs)
    print(len(chunks), "chunks produced")
"""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass, field
from typing import List, Optional

from src.config import settings
from src.ingestion.loader import Document

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Data Model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    """A chunk of text ready for embedding and storage.

    Attributes:
        chunk_id:    Unique UUID (stable across re-runs if text is identical,
                     but we use random UUID for simplicity — upsert is idempotent).
        text:        The actual chunk text.
        source:      Original filename (e.g. ``policy.pdf``).
        file_path:   Absolute path to the source file.
        page:        Page number from the parent Document, or None.
        section:     Section heading from the parent Document, or None.
        doc_type:    File extension string.
        chunk_index: 0-based index within the parent document.
        metadata:    Arbitrary key-value pairs (forwarded to Chroma).
    """

    chunk_id: str
    text: str
    source: str
    file_path: str
    page: Optional[int]
    section: Optional[str]
    doc_type: str
    chunk_index: int
    metadata: dict = field(default_factory=dict)

    @property
    def char_length(self) -> int:
        return len(self.text)

    @property
    def approx_tokens(self) -> int:
        """Rough token estimate: 4 chars ≈ 1 token."""
        return self.char_length // 4

    def to_chroma_metadata(self) -> dict:
        """Flatten to a Chroma-compatible metadata dict (string values only)."""
        return {
            "source": self.source,
            "file_path": self.file_path,
            "page": str(self.page) if self.page is not None else "",
            "section": self.section or "",
            "doc_type": self.doc_type,
            "chunk_index": str(self.chunk_index),
            **{k: str(v) for k, v in self.metadata.items()},
        }

    def __repr__(self) -> str:  # pragma: no cover
        snippet = self.text[:60].replace("\n", " ")
        return (
            f"Chunk(id={self.chunk_id[:8]}…, source={self.source!r}, "
            f"page={self.page}, idx={self.chunk_index}, "
            f"~{self.approx_tokens}tok, text={snippet!r}…)"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Chunker
# ─────────────────────────────────────────────────────────────────────────────

class Chunker:
    """Converts ``Document`` objects into ``Chunk`` objects.

    Args:
        chunk_size:     Target chunk size in characters (default from settings).
        chunk_overlap:  Character overlap between chunks (default from settings).
        strategy:       ``"fixed"`` or ``"structure"`` (default from settings).
    """

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        strategy: Optional[str] = None,
    ) -> None:
        # Convert token-approximate settings to character counts (4 chars/token)
        self.chunk_size = (chunk_size or settings.chunk_size) * 4
        self.chunk_overlap = (chunk_overlap or settings.chunk_overlap) * 4
        self.strategy = strategy or settings.chunk_strategy
        logger.debug(
            "Chunker initialised: strategy=%s, size=%d chars, overlap=%d chars",
            self.strategy,
            self.chunk_size,
            self.chunk_overlap,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def chunk_documents(self, documents: List[Document]) -> List[Chunk]:
        """Chunk a list of Documents into a flat list of Chunks.

        Args:
            documents: List of ``Document`` objects from the loader.

        Returns:
            Flat list of ``Chunk`` objects with inherited metadata.
        """
        all_chunks: List[Chunk] = []
        for doc in documents:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)

        logger.info(
            "Chunked %d document(s) → %d chunk(s) [strategy=%s]",
            len(documents),
            len(all_chunks),
            self.strategy,
        )
        return all_chunks

    def chunk_document(self, document: Document) -> List[Chunk]:
        """Chunk a single Document.

        Args:
            document: A ``Document`` instance.

        Returns:
            List of ``Chunk`` objects.
        """
        if not document.text.strip():
            logger.debug("Document %s is empty — skipping.", document.source)
            return []

        if self.strategy == "structure":
            texts = self._structure_split(document.text)
        else:
            texts = self._fixed_split(document.text)

        chunks = [
            Chunk(
                chunk_id=str(uuid.uuid4()),
                text=t,
                source=document.source,
                file_path=document.file_path,
                page=document.page,
                section=document.section,
                doc_type=document.doc_type,
                chunk_index=i,
                metadata=dict(document.metadata),
            )
            for i, t in enumerate(texts)
            if t.strip()
        ]

        logger.debug(
            "Document %s (page %s) → %d chunk(s)",
            document.source,
            document.page,
            len(chunks),
        )
        return chunks

    # ── Splitting strategies ──────────────────────────────────────────────────

    def _fixed_split(self, text: str) -> List[str]:
        """RecursiveCharacterTextSplitter — the reliable workhorse."""
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
        except ImportError as e:
            raise ImportError(
                "langchain-text-splitters is required. "
                "Install it with: pip install langchain-text-splitters"
            ) from e

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
            length_function=len,
        )
        return splitter.split_text(text)

    def _structure_split(self, text: str) -> List[str]:
        """Structure-aware splitting: split on headings/paragraphs first,
        then further split any oversized segments with fixed splitting."""
        # Split on Markdown headings (## Title) or double newlines
        raw_segments = re.split(
            r"(?=^#{1,4}\s)",      # lookahead: keep heading at start of chunk
            text,
            flags=re.MULTILINE,
        )

        # Fall back to paragraph splitting if no headings found
        if len(raw_segments) <= 1:
            raw_segments = re.split(r"\n\n+", text)

        segments: List[str] = []
        for seg in raw_segments:
            seg = seg.strip()
            if not seg:
                continue
            if len(seg) <= self.chunk_size:
                segments.append(seg)
            else:
                # Segment too large — subdivide with fixed splitter
                segments.extend(self._fixed_split(seg))

        return segments
