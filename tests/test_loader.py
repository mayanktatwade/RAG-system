"""
Tests for src.ingestion.loader
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from src.ingestion.loader import Document, DocumentLoader, _clean_text, _extract_first_heading


# ─────────────────────────────────────────────────────────────────────────────
# Unit tests — Utilities
# ─────────────────────────────────────────────────────────────────────────────

class TestCleanText:
    def test_collapses_multiple_newlines(self):
        text = "line1\n\n\n\n\nline2"
        result = _clean_text(text)
        assert "\n\n\n" not in result
        assert "line1" in result
        assert "line2" in result

    def test_normalises_spaces(self):
        text = "word1   word2\t\tword3"
        result = _clean_text(text)
        assert "   " not in result
        assert "\t" not in result

    def test_strips_leading_trailing(self):
        assert _clean_text("  hello  ") == "hello"

    def test_empty_string(self):
        assert _clean_text("") == ""


class TestExtractFirstHeading:
    def test_extracts_h1(self):
        md = "# My Title\n\nSome text."
        assert _extract_first_heading(md) == "My Title"

    def test_extracts_h2(self):
        md = "Some intro\n## Section\n\nContent."
        assert _extract_first_heading(md) == "Section"

    def test_no_heading_returns_none(self):
        assert _extract_first_heading("No headings here.") is None

    def test_strips_extra_spaces(self):
        md = "#   Spaced Title   "
        result = _extract_first_heading(md)
        assert result == "Spaced Title"


# ─────────────────────────────────────────────────────────────────────────────
# DocumentLoader tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDocumentLoader:
    def test_load_markdown(self, sample_markdown_file: Path):
        loader = DocumentLoader()
        docs = loader.load_file(sample_markdown_file)

        assert len(docs) == 1
        doc = docs[0]
        assert isinstance(doc, Document)
        assert doc.doc_type == "md"
        assert doc.source == "rate_limit.md"
        assert "Rate Limiting Policy" in doc.text
        assert doc.section == "Rate Limiting Policy"
        assert doc.page is None
        assert doc.file_path == str(sample_markdown_file.resolve())

    def test_load_txt(self, sample_txt_file: Path):
        loader = DocumentLoader()
        docs = loader.load_file(sample_txt_file)

        assert len(docs) == 1
        doc = docs[0]
        assert doc.doc_type == "txt"
        assert "retry policy" in doc.text.lower()

    def test_load_dir_finds_all_files(self, sample_docs_dir: Path):
        loader = DocumentLoader()
        docs = loader.load_dir(sample_docs_dir)

        assert len(docs) >= 2
        sources = {d.source for d in docs}
        assert "api_policy.md" in sources
        assert "intro.txt" in sources

    def test_load_dir_empty(self, tmp_path: Path):
        loader = DocumentLoader()
        docs = loader.load_dir(tmp_path)
        assert docs == []

    def test_file_not_found(self):
        loader = DocumentLoader()
        with pytest.raises(FileNotFoundError):
            loader.load_file("nonexistent_file.md")

    def test_unsupported_extension(self, tmp_path: Path):
        f = tmp_path / "data.xyz"
        f.write_text("data")
        loader = DocumentLoader()
        with pytest.raises(ValueError, match="Unsupported file type"):
            loader.load_file(f)

    def test_not_a_directory(self, tmp_path: Path):
        f = tmp_path / "file.txt"
        f.write_text("hello")
        loader = DocumentLoader()
        with pytest.raises(NotADirectoryError):
            loader.load_dir(f)

    def test_html_loading(self, tmp_path: Path):
        html = tmp_path / "page.html"
        html.write_text(
            "<html><head><title>Test</title></head>"
            "<body><h1>Main Title</h1><p>Content here.</p></body></html>",
            encoding="utf-8",
        )
        loader = DocumentLoader()
        docs = loader.load_file(html)
        assert len(docs) == 1
        doc = docs[0]
        assert doc.doc_type == "html"
        assert "Content here" in doc.text
        assert doc.section == "Main Title"
