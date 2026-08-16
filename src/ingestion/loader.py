"""
Document Loader
===============
Loads documents of various formats (PDF, DOCX, Markdown, HTML) into a
normalised ``Document`` dataclass, preserving source metadata for citation.

Supported formats:
    - ``.pdf``   — via pdfplumber (text + page numbers)
    - ``.docx``  — via python-docx
    - ``.md``    — raw text + heading extraction
    - ``.html``  — via BeautifulSoup
    - ``.txt``   — plain read

Usage::

    from src.ingestion.loader import DocumentLoader
    loader = DocumentLoader()
    docs = loader.load_dir("docs/raw")
    for doc in docs:
        print(doc.source, doc.page, doc.text[:100])
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional

logger = logging.getLogger(__name__)

# ── Supported extensions ──────────────────────────────────────────────────────
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".md", ".markdown", ".html", ".htm", ".txt"}


# ─────────────────────────────────────────────────────────────────────────────
# Data Model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Document:
    """A single logical document or page, ready for chunking.

    Attributes:
        text:      Full extracted text content.
        source:    Original filename (e.g. ``policy.pdf``).
        file_path: Absolute path to the source file.
        page:      1-indexed page number (None for non-paginated formats).
        section:   Detected section heading, if any.
        doc_type:  File extension without the leading dot (``pdf``, ``md`` …).
        metadata:  Arbitrary extra key-value pairs for downstream use.
    """

    text: str
    source: str
    file_path: str
    page: Optional[int] = None
    section: Optional[str] = None
    doc_type: str = "txt"
    metadata: dict = field(default_factory=dict)

    def __repr__(self) -> str:  # pragma: no cover
        snippet = self.text[:60].replace("\n", " ")
        return (
            f"Document(source={self.source!r}, page={self.page}, "
            f"doc_type={self.doc_type!r}, text={snippet!r}…)"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Loader
# ─────────────────────────────────────────────────────────────────────────────

class DocumentLoader:
    """Dispatch loader — routes each file to the appropriate parser."""

    def load_file(self, path: Path | str) -> List[Document]:
        """Load a single file and return a list of ``Document`` objects.

        PDF files may return multiple documents (one per page); other formats
        return a single document.

        Args:
            path: Absolute or relative path to the file.

        Returns:
            List of ``Document`` instances.

        Raises:
            ValueError: If the file extension is not supported.
            FileNotFoundError: If the file does not exist.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {ext!r}. "
                f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )

        logger.debug("Loading %s (%s)", path.name, ext)

        dispatch = {
            ".pdf": self._load_pdf,
            ".docx": self._load_docx,
            ".md": self._load_markdown,
            ".markdown": self._load_markdown,
            ".html": self._load_html,
            ".htm": self._load_html,
            ".txt": self._load_txt,
        }
        docs = list(dispatch[ext](path))
        logger.info("Loaded %d document(s) from %s", len(docs), path.name)
        return docs

    def load_dir(
        self,
        directory: Path | str,
        recursive: bool = True,
    ) -> List[Document]:
        """Walk a directory and load all supported files.

        Args:
            directory: Path to the directory containing documents.
            recursive: Whether to recurse into sub-directories.

        Returns:
            Flat list of all ``Document`` instances from all files.
        """
        directory = Path(directory)
        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory}")

        glob = "**/*" if recursive else "*"
        files = [
            p for p in directory.glob(glob)
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]

        if not files:
            logger.warning("No supported files found in %s", directory)
            return []

        logger.info("Found %d file(s) in %s", len(files), directory)

        all_docs: List[Document] = []
        errors: List[str] = []
        for f in sorted(files):
            try:
                all_docs.extend(self.load_file(f))
            except Exception as exc:
                logger.error("Failed to load %s: %s", f.name, exc)
                errors.append(f"{f.name}: {exc}")

        if errors:
            logger.warning("%d file(s) failed to load.", len(errors))

        logger.info("Total documents loaded: %d", len(all_docs))
        return all_docs

    # ── Format-specific parsers ───────────────────────────────────────────────

    def _load_pdf(self, path: Path) -> Iterator[Document]:
        """Load a PDF file, yielding one Document per page."""
        try:
            import pdfplumber
        except ImportError as e:
            raise ImportError(
                "pdfplumber is required for PDF support. "
                "Install it with: pip install pdfplumber"
            ) from e

        with pdfplumber.open(path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                text = _clean_text(text)
                if not text.strip():
                    logger.debug("Page %d of %s is empty — skipping.", page_num, path.name)
                    continue
                yield Document(
                    text=text,
                    source=path.name,
                    file_path=str(path.resolve()),
                    page=page_num,
                    doc_type="pdf",
                    metadata={
                        "total_pages": len(pdf.pages),
                    },
                )

    def _load_docx(self, path: Path) -> Iterator[Document]:
        """Load a DOCX file as a single Document."""
        try:
            import docx
        except ImportError as e:
            raise ImportError(
                "python-docx is required for DOCX support. "
                "Install it with: pip install python-docx"
            ) from e

        doc = docx.Document(str(path))

        # Extract headings and body text together, annotating current section
        lines: List[str] = []
        current_section: Optional[str] = None

        for para in doc.paragraphs:
            txt = para.text.strip()
            if not txt:
                continue
            if para.style.name.startswith("Heading"):
                current_section = txt
            lines.append(txt)

        full_text = _clean_text("\n".join(lines))

        yield Document(
            text=full_text,
            source=path.name,
            file_path=str(path.resolve()),
            section=current_section,
            doc_type="docx",
        )

    def _load_markdown(self, path: Path) -> Iterator[Document]:
        """Load a Markdown file as a single Document, extracting top heading."""
        raw = path.read_text(encoding="utf-8", errors="replace")
        section = _extract_first_heading(raw)
        text = _clean_text(raw)
        yield Document(
            text=text,
            source=path.name,
            file_path=str(path.resolve()),
            section=section,
            doc_type="md",
        )

    def _load_html(self, path: Path) -> Iterator[Document]:
        """Load an HTML file, stripping tags, as a single Document."""
        try:
            from bs4 import BeautifulSoup
        except ImportError as e:
            raise ImportError(
                "beautifulsoup4 is required for HTML support. "
                "Install it with: pip install beautifulsoup4"
            ) from e

        raw = path.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(raw, "lxml")

        # Remove script/style noise
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()

        section = soup.find("h1")
        section_text = section.get_text(strip=True) if section else None

        text = _clean_text(soup.get_text(separator="\n"))
        yield Document(
            text=text,
            source=path.name,
            file_path=str(path.resolve()),
            section=section_text,
            doc_type="html",
        )

    def _load_txt(self, path: Path) -> Iterator[Document]:
        """Load a plain text file as a single Document."""
        text = path.read_text(encoding="utf-8", errors="replace")
        text = _clean_text(text)
        yield Document(
            text=text,
            source=path.name,
            file_path=str(path.resolve()),
            doc_type="txt",
        )


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def _clean_text(text: str) -> str:
    """Normalise whitespace and remove non-printable characters."""
    # Replace various Unicode whitespace with regular space
    text = re.sub(r"[^\S\n]+", " ", text)
    # Collapse 3+ consecutive newlines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_first_heading(markdown_text: str) -> Optional[str]:
    """Extract the first ATX-style Markdown heading (# …)."""
    for line in markdown_text.splitlines():
        match = re.match(r"^#{1,6}\s+(.+)$", line.strip())
        if match:
            return match.group(1).strip()
    return None
