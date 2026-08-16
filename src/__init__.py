"""
Production RAG System
=====================
A production-grade Retrieval-Augmented Generation (RAG) pipeline
for grounded question-answering over private document collections.

Phase 1: Basic RAG Pipeline
  - Document ingestion (PDF, DOCX, Markdown, HTML)
  - Fixed-size + structure-aware chunking
  - Local embeddings via bge-base-en-v1.5
  - ChromaDB vector store
  - Top-k retrieval with cosine similarity
  - Grounded answer generation (Claude / OpenAI) with inline citations

Usage:
  python scripts/ingest.py docs/raw/
  python scripts/query.py "What is the rate-limiting strategy?"
  streamlit run app/streamlit_app.py
"""

__version__ = "0.1.0"
__author__ = "RAG System"
