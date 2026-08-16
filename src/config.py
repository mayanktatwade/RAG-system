"""
Configuration
=============
Central settings loaded from environment variables / .env file.
Every tuneable knob lives here — no magic strings scattered elsewhere.

Usage:
    from src.config import settings
    print(settings.top_k)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# ─────────────────────────────────────────────────────────────────────────────
# Settings Model
# ─────────────────────────────────────────────────────────────────────────────

class Settings(BaseSettings):
    """All runtime configuration sourced from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM ──────────────────────────────────────────────────────────────────
    llm_provider: Literal["anthropic", "openai", "groq"] = Field(
        default="anthropic",
        description="Which LLM backend to use.",
    )
    anthropic_api_key: str = Field(default="", description="Anthropic API key.")
    openai_api_key: str = Field(default="", description="OpenAI API key.")
    groq_api_key: str = Field(default="", description="Groq API key.")
    anthropic_model: str = Field(
        default="claude-sonnet-4-5",
        description="Anthropic model name.",
    )
    openai_model: str = Field(
        default="gpt-4o-mini",
        description="OpenAI model name.",
    )
    groq_model: str = Field(
        default="llama-3.3-70b-versatile",
        description="Groq model name (see https://console.groq.com/docs/models).",
    )
    llm_max_tokens: int = Field(
        default=2048,
        description="Maximum tokens in the LLM completion.",
    )
    llm_temperature: float = Field(
        default=0.1,
        description="Sampling temperature — low for grounded factual answers.",
        ge=0.0,
        le=2.0,
    )

    # ── Embeddings ───────────────────────────────────────────────────────────
    embed_model: str = Field(
        default="BAAI/bge-base-en-v1.5",
        description="HuggingFace model ID for sentence-transformers.",
    )
    embed_device: str = Field(
        default="cpu",
        description="Device for embedding inference: 'cpu' or 'cuda'.",
    )

    # ── Vector Store ─────────────────────────────────────────────────────────
    chroma_path: Path = Field(
        default=Path("./data/chroma"),
        description="Directory where ChromaDB persists its data.",
    )
    chroma_collection: str = Field(
        default="rag_documents",
        description="Name of the Chroma collection.",
    )

    # ── Chunking ─────────────────────────────────────────────────────────────
    chunk_size: int = Field(
        default=600,
        description="Approximate max tokens per chunk (4 chars ≈ 1 token).",
        gt=0,
    )
    chunk_overlap: int = Field(
        default=80,
        description="Token overlap between consecutive chunks.",
        ge=0,
    )
    chunk_strategy: Literal["fixed", "structure"] = Field(
        default="fixed",
        description="'fixed' = RecursiveCharacterTextSplitter; "
                    "'structure' = heading/paragraph-aware.",
    )

    # ── Retrieval ────────────────────────────────────────────────────────────
    top_k: int = Field(
        default=5,
        description="Number of chunks to retrieve per query.",
        gt=0,
    )

    # ── Phase 2: Hybrid Retrieval ─────────────────────────────────────────────
    retrieval_mode: Literal["dense", "hybrid"] = Field(
        default="hybrid",
        description="'dense' = vector only; 'hybrid' = BM25 + dense with RRF fusion.",
    )
    hybrid_top_k: int = Field(
        default=20,
        description="Candidate pool size for each retriever before re-ranking.",
        gt=0,
    )

    # ── Phase 2: Re-ranking ───────────────────────────────────────────────────
    rerank_model: str = Field(
        default="BAAI/bge-reranker-base",
        description="HuggingFace cross-encoder model for re-ranking.",
    )
    rerank_top_n: int = Field(
        default=5,
        description="Number of chunks to keep after re-ranking.",
        gt=0,
    )
    rerank_threshold: float = Field(
        default=0.0,
        description="Minimum re-ranker score to include a chunk (0 = disabled).",
        ge=0.0,
        le=1.0,
    )
    rerank_device: str = Field(
        default="cpu",
        description=(
            "Device for the cross-encoder reranker: 'cpu' or 'cuda'. "
            "Defaults to cpu to avoid VRAM contention with the embedding model."
        ),
    )

    # ── Phase 2: Refusal & Grounding ─────────────────────────────────────────
    refusal_threshold: float = Field(
        default=0.0,
        description=(
            "If the top re-ranked score is below this value, return a refusal "
            "without calling the LLM. 0 = disabled."
        ),
        ge=0.0,
        le=1.0,
    )

    # ── Phase 2: Optional Enhancements ───────────────────────────────────────
    enable_query_rewrite: bool = Field(
        default=False,
        description="If True, expand/clarify the query via LLM before retrieval.",
    )
    faithfulness_check: bool = Field(
        default=False,
        description=(
            "If True, run a second-pass LLM judge to verify the answer is "
            "supported by cited chunks."
        ),
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO",
        description="Root logging level.",
    )

    # ── Validators ───────────────────────────────────────────────────────────
    @field_validator("chroma_path", mode="before")
    @classmethod
    def _coerce_path(cls, v: object) -> Path:
        return Path(v)  # type: ignore[arg-type]

    @field_validator("groq_api_key", "anthropic_api_key", "openai_api_key", mode="before")
    @classmethod
    def _strip_api_keys(cls, v: object) -> str:
        """Strip surrounding whitespace from API keys (common .env formatting issue)."""
        if isinstance(v, str):
            return v.strip()
        return v  # type: ignore[return-value]

    # ── Helpers ──────────────────────────────────────────────────────────────
    @property
    def active_api_key(self) -> str:
        """Return the API key for the selected provider."""
        if self.llm_provider == "anthropic":
            return self.anthropic_api_key
        if self.llm_provider == "groq":
            return self.groq_api_key
        return self.openai_api_key

    @property
    def active_model(self) -> str:
        """Return the model name for the selected provider."""
        if self.llm_provider == "anthropic":
            return self.anthropic_model
        if self.llm_provider == "groq":
            return self.groq_model
        return self.openai_model

    def configure_logging(self) -> None:
        """Apply log level to the root logger."""
        logging.basicConfig(
            level=self.log_level,
            format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        # Suppress known ChromaDB telemetry bug:
        # "capture() takes 1 positional argument but 3 were given"
        # This is a ChromaDB posthog client issue — completely harmless but
        # pollutes stderr and triggers PowerShell NativeCommandError.
        for _noisy in (
            "chromadb.telemetry",
            "chromadb.telemetry.product",
            "chromadb.telemetry.product.posthog",
        ):
            logging.getLogger(_noisy).setLevel(logging.CRITICAL)


# ─────────────────────────────────────────────────────────────────────────────
# Singleton
# ─────────────────────────────────────────────────────────────────────────────

settings = Settings()
settings.configure_logging()
