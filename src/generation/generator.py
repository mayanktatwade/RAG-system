"""
Generator
=========
Builds a grounded-answer prompt from retrieved chunks, calls the LLM,
and maps cited chunk IDs back to human-readable source references.

Grounding contract enforced in the system prompt:
    - The model MUST cite inline using ``[CHUNK_ID]`` markers.
    - If the retrieved context does not contain the answer, the model MUST say so.
    - The model MUST NOT fabricate or infer beyond the provided context.

Supports Anthropic (Claude), OpenAI, and Groq backends via ``settings.llm_provider``.
Phase 2: AnswerResult now carries ``timings`` and ``faithfulness`` fields
attached by the pipeline after generation.

Usage::

    from src.generation.generator import Generator
    gen = Generator()
    answer = gen.generate("What is the retry policy?", retrieval_results)
    print(answer.text)
    for cite in answer.citations:
        print(cite)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional

from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config import settings
from src.retrieval.retriever import RetrievalResult

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Data Models
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Citation:
    """A resolved citation mapping a chunk ID to a human-readable reference.

    Attributes:
        chunk_id:    The UUID referenced in the answer text.
        short_id:    First 8 chars of chunk_id, as used in inline markers.
        source:      Filename.
        page:        Page number or None.
        section:     Section heading or None.
        label:       Human-readable label (e.g. ``"policy.pdf — p.3 — Auth"``)
        score:       Retrieval similarity score.
    """

    chunk_id: str
    short_id: str
    source: str
    page: Optional[int]
    section: Optional[str]
    label: str
    score: float

    def __str__(self) -> str:
        return f"[{self.short_id}] {self.label} (score={self.score:.2f})"


@dataclass
class AnswerResult:
    """The complete answer from the RAG pipeline.

    Attributes:
        question:     The original user question.
        text:         The model's answer with inline citation markers.
        citations:    List of resolved ``Citation`` objects found in the answer.
        all_chunks:   All retrieved chunks passed to the model (for the debug panel).
        model:        Model name used for generation.
        provider:     LLM provider name.
        refused:      True if the model indicated insufficient evidence.
        timings:      Dict with retrieve_s, generate_s, faithfulness_s, total_s.
                      Attached by the pipeline after generation.
        faithfulness: ``FaithfulnessResult`` or None.  Attached by the pipeline
                      if the faithfulness check is enabled.
    """

    question: str
    text: str
    citations: List[Citation]
    all_chunks: List[RetrievalResult]
    model: str
    provider: str
    refused: bool = False
    timings: dict = field(default_factory=dict)
    faithfulness: object = None  # FaithfulnessResult | None

    # Refusal phrases to detect
    _REFUSAL_PHRASES = [
        "i don't have enough information",
        "i do not have enough information",
        "insufficient evidence",
        "the context does not contain",
        "not mentioned in the provided",
        "cannot answer",
        "not enough information",
    ]

    def __post_init__(self) -> None:
        lower = self.text.lower()
        self.refused = any(phrase in lower for phrase in self._REFUSAL_PHRASES)


# ─────────────────────────────────────────────────────────────────────────────
# Prompt Builder
# ─────────────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are a precise, grounded document assistant. Your sole purpose is to answer \
questions based ONLY on the context chunks provided below.

STRICT RULES — you MUST follow these without exception:
1. Answer using ONLY information present in the provided context chunks.
2. Cite the source of EVERY factual claim inline using the chunk short ID, \
formatted as [CHUNK_ID] immediately after the claim. Use the 8-character short ID shown.
3. If the context does not contain sufficient information to answer the question, \
respond EXACTLY with:
   "I don't have enough information in the provided documents to answer this question."
   Do NOT guess, infer, or use any external knowledge.
4. Do NOT make up citations. Only cite chunk IDs that were actually provided.
5. Be concise and direct. Prefer bullet points for multi-part answers.
"""

def _build_user_message(
    question: str,
    chunks: List[RetrievalResult],
) -> str:
    """Format the retrieved chunks and question into the user turn."""
    context_parts = []
    for chunk in chunks:
        short_id = chunk.chunk_id[:8]
        header = f"[CHUNK_ID: {short_id}] Source: {chunk.citation}"
        context_parts.append(f"{header}\n{chunk.text}")

    context_block = "\n\n---\n\n".join(context_parts)

    return (
        f"CONTEXT CHUNKS:\n\n{context_block}\n\n"
        f"---\n\n"
        f"QUESTION: {question}\n\n"
        f"Answer (cite chunks inline using [CHUNK_ID]):"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Generator
# ─────────────────────────────────────────────────────────────────────────────

class Generator:
    """LLM-backed answer generator with inline citation enforcement.

    Args:
        provider:    ``"anthropic"`` or ``"openai"`` (default from settings).
        model:       Model name (default from settings).
        max_tokens:  Max completion tokens (default from settings).
        temperature: Sampling temperature (default from settings).
    """

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> None:
        self.provider = provider or settings.llm_provider
        self.model = model or settings.active_model
        self.max_tokens = max_tokens or settings.llm_max_tokens
        self.temperature = temperature if temperature is not None else settings.llm_temperature
        logger.info(
            "Generator configured: provider=%s, model=%s",
            self.provider,
            self.model,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def generate(
        self,
        question: str,
        retrieval_results: List[RetrievalResult],
    ) -> AnswerResult:
        """Generate a grounded answer for the given question.

        Args:
            question:          The user's question.
            retrieval_results: Retrieved chunks from the retriever.

        Returns:
            ``AnswerResult`` with answer text, citations, and metadata.
        """
        if not retrieval_results:
            logger.warning("No retrieval results — returning default refusal.")
            return AnswerResult(
                question=question,
                text="I don't have enough information in the provided documents to answer this question.",
                citations=[],
                all_chunks=[],
                model=self.model,
                provider=self.provider,
                refused=True,
            )

        user_message = _build_user_message(question, retrieval_results)
        logger.debug("Calling %s/%s …", self.provider, self.model)

        raw_answer = self._call_llm(user_message)

        citations = self._resolve_citations(raw_answer, retrieval_results)

        return AnswerResult(
            question=question,
            text=raw_answer,
            citations=citations,
            all_chunks=retrieval_results,
            model=self.model,
            provider=self.provider,
        )

    # ── LLM Dispatch ─────────────────────────────────────────────────────────

    def _call_llm(self, user_message: str) -> str:
        """Route to the correct LLM backend."""
        if self.provider == "anthropic":
            return self._call_anthropic(user_message)
        elif self.provider == "openai":
            return self._call_openai(user_message)
        elif self.provider == "groq":
            return self._call_groq(user_message)
        else:
            raise ValueError(f"Unknown LLM provider: {self.provider!r}")

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(3),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _call_anthropic(self, user_message: str) -> str:
        try:
            import anthropic
        except ImportError as e:
            raise ImportError(
                "anthropic is required. Install it with: pip install anthropic"
            ) from e

        if not settings.anthropic_api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is not set. Add it to your .env file."
            )

        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        response = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )
        return response.content[0].text.strip()

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(3),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _call_openai(self, user_message: str) -> str:
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError(
                "openai is required. Install it with: pip install openai"
            ) from e

        if not settings.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is not set. Add it to your .env file."
            )

        client = OpenAI(api_key=settings.openai_api_key)
        response = client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        )
        return response.choices[0].message.content.strip()

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(3),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _call_groq(self, user_message: str) -> str:
        try:
            from groq import Groq
        except ImportError as e:
            raise ImportError(
                "groq is required. Install it with: pip install groq"
            ) from e

        if not settings.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. Add it to your .env file."
            )

        # Use rotating key client from benchmark.groq_client if available,
        # otherwise fall back to the single key in settings
        try:
            from benchmark.groq_client import call_groq_with_messages
            return call_groq_with_messages(
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user",   "content": user_message},
                ],
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
        except ImportError:
            # Fallback: direct Groq call with single key (no rotation)
            client = Groq(api_key=settings.groq_api_key)
            response = client.chat.completions.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user",   "content": user_message},
                ],
            )
            return response.choices[0].message.content.strip()

    # ── Citation Resolution ───────────────────────────────────────────────────

    def _resolve_citations(
        self,
        answer_text: str,
        chunks: List[RetrievalResult],
    ) -> List[Citation]:
        """Extract inline [CHUNK_ID] markers and map them to source metadata.

        Args:
            answer_text: Raw LLM output containing [xxxxxxxx] markers.
            chunks:      Retrieval results (used as a lookup table).

        Returns:
            Deduplicated list of ``Citation`` objects, in order of first appearance.
        """
        # Build short_id → chunk lookup
        id_map = {c.chunk_id[:8]: c for c in chunks}

        # Find all [xxxxxxxx] markers (8-char hex-looking strings)
        found_ids = re.findall(r"\[([0-9a-fA-F\-]{6,36})\]", answer_text)

        seen: set[str] = set()
        citations: List[Citation] = []

        for raw_id in found_ids:
            # Normalise: try first 8 chars
            short_id = raw_id[:8]
            if short_id in seen:
                continue
            if short_id not in id_map:
                logger.debug("Cited ID %r not found in retrieval results.", short_id)
                continue
            seen.add(short_id)
            chunk = id_map[short_id]
            citations.append(
                Citation(
                    chunk_id=chunk.chunk_id,
                    short_id=short_id,
                    source=chunk.source,
                    page=chunk.page,
                    section=chunk.section,
                    label=chunk.citation,
                    score=chunk.score,
                )
            )

        logger.debug("Resolved %d citation(s) in answer.", len(citations))
        return citations
