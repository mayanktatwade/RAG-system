"""
Query Rewriter
==============
Optional LLM-backed query expansion/clarification step that runs before
retrieval when ``settings.enable_query_rewrite = True``.

The rewriter calls the configured LLM with a short, focused prompt asking it
to make the query more specific and retrieval-friendly while preserving the
original intent.

Usage::

    from src.retrieval.query_rewriter import QueryRewriter

    rewriter = QueryRewriter()
    better_query = rewriter.rewrite("lbw?")
    # → "What is the LBW (Leg Before Wicket) rule in cricket?"
"""

from __future__ import annotations

import logging
from typing import Optional

from src.config import settings

logger = logging.getLogger(__name__)

_REWRITE_SYSTEM = (
    "You are a search-query optimisation assistant. "
    "Your ONLY job is to rewrite a vague or short user question into a more "
    "specific, self-contained query that will retrieve better results from a "
    "document search engine. "
    "Rules: (1) Preserve the original intent exactly. "
    "(2) Add relevant domain terms if the question is ambiguous. "
    "(3) Return ONLY the rewritten query — no explanation, no quotes."
)


# ─────────────────────────────────────────────────────────────────────────────
# Query Rewriter
# ─────────────────────────────────────────────────────────────────────────────

class QueryRewriter:
    """LLM-backed query rewriter.

    Uses the same LLM provider configured in ``settings`` to produce a
    retrieval-optimised version of the user question.

    Args:
        provider: LLM provider (default from settings).
        model:    Model name (default from settings).
    """

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.provider = provider or settings.llm_provider
        self.model = model or settings.active_model

    # ── Public API ────────────────────────────────────────────────────────────

    def rewrite(self, question: str) -> str:
        """Rewrite *question* for better retrieval performance.

        Args:
            question: The original user question.

        Returns:
            A rewritten query string.  Falls back to the original question if
            the LLM call fails (so retrieval is never blocked by rewriting).
        """
        if not question.strip():
            return question

        logger.info("Rewriting query: %r", question[:80])
        try:
            rewritten = self._call_llm(question)
            logger.info("Rewritten query: %r", rewritten[:80])
            return rewritten
        except Exception as exc:
            logger.warning(
                "Query rewriting failed (%s) — using original query.", exc
            )
            return question

    # ── LLM dispatch ──────────────────────────────────────────────────────────

    def _call_llm(self, question: str) -> str:
        user_msg = f"Original query: {question}\n\nRewritten query:"
        if self.provider == "anthropic":
            return self._call_anthropic(user_msg)
        elif self.provider == "openai":
            return self._call_openai(user_msg)
        elif self.provider == "groq":
            return self._call_groq(user_msg)
        else:
            raise ValueError(f"Unknown provider: {self.provider!r}")

    def _call_anthropic(self, user_msg: str) -> str:
        import anthropic
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        resp = client.messages.create(
            model=self.model,
            max_tokens=128,
            temperature=0.0,
            system=_REWRITE_SYSTEM,
            messages=[{"role": "user", "content": user_msg}],
        )
        return resp.content[0].text.strip()

    def _call_openai(self, user_msg: str) -> str:
        from openai import OpenAI
        client = OpenAI(api_key=settings.openai_api_key)
        resp = client.chat.completions.create(
            model=self.model,
            max_tokens=128,
            temperature=0.0,
            messages=[
                {"role": "system", "content": _REWRITE_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
        )
        return resp.choices[0].message.content.strip()

    def _call_groq(self, user_msg: str) -> str:
        from groq import Groq
        client = Groq(api_key=settings.groq_api_key)
        resp = client.chat.completions.create(
            model=self.model,
            max_tokens=128,
            temperature=0.0,
            messages=[
                {"role": "system", "content": _REWRITE_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
        )
        return resp.choices[0].message.content.strip()
