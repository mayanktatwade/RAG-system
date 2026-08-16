"""
Faithfulness Checker
====================
Optional second-pass LLM judge that verifies the generated answer is fully
supported by the retrieved context chunks.

This is disabled by default (``settings.faithfulness_check = False``) because
it doubles the LLM cost per query.  Enable it via ``.env`` or the Streamlit UI
for high-stakes production scenarios.

Usage::

    from src.generation.faithfulness import FaithfulnessChecker, FaithfulnessResult
    from src.retrieval.retriever import RetrievalResult

    checker = FaithfulnessChecker()
    result = checker.check(answer_text, chunks)
    if not result.is_faithful:
        print("Warning:", result.explanation)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

from src.config import settings

logger = logging.getLogger(__name__)

_JUDGE_SYSTEM = """\
You are a faithfulness judge for a RAG (Retrieval-Augmented Generation) system.

Your task: determine whether the provided ANSWER is fully supported by the
CONTEXT CHUNKS, with no hallucinated facts, inferences, or external knowledge.

Respond with EXACTLY this format (two lines):
VERDICT: YES   (if the answer is fully supported)
VERDICT: NO    (if any claim in the answer is not supported or is hallucinated)
EXPLANATION: <one sentence explaining your verdict>
"""


# ─────────────────────────────────────────────────────────────────────────────
# Data Model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FaithfulnessResult:
    """Result of the faithfulness check.

    Attributes:
        is_faithful: True if every claim in the answer is supported by context.
        score:       Numeric confidence (1.0 = faithful, 0.0 = unfaithful).
        explanation: One-sentence explanation from the judge LLM.
        skipped:     True if the check was skipped (disabled or error).
    """

    is_faithful: bool
    score: float
    explanation: str
    skipped: bool = False

    @classmethod
    def skipped_result(cls) -> "FaithfulnessResult":
        return cls(is_faithful=True, score=1.0, explanation="", skipped=True)


# ─────────────────────────────────────────────────────────────────────────────
# Faithfulness Checker
# ─────────────────────────────────────────────────────────────────────────────

class FaithfulnessChecker:
    """LLM-as-judge faithfulness verifier.

    Disabled by default.  Enable via ``settings.faithfulness_check = True``.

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

    def check(
        self,
        answer_text: str,
        chunks,  # List[RetrievalResult] — avoid circular import
    ) -> FaithfulnessResult:
        """Check if *answer_text* is fully supported by *chunks*.

        Args:
            answer_text: The generated answer to check.
            chunks:      The ``RetrievalResult`` list used to generate the answer.

        Returns:
            ``FaithfulnessResult``.  Returns a skipped result if
            ``settings.faithfulness_check`` is False or if the call fails.
        """
        if not settings.faithfulness_check:
            return FaithfulnessResult.skipped_result()

        if not answer_text.strip() or not chunks:
            return FaithfulnessResult.skipped_result()

        try:
            user_msg = self._build_prompt(answer_text, chunks)
            raw = self._call_llm(user_msg)
            return self._parse_response(raw)
        except Exception as exc:
            logger.warning("Faithfulness check failed: %s — skipping.", exc)
            return FaithfulnessResult.skipped_result()

    # ── Internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _build_prompt(answer_text: str, chunks) -> str:
        context_parts = []
        for chunk in chunks:
            short_id = chunk.chunk_id[:8]
            context_parts.append(f"[{short_id}] {chunk.text[:400]}")
        context_block = "\n\n".join(context_parts)
        return (
            f"CONTEXT CHUNKS:\n\n{context_block}\n\n"
            f"---\n\nANSWER TO CHECK:\n{answer_text}"
        )

    def _call_llm(self, user_msg: str) -> str:
        if self.provider == "anthropic":
            import anthropic
            client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
            resp = client.messages.create(
                model=self.model,
                max_tokens=128,
                temperature=0.0,
                system=_JUDGE_SYSTEM,
                messages=[{"role": "user", "content": user_msg}],
            )
            return resp.content[0].text.strip()
        elif self.provider == "openai":
            from openai import OpenAI
            client = OpenAI(api_key=settings.openai_api_key)
            resp = client.chat.completions.create(
                model=self.model,
                max_tokens=128,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": _JUDGE_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
            )
            return resp.choices[0].message.content.strip()
        elif self.provider == "groq":
            from groq import Groq
            client = Groq(api_key=settings.groq_api_key)
            resp = client.chat.completions.create(
                model=self.model,
                max_tokens=128,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": _JUDGE_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
            )
            return resp.choices[0].message.content.strip()
        raise ValueError(f"Unknown provider: {self.provider!r}")

    @staticmethod
    def _parse_response(raw: str) -> FaithfulnessResult:
        """Parse the judge's YES/NO verdict from the raw response."""
        lines = raw.strip().splitlines()
        verdict_line = ""
        explanation = ""
        for line in lines:
            if line.upper().startswith("VERDICT:"):
                verdict_line = line.split(":", 1)[1].strip().upper()
            elif line.upper().startswith("EXPLANATION:"):
                explanation = line.split(":", 1)[1].strip()

        is_faithful = verdict_line.startswith("YES")
        score = 1.0 if is_faithful else 0.0
        return FaithfulnessResult(
            is_faithful=is_faithful,
            score=score,
            explanation=explanation or raw[:200],
        )
