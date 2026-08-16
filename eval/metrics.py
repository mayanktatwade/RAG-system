"""
Eval Metrics
============
Pure-Python scoring functions for the RAG evaluation framework.
No external eval library needed — we compute everything from first principles
using the existing LLM stack (Groq) for the judge step.

Metrics
-------
- recall_at_k         : Did retrieved chunks include the expected source(s)?
- mrr                 : Mean Reciprocal Rank across the question set.
- answer_contains     : Key-fact coverage — are expected strings in the answer?
- refusal_accuracy    : Did the system correctly refuse unanswerable questions?
- citation_accuracy   : Do cited sources match expected sources?
- llm_correctness     : LLM-as-judge 0–1 score for overall answer quality.

Usage::

    from eval.metrics import (
        recall_at_k, mrr, answer_contains,
        refusal_accuracy, citation_accuracy, llm_correctness_score
    )
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Retrieval Metrics
# ─────────────────────────────────────────────────────────────────────────────

def recall_at_k(
    retrieved_sources: List[str],
    expected_sources: List[str],
    k: int = 5,
) -> float:
    """Fraction of expected sources found in the top-k retrieved chunks.

    For a refusal question (empty expected_sources) always returns 1.0.

    Args:
        retrieved_sources: Ordered list of source filenames from all_chunks[:k].
        expected_sources:  List of source filenames that should appear.
        k:                 How many retrieved chunks to consider.

    Returns:
        Float in [0, 1].
    """
    if not expected_sources:
        return 1.0   # refusal question — retrieval irrelevant
    top_k = set(retrieved_sources[:k])
    hits = sum(1 for src in expected_sources if src in top_k)
    return hits / len(expected_sources)


def reciprocal_rank(
    retrieved_sources: List[str],
    expected_sources: List[str],
) -> float:
    """Reciprocal rank of the first expected source in the retrieved list.

    Returns 0.0 if no expected source appears in retrieved list.
    Returns 1.0 for refusal questions (no expected source).
    """
    if not expected_sources:
        return 1.0
    for rank, src in enumerate(retrieved_sources, start=1):
        if src in expected_sources:
            return 1.0 / rank
    return 0.0


def compute_mrr(rr_scores: List[float]) -> float:
    """Mean Reciprocal Rank across a list of per-question RR scores."""
    if not rr_scores:
        return 0.0
    return sum(rr_scores) / len(rr_scores)


# ─────────────────────────────────────────────────────────────────────────────
# Generation Metrics
# ─────────────────────────────────────────────────────────────────────────────

def answer_contains(
    answer_text: str,
    expected_facts: List[str],
) -> float:
    """Fraction of expected key facts found in the answer text (case-insensitive).

    Args:
        answer_text:     The generated answer string.
        expected_facts:  List of strings that should appear in the answer.

    Returns:
        Float in [0, 1].  1.0 if expected_facts is empty.
    """
    if not expected_facts:
        return 1.0
    lower = answer_text.lower()
    hits = sum(1 for fact in expected_facts if fact.lower() in lower)
    return hits / len(expected_facts)


def refusal_correct(
    answer_refused: bool,
    should_refuse: bool,
) -> bool:
    """True if the refusal behaviour matches expectation."""
    return answer_refused == should_refuse


def citation_correct(
    cited_sources: List[str],
    expected_sources: List[str],
    should_refuse: bool,
) -> float:
    """Fraction of expected sources correctly cited in the answer.

    For refusal questions: correct if no citations were given.
    """
    if should_refuse:
        return 1.0 if not cited_sources else 0.0
    if not expected_sources:
        return 1.0
    cited_set = set(cited_sources)
    hits = sum(1 for src in expected_sources if src in cited_set)
    return hits / len(expected_sources)


# ─────────────────────────────────────────────────────────────────────────────
# LLM-as-Judge
# ─────────────────────────────────────────────────────────────────────────────

_JUDGE_SYSTEM = """\
You are an expert evaluator for a RAG (Retrieval-Augmented Generation) system.

Rate the ANSWER to the QUESTION on a scale of 0.0 to 1.0:
  1.0 — Fully correct, complete, grounded, and directly addresses the question.
  0.7 — Mostly correct with minor omissions or slightly imprecise wording.
  0.5 — Partially correct; some key facts present but significant gaps.
  0.3 — Mostly incorrect or off-topic but contains some relevant element.
  0.0 — Completely wrong, hallucinated, or refused when it should have answered.

For REFUSAL questions (should_refuse=true): score 1.0 if the system says it
doesn't have enough information; score 0.0 if it makes up an answer.

Respond with EXACTLY two lines:
SCORE: <float between 0.0 and 1.0>
REASON: <one sentence>
"""


def llm_correctness_score(
    question: str,
    answer_text: str,
    expected_facts: List[str],
    should_refuse: bool,
    provider: str = "groq",
    model: Optional[str] = None,
) -> tuple[float, str]:
    """Ask an LLM to score the answer quality.

    Args:
        question:       The original user question.
        answer_text:    The generated answer.
        expected_facts: Key facts that should appear (for context).
        should_refuse:  Whether this question should trigger a refusal.
        provider:       LLM provider ('groq', 'openai', 'anthropic').
        model:          Model name override.

    Returns:
        Tuple of (score: float, reason: str).
        Falls back to (0.5, "judge error") on any LLM failure.
    """
    facts_str = ", ".join(f'"{f}"' for f in expected_facts) if expected_facts else "N/A"
    user_msg = (
        f"QUESTION: {question}\n\n"
        f"ANSWER: {answer_text}\n\n"
        f"Expected key facts: [{facts_str}]\n"
        f"Should the system refuse this question? {'YES' if should_refuse else 'NO'}"
    )
    try:
        raw = _call_judge_llm(user_msg, provider, model)
        return _parse_judge_response(raw)
    except Exception as exc:
        logger.warning("LLM judge call failed: %s", exc)
        return 0.5, f"judge error: {exc}"


def _call_judge_llm(user_msg: str, provider: str, model: Optional[str]) -> str:
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.config import settings

    _model = model or settings.active_model

    if provider == "groq":
        from groq import Groq
        client = Groq(api_key=settings.groq_api_key)
        resp = client.chat.completions.create(
            model=_model,
            max_tokens=128,
            temperature=0.0,
            messages=[
                {"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user",   "content": user_msg},
            ],
        )
        return resp.choices[0].message.content.strip()

    elif provider == "openai":
        from openai import OpenAI
        client = OpenAI(api_key=settings.openai_api_key)
        resp = client.chat.completions.create(
            model=_model,
            max_tokens=128,
            temperature=0.0,
            messages=[
                {"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user",   "content": user_msg},
            ],
        )
        return resp.choices[0].message.content.strip()

    elif provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        resp = client.messages.create(
            model=_model,
            max_tokens=128,
            temperature=0.0,
            system=_JUDGE_SYSTEM,
            messages=[{"role": "user", "content": user_msg}],
        )
        return resp.content[0].text.strip()

    raise ValueError(f"Unknown judge provider: {provider!r}")


def _parse_judge_response(raw: str) -> tuple[float, str]:
    """Parse SCORE: x.x / REASON: ... from judge output."""
    score = 0.5
    reason = raw[:200]
    for line in raw.strip().splitlines():
        line = line.strip()
        if line.upper().startswith("SCORE:"):
            try:
                score = float(re.search(r"[\d.]+", line.split(":", 1)[1]).group())
                score = max(0.0, min(1.0, score))
            except Exception:
                pass
        elif line.upper().startswith("REASON:"):
            reason = line.split(":", 1)[1].strip()
    return score, reason
