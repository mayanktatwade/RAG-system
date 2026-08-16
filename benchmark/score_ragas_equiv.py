"""
RAGAS-Equivalent Metrics — Groq LLM Judge
==========================================
Implements the four RAGAS paper metrics using Groq llama-3.3-70b-versatile
as the LLM judge.  No `ragas` library required. No OpenAI dependency.

Metrics
-------
- faithfulness         : Are all claims in the answer supported by the context?
- answer_relevancy     : Does the answer directly address the question?
- context_precision    : What fraction of retrieved chunks are relevant?
- context_recall       : recall_at_k (rule-based, no LLM call needed)

Each metric returns a float in [0.0, 1.0].
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path
from typing import List, Optional

# Path setup
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT))

from benchmark.benchmark_config import (
    BENCH_GROQ_MODEL,
)
from benchmark.groq_client import call_groq as _rotating_groq_call

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Shared LLM caller (Groq only — no src.config dependency)
# ─────────────────────────────────────────────────────────────────────────────

def _call_groq(system: str, user: str, max_tokens: int = 256) -> str:
    """Call Groq with automatic key rotation on rate limits."""
    return _rotating_groq_call(
        system=system,
        user=user,
        model=BENCH_GROQ_MODEL,
        max_tokens=max_tokens,
        temperature=0.0,
    )


def _parse_float_score(text: str, default: float = 0.5) -> float:
    """Extract the first float in [0,1] from a string."""
    m = re.search(r"(\d+(?:\.\d+)?)", text)
    if m:
        v = float(m.group(1))
        # Handle 0-10 scale responses from the model
        if v > 1.0:
            v = v / 10.0
        return max(0.0, min(1.0, v))
    return default


# ─────────────────────────────────────────────────────────────────────────────
# Metric 1 — Faithfulness
# ─────────────────────────────────────────────────────────────────────────────

_FAITHFULNESS_SYSTEM = """\
You are an expert evaluator for RAG (Retrieval-Augmented Generation) systems.

Task: Evaluate whether every factual claim in the ANSWER is supported by the CONTEXT.

Instructions:
1. Identify each distinct factual statement in the ANSWER.
2. For each statement, check whether the CONTEXT explicitly or strongly implicitly supports it.
3. Compute: supported_statements / total_statements.

Respond with exactly TWO lines:
SCORE: <float between 0.0 and 1.0>
REASON: <one sentence explaining the main issues, or "fully supported" if score is 1.0>
"""


def faithfulness(
    answer: str,
    context_chunks: List[str],
    *,
    fallback: float = 0.5,
) -> tuple[float, str]:
    """
    RAGAS Faithfulness: fraction of answer claims supported by context.

    Args:
        answer:         The generated answer text.
        context_chunks: List of retrieved chunk texts.
        fallback:       Score to return if LLM judge fails.

    Returns:
        (score: float [0,1], reason: str)
    """
    if not answer.strip():
        return 0.0, "empty answer"
    if not context_chunks:
        return 0.0, "no context provided"

    context_str = "\n\n---\n\n".join(
        f"[Chunk {i+1}]\n{c}" for i, c in enumerate(context_chunks[:5])
    )
    user_msg = (
        f"CONTEXT:\n{context_str}\n\n"
        f"ANSWER:\n{answer}\n\n"
        "Evaluate faithfulness. Respond with SCORE and REASON."
    )
    try:
        raw = _call_groq(_FAITHFULNESS_SYSTEM, user_msg)
        score = fallback
        reason = raw[:200]
        for line in raw.splitlines():
            line = line.strip()
            if line.upper().startswith("SCORE:"):
                score = _parse_float_score(line.split(":", 1)[1], fallback)
            elif line.upper().startswith("REASON:"):
                reason = line.split(":", 1)[1].strip()
        return score, reason
    except Exception as exc:
        logger.warning("faithfulness judge failed: %s", exc)
        return fallback, f"judge error: {exc}"


# ─────────────────────────────────────────────────────────────────────────────
# Metric 2 — Answer Relevancy
# ─────────────────────────────────────────────────────────────────────────────

_RELEVANCY_SYSTEM = """\
You are an expert evaluator for RAG systems.

Task: Score how directly and completely the ANSWER addresses the QUESTION.

Scale:
  1.0 — Answer directly and completely addresses the question.
  0.7 — Mostly addresses it with minor gaps or tangential content.
  0.5 — Partially addresses it; key aspects missing.
  0.3 — Marginally relevant; mostly off-topic.
  0.0 — Completely off-topic or empty.

Respond with exactly TWO lines:
SCORE: <float between 0.0 and 1.0>
REASON: <one sentence>
"""


def answer_relevancy(
    question: str,
    answer: str,
    *,
    fallback: float = 0.5,
) -> tuple[float, str]:
    """
    RAGAS Answer Relevancy: how well the answer addresses the question.

    Returns:
        (score: float [0,1], reason: str)
    """
    if not answer.strip():
        return 0.0, "empty answer"

    user_msg = (
        f"QUESTION: {question}\n\n"
        f"ANSWER: {answer}\n\n"
        "Score how directly the answer addresses the question."
    )
    try:
        raw = _call_groq(_RELEVANCY_SYSTEM, user_msg)
        score = fallback
        reason = raw[:200]
        for line in raw.splitlines():
            line = line.strip()
            if line.upper().startswith("SCORE:"):
                score = _parse_float_score(line.split(":", 1)[1], fallback)
            elif line.upper().startswith("REASON:"):
                reason = line.split(":", 1)[1].strip()
        return score, reason
    except Exception as exc:
        logger.warning("answer_relevancy judge failed: %s", exc)
        return fallback, f"judge error: {exc}"


# ─────────────────────────────────────────────────────────────────────────────
# Metric 3 — Context Precision
# ─────────────────────────────────────────────────────────────────────────────

_PRECISION_SYSTEM = """\
You are an expert evaluator for RAG systems.

Task: Determine whether the given CHUNK is relevant to answering the QUESTION.
Answer with a single word: YES or NO.
"""


def context_precision(
    question: str,
    context_chunks: List[str],
    *,
    fallback: float = 0.5,
) -> float:
    """
    RAGAS Context Precision: fraction of retrieved chunks relevant to the question.

    Returns:
        float in [0, 1]
    """
    if not context_chunks:
        return 0.0

    relevant = 0
    errors   = 0
    for chunk in context_chunks[:5]:  # limit to top-5 for API budget
        user_msg = (
            f"QUESTION: {question}\n\n"
            f"CHUNK:\n{chunk[:800]}\n\n"
            "Is this chunk relevant? Answer YES or NO."
        )
        try:
            raw = _call_groq(_PRECISION_SYSTEM, user_msg, max_tokens=8)
            if "YES" in raw.upper():
                relevant += 1
        except Exception as exc:
            logger.warning("context_precision chunk judge failed: %s", exc)
            errors += 1

    evaluated = len(context_chunks[:5]) - errors
    if evaluated == 0:
        return fallback
    return relevant / evaluated


# ─────────────────────────────────────────────────────────────────────────────
# Metric 4 — Context Recall (rule-based, no LLM call)
# ─────────────────────────────────────────────────────────────────────────────

def context_recall(
    retrieved_sources: List[str],
    expected_sources: List[str],
    k: int = 5,
) -> float:
    """
    RAGAS Context Recall: fraction of expected sources found in top-k retrieved.

    Rule-based (no LLM call needed).
    Returns 1.0 for refusal questions (empty expected_sources).
    """
    if not expected_sources:
        return 1.0  # refusal question — retrieval irrelevant
    top_k = set(retrieved_sources[:k])
    hits  = sum(1 for src in expected_sources if src in top_k)
    return hits / len(expected_sources)


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: score a full query result dict
# ─────────────────────────────────────────────────────────────────────────────

def score_result(
    result: dict,
    expected_sources: List[str],
    *,
    run_llm_judge: bool = True,
) -> dict:
    """
    Compute all RAGAS-equivalent metrics for a single query result.

    Args:
        result:          Output dict from any system runner
                         (keys: answer, sources, chunks).
        expected_sources: Ground-truth source filenames.
        run_llm_judge:   If False, skip LLM-based metrics (faithfulness,
                         answer_relevancy, context_precision) and return 0.0.

    Returns:
        dict with keys: faithfulness, answer_relevancy, context_precision,
                        context_recall (all floats [0,1]).
    """
    chunks  = result.get("chunks", [])
    sources = result.get("sources", [])
    answer  = result.get("answer", "")
    question = result.get("question", "")
    context_texts = [c["text"] for c in chunks]

    cr = context_recall(sources, expected_sources)

    if not run_llm_judge:
        return {
            "faithfulness":      0.0,
            "answer_relevancy":  0.0,
            "context_precision": 0.0,
            "context_recall":    cr,
        }

    faith, _     = faithfulness(answer, context_texts)
    relevancy, _ = answer_relevancy(question, answer)
    precision    = context_precision(question, context_texts)

    return {
        "faithfulness":      faith,
        "answer_relevancy":  relevancy,
        "context_precision": precision,
        "context_recall":    cr,
    }
