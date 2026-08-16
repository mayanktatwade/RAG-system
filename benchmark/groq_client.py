"""
Rotating Groq Client
====================
Centralised Groq API caller with automatic key rotation.

When Groq returns a rate-limit error (HTTP 429 / RateLimitError), this module
tries the next available API key before giving up.  All three keys from .env
are used in round-robin fashion.

Usage::

    from benchmark.groq_client import call_groq, create_groq_client

    # Simple call (auto-rotates on rate limit)
    text = call_groq(system_prompt, user_message, max_tokens=256)

    # Or get a Groq client bound to the current active key
    client = create_groq_client()
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

# Load .env so keys are available when this module is imported directly
_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT / ".env", override=False)

logger = logging.getLogger(__name__)

# ── Load & clean all available API keys ──────────────────────────────────────

def _load_keys() -> List[str]:
    """Load all Groq API keys from env, stripping whitespace."""
    raw_keys = [
        os.getenv("GROQ_API_KEY", ""),
        os.getenv("GROQ_API_KEY2", ""),
        os.getenv("GROQ_API_KEY3", ""),
    ]
    keys = [k.strip() for k in raw_keys if k.strip()]
    if not keys:
        raise EnvironmentError(
            "No Groq API keys found. Set GROQ_API_KEY (and optionally "
            "GROQ_API_KEY2, GROQ_API_KEY3) in your .env file."
        )
    logger.info("Loaded %d Groq API key(s) for rotation.", len(keys))
    return keys


# Global key pool — loaded once at import time
GROQ_API_KEYS: List[str] = _load_keys()
_current_key_index: int = 0


def get_current_key() -> str:
    """Return the currently active Groq API key."""
    return GROQ_API_KEYS[_current_key_index % len(GROQ_API_KEYS)]


def rotate_key(reason: str = "") -> str:
    """
    Advance to the next API key in the pool.

    Args:
        reason: Optional log message (e.g. 'rate limit on key 0').

    Returns:
        The new active key.
    """
    global _current_key_index
    old_index = _current_key_index % len(GROQ_API_KEYS)
    _current_key_index += 1
    new_index = _current_key_index % len(GROQ_API_KEYS)
    logger.warning(
        "Rotating Groq key: %d → %d%s",
        old_index,
        new_index,
        f" ({reason})" if reason else "",
    )
    return GROQ_API_KEYS[new_index]


def create_groq_client():
    """Return a Groq client using the current active key."""
    from groq import Groq
    return Groq(api_key=get_current_key())


# ── Rate-limit-aware Groq caller ─────────────────────────────────────────────

def call_groq(
    system: str,
    user: str,
    model: Optional[str] = None,
    max_tokens: int = 256,
    temperature: float = 0.0,
    max_retries: int = 6,
    base_wait: float = 5.0,
) -> str:
    """
    Call the Groq chat completion API with automatic key rotation on rate limits.

    On a ``RateLimitError`` (HTTP 429), rotates to the next key and retries.
    On other transient errors, waits with exponential backoff before retrying.
    Raises the last exception if all retries are exhausted.

    Args:
        system:      System prompt string.
        user:        User message string.
        model:       Groq model name (defaults to GROQ_MODEL env var or
                     'llama-3.3-70b-versatile').
        max_tokens:  Maximum completion tokens.
        temperature: Sampling temperature.
        max_retries: Total retry attempts across all keys.
        base_wait:   Base seconds to wait on non-rate-limit errors.

    Returns:
        The assistant's response text, stripped.

    Raises:
        Exception: If all retries are exhausted.
    """
    from groq import Groq, RateLimitError

    _model = model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        current_key = get_current_key()
        key_idx = _current_key_index % len(GROQ_API_KEYS)
        try:
            client = Groq(api_key=current_key)
            resp = client.chat.completions.create(
                model=_model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
            )
            return resp.choices[0].message.content.strip()

        except RateLimitError as exc:
            last_exc = exc
            logger.warning(
                "Rate limit on key %d (attempt %d/%d). Rotating key…",
                key_idx, attempt + 1, max_retries,
            )
            rotate_key(f"rate limit on key {key_idx}")
            # Small wait before trying new key
            wait = 2.0
            logger.info("Waiting %.1fs before retry with new key…", wait)
            time.sleep(wait)

        except Exception as exc:
            last_exc = exc
            wait = base_wait * (2 ** min(attempt, 4))
            logger.warning(
                "Groq call failed (attempt %d/%d): %s. Retrying in %.1fs…",
                attempt + 1, max_retries, exc, wait,
            )
            time.sleep(wait)

    raise RuntimeError(
        f"Groq call failed after {max_retries} attempts. Last error: {last_exc}"
    ) from last_exc


def call_groq_with_messages(
    messages: list,
    model: Optional[str] = None,
    max_tokens: int = 1024,
    temperature: float = 0.1,
    max_retries: int = 6,
    base_wait: float = 5.0,
) -> str:
    """
    Same as ``call_groq`` but accepts a raw ``messages`` list.
    Used by system runners that build their own message structure.

    Returns:
        The assistant's response text, stripped.
    """
    from groq import Groq, RateLimitError

    _model = model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        current_key = get_current_key()
        key_idx = _current_key_index % len(GROQ_API_KEYS)
        try:
            client = Groq(api_key=current_key)
            resp = client.chat.completions.create(
                model=_model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=messages,
            )
            return resp.choices[0].message.content.strip()

        except RateLimitError as exc:
            last_exc = exc
            logger.warning(
                "Rate limit on key %d (attempt %d/%d). Rotating key…",
                key_idx, attempt + 1, max_retries,
            )
            rotate_key(f"rate limit on key {key_idx}")
            time.sleep(2.0)

        except Exception as exc:
            last_exc = exc
            wait = base_wait * (2 ** min(attempt, 4))
            logger.warning(
                "Groq call failed (attempt %d/%d): %s. Retrying in %.1fs…",
                attempt + 1, max_retries, exc, wait,
            )
            time.sleep(wait)

    raise RuntimeError(
        f"Groq call failed after {max_retries} attempts. Last error: {last_exc}"
    ) from last_exc
