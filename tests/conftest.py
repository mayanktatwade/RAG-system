"""
Shared pytest fixtures and configuration.
"""

from __future__ import annotations

import os
import textwrap
from pathlib import Path

import pytest


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_markdown_text() -> str:
    """A small synthetic markdown document."""
    return textwrap.dedent("""\
        # Rate Limiting Policy

        ## Overview
        The API enforces rate limits to ensure fair usage across all clients.

        ## Limits
        - Standard tier: 60 requests per minute.
        - Pro tier: 600 requests per minute.
        - Enterprise tier: 6000 requests per minute.

        ## Handling 429 Errors
        When you exceed the rate limit, the API returns a 429 status code.
        You should implement exponential backoff with jitter and retry the request.

        ## Retry Strategy
        The recommended retry strategy is:
        1. Wait 1 second after the first failure.
        2. Wait 2 seconds after the second failure.
        3. Wait 4 seconds after the third failure.
        4. Give up after 5 attempts.
    """)


@pytest.fixture
def sample_markdown_file(tmp_path: Path, sample_markdown_text: str) -> Path:
    """Write the sample markdown to a temporary file."""
    f = tmp_path / "rate_limit.md"
    f.write_text(sample_markdown_text, encoding="utf-8")
    return f


@pytest.fixture
def sample_txt_file(tmp_path: Path) -> Path:
    """Write a plain-text file to a temporary directory."""
    f = tmp_path / "intro.txt"
    f.write_text(
        "This document explains the retry policy. "
        "The system uses exponential backoff. "
        "Requests are retried up to five times.",
        encoding="utf-8",
    )
    return f


@pytest.fixture
def sample_docs_dir(tmp_path: Path, sample_markdown_text: str) -> Path:
    """A temporary directory with multiple sample documents."""
    (tmp_path / "api_policy.md").write_text(sample_markdown_text, encoding="utf-8")
    (tmp_path / "intro.txt").write_text(
        "Welcome to the engineering docs. This guide covers API usage.",
        encoding="utf-8",
    )
    return tmp_path
