"""
Query CLI
=========
Ask a question and get a grounded answer with citations.

Usage::

    python scripts/query.py "What is the rate limit for the API?"
    python scripts/query.py "What is the retry policy?" --top-k 8
    python scripts/query.py "..." --debug
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Add project root to path so `src` is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Keep CLI output clean: suppress info/debug logging to stderr
# (Can still override with LOG_LEVEL=DEBUG env var)
if "LOG_LEVEL" not in os.environ:
    os.environ["LOG_LEVEL"] = "WARNING"

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from src.pipeline import RAGPipeline

app = typer.Typer(
    name="query",
    help="Ask a question and get a grounded answer.",
    add_completion=False,
)
console = Console()


@app.command()
def main(
    question: str = typer.Argument(..., help="The question to ask."),
    top_k: int = typer.Option(
        None,
        "--top-k",
        "-k",
        help="Number of chunks to retrieve (overrides config).",
    ),
    debug: bool = typer.Option(
        False,
        "--debug",
        "-d",
        help="Show retrieved chunks and scores.",
    ),
) -> None:
    """Ask QUESTION and receive a grounded answer with source citations."""
    console.rule("[bold blue]RAG System — Query[/bold blue]")
    console.print()

    with console.status("[bold green]Initialising pipeline …[/bold green]"):
        pipeline = RAGPipeline()

    with console.status(f"[bold green]Retrieving context and generating answer …[/bold green]"):
        answer = pipeline.query(question, top_k=top_k)

    # ── Answer ────────────────────────────────────────────────────────────────
    border = "yellow" if answer.refused else "green"
    icon = "⚠" if answer.refused else "✓"
    console.print(
        Panel(
            Markdown(answer.text),
            title=f"[bold]{icon} Answer[/bold]",
            border_style=border,
            padding=(1, 2),
        )
    )

    # ── Citations ─────────────────────────────────────────────────────────────
    if answer.citations:
        table = Table(
            title="Citations",
            show_header=True,
            header_style="bold magenta",
            border_style="dim",
        )
        table.add_column("#", style="dim", width=4)
        table.add_column("Chunk ID", style="cyan", width=12)
        table.add_column("Source", style="white")
        table.add_column("Page", justify="center", width=6)
        table.add_column("Section", style="italic")
        table.add_column("Score", justify="right", width=8)

        for i, cite in enumerate(answer.citations, 1):
            table.add_row(
                str(i),
                cite.short_id,
                cite.source,
                str(cite.page) if cite.page else "—",
                cite.section or "—",
                f"{cite.score:.3f}",
            )

        console.print(table)
    else:
        if not answer.refused:
            console.print("[dim]No citations resolved from the answer.[/dim]")

    # ── Debug: retrieved chunks (Phase 2 enriched) ──────────────────────────
    if debug and answer.all_chunks:
        console.rule("[dim]Debug — Retrieved Chunks (Hybrid + Rerank)[/dim]")
        for i, chunk in enumerate(answer.all_chunks, 1):
            rerank_str = f"rerank={chunk.rerank_score:.3f} | " if getattr(chunk, "rerank_score", None) is not None else ""
            bm25_str   = f"bm25={chunk.bm25_score:.3f} | " if getattr(chunk, "bm25_score", 0.0) > 0 else ""
            method_str = f"[{getattr(chunk, 'retrieval_method', 'dense')}] " 
            console.print(
                Panel(
                    chunk.text[:500] + ("…" if len(chunk.text) > 500 else ""),
                    title=(
                        f"[{i}] {method_str}{chunk.citation} | "
                        f"{rerank_str}{bm25_str}dense={chunk.score:.3f} | id={chunk.chunk_id[:8]}"
                    ),
                    border_style="dim",
                    padding=(0, 1),
                )
            )

    timings = getattr(answer, "timings", {})
    timing_str = ""
    if timings:
        timing_str = (
            f" | retrieve={timings.get('retrieve_s', 0):.2f}s"
            f" gen={timings.get('generate_s', 0):.2f}s"
            f" total={timings.get('total_s', 0):.2f}s"
        )
    console.print(
        f"\n[dim]Model: {answer.model} ({answer.provider}) | "
        f"Chunks: {len(answer.all_chunks)} | "
        f"Citations: {len(answer.citations)} | "
        f"Refused: {answer.refused}{timing_str}[/dim]"
    )


if __name__ == "__main__":
    app()
