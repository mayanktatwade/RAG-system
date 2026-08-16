"""
Ingest CLI
==========
Ingest documents from a directory into the RAG vector store.

Usage::

    python scripts/ingest.py docs/raw/
    python scripts/ingest.py docs/raw/ --clear
    python scripts/ingest.py docs/raw/ --no-recursive
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path so `src` is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.pipeline import RAGPipeline

app = typer.Typer(
    name="ingest",
    help="Ingest documents into the RAG vector store.",
    add_completion=False,
)
console = Console()


@app.command()
def main(
    directory: Path = typer.Argument(
        ...,
        help="Directory containing documents to ingest (PDF, DOCX, MD, HTML, TXT).",
        exists=True,
        file_okay=False,
        dir_okay=True,
        resolve_path=True,
    ),
    clear: bool = typer.Option(
        False,
        "--clear",
        help="Drop the existing collection and re-ingest from scratch.",
    ),
    recursive: bool = typer.Option(
        True,
        help="Recurse into sub-directories.",
    ),
) -> None:
    """Ingest all supported documents from DIRECTORY into the RAG system."""
    console.rule("[bold blue]RAG System — Document Ingestion[/bold blue]")
    console.print(f"  [cyan]Source:[/cyan] {directory}")
    console.print(f"  [cyan]Clear existing:[/cyan] {clear}")
    console.print(f"  [cyan]Recursive:[/cyan] {recursive}")
    console.print()

    if clear:
        console.print(
            "[bold yellow]⚠  WARNING:[/bold yellow] All existing chunks will be deleted.",
            style="yellow",
        )
        confirm = typer.confirm("Are you sure?", default=False)
        if not confirm:
            console.print("Aborted.", style="red")
            raise typer.Exit(0)

    with console.status("[bold green]Loading embedding model …[/bold green]"):
        pipeline = RAGPipeline()

    with console.status("[bold green]Ingesting documents …[/bold green]") as status:
        status.update("[bold green]Running ingestion pipeline …[/bold green]")
        result = pipeline.ingest(directory, clear_existing=clear, recursive=recursive)

    # ── Summary table ─────────────────────────────────────────────────────────
    table = Table(title="Ingestion Summary", show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")

    table.add_row("Documents loaded", str(result["documents"]))
    table.add_row("Chunks produced", str(result["chunks"]))
    table.add_row("Total time", f"{result['elapsed_s']:.2f}s")

    if "timings" in result:
        t = result["timings"]
        table.add_row("  — Load", f"{t['load_s']:.2f}s")
        table.add_row("  — Chunk", f"{t['chunk_s']:.2f}s")
        table.add_row("  — Embed", f"{t['embed_s']:.2f}s")
        table.add_row("  — Upsert", f"{t['upsert_s']:.2f}s")

    console.print(table)

    # ── Collection stats ──────────────────────────────────────────────────────
    stats = pipeline.collection_stats()
    console.print(
        Panel(
            f"[green]✓ Collection:[/green] [bold]{stats['collection_name']}[/bold]\n"
            f"[green]✓ Total chunks:[/green] [bold]{stats['total_chunks']}[/bold]\n"
            f"[green]✓ Embed model:[/green] [bold]{stats['embed_model']}[/bold]",
            title="Vector Store Status",
            border_style="green",
        )
    )


if __name__ == "__main__":
    app()
