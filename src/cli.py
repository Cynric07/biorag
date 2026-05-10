"""
cli.py
------
BioRAG command-line interface.

Two subcommands:
  ingest   — parse PDFs, embed, and index into ChromaDB
  ask      — query the indexed papers and get a grounded answer

Usage examples:
  python src/cli.py ingest --papers_dir data/papers
  python src/cli.py ask "What exon-skipping strategies have shown efficacy in DMD trials?"
  python src/cli.py ask "What is the role of DMPK in DM1 pathology?" --format json
  python src/cli.py ask "Summarise dystrophin restoration approaches" --top_k 8
"""

import sys
import os
import click
from rich.console import Console
from rich.markdown import Markdown

# Ensure src/ is on the path when running from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from ingest import ingest as run_ingest
from retriever import Retriever, MIN_RELEVANCE, TOP_K
from answer import get_answer, format_result

console = Console()

# ── Root command ───────────────────────────────────────────────────────────────

@click.group()
def cli():
    """BioRAG — Retrieval-Augmented Generation for biomedical literature."""
    pass


# ── ingest subcommand ──────────────────────────────────────────────────────────

@cli.command()
@click.option("--papers_dir", default="data/papers", show_default=True,
              help="Directory containing PDF research papers.")
@click.option("--db_dir", default="chroma_db", show_default=True,
              help="ChromaDB persistence directory.")
@click.option("--force", is_flag=True, default=False,
              help="Re-ingest all PDFs even if already indexed.")
def ingest(papers_dir, db_dir, force):
    """Parse PDFs, embed them, and store in the local vector database."""
    run_ingest(papers_dir, db_dir, force)


# ── ask subcommand ─────────────────────────────────────────────────────────────

@cli.command()
@click.argument("question")
@click.option("--db_dir", default="chroma_db", show_default=True,
              help="ChromaDB persistence directory.")
@click.option("--top_k", default=TOP_K, show_default=True,
              help="Number of document chunks to retrieve.")
@click.option("--format", "output_format", default="markdown",
              type=click.Choice(["markdown", "json"]), show_default=True,
              help="Output format: markdown for reading, json for pipelines.")
@click.option("--show_chunks", is_flag=True, default=False,
              help="Print the retrieved chunks before the answer (useful for debugging).")
def ask(question, db_dir, top_k, output_format, show_chunks):
    """Ask a question answered using only the indexed research papers."""

    # Load retriever
    try:
        console.print(f"\n[dim]Loading vector store from {db_dir}...[/dim]")
        retriever = Retriever(db_dir=db_dir)
    except Exception as e:
        console.print(f"[red]Could not load ChromaDB collection: {e}[/red]")
        console.print("[yellow]Have you run `python src/cli.py ingest` yet?[/yellow]")
        sys.exit(1)

    if retriever.is_empty():
        console.print("[red]The vector store is empty. Run `ingest` first.[/red]")
        sys.exit(1)

    # Retrieve relevant chunks
    console.print(f"[dim]Retrieving top-{top_k} chunks for: \"{question}\"[/dim]")
    chunks = retriever.retrieve(question, top_k=top_k)

    if show_chunks:
        console.print("\n[bold]Retrieved chunks:[/bold]")
        for i, c in enumerate(chunks, 1):
            console.print(
                f"  [cyan][{i}][/cyan] similarity={c.similarity:.3f} | "
                f"{c.title[:60]} | chunk {c.chunk_idx}"
            )
            console.print(f"       [dim]{c.text[:180]}...[/dim]\n")

    # Warn if top result is low similarity
    if chunks and chunks[0].similarity < MIN_RELEVANCE:
        console.print(
            f"[yellow]⚠  Best match similarity is {chunks[0].similarity:.3f} — "
            "the documents may not contain a good answer to this question.[/yellow]"
        )

    # Call Claude
    console.print(f"[dim]Calling Claude ({output_format} output)...[/dim]\n")
    try:
        result = get_answer(question, chunks, output_format=output_format)
    except EnvironmentError as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(1)
    except Exception as e:
        console.print(f"[red]Claude API error: {e}[/red]")
        sys.exit(1)

    # Print result
    formatted = format_result(result, output_format=output_format)
    if output_format == "markdown":
        console.print(Markdown(formatted))
    else:
        console.print(formatted)


# ── entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cli()
