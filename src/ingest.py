"""
ingest.py
---------
Ingests a folder of biomedical PDFs into ChromaDB.

Pipeline:
  PDF file → PyMuPDF text extraction → sliding-window chunker
  → sentence-transformers embeddings → ChromaDB vector store

Usage:
  python src/ingest.py --papers_dir data/papers
"""

import os
import re
import hashlib
import argparse
from pathlib import Path

import fitz  # PyMuPDF
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from rich.console import Console
from rich.progress import track

console = Console()

# ── Config ────────────────────────────────────────────────────────────────────

CHROMA_DIR   = "chroma_db"
COLLECTION   = "biorag_papers"
EMBED_MODEL  = "pritamdeka/S-PubMedBert-MS-MARCO"   # domain-specific biomedical model
CHUNK_SIZE   = 400     # approximate tokens (words × 1.3)
CHUNK_OVERLAP = 50     # overlap between consecutive chunks

# ── PDF → raw text ────────────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_path: Path) -> dict:
    """
    Extract full text and basic metadata from a PDF.
    Returns a dict with keys: title, text, pages, path.
    """
    doc = fitz.open(str(pdf_path))
    full_text = []
    for page in doc:
        full_text.append(page.get_text("text"))
    raw = "\n".join(full_text)

    # Attempt to pull a title from the first 500 chars (common PDF layout)
    first_block = raw[:500].strip()
    guessed_title = first_block.split("\n")[0][:120] if first_block else pdf_path.stem

    return {
        "title": guessed_title,
        "text": raw,
        "pages": len(doc),
        "path": str(pdf_path),
        "filename": pdf_path.name,
    }


# ── Chunker ───────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Basic cleanup: collapse whitespace, remove control characters."""
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\x20-\x7E\n]", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Sliding-window word-level chunker.
    chunk_size and overlap are in approximate word counts.
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if len(chunk.strip()) > 60:   # skip very short trailing chunks
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


# ── ChromaDB setup ────────────────────────────────────────────────────────────

def get_collection(persist_dir: str = CHROMA_DIR):
    client = chromadb.PersistentClient(
        path=persist_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


# ── Main ingestion pipeline ───────────────────────────────────────────────────

def ingest(papers_dir: str, persist_dir: str = CHROMA_DIR, force: bool = False):
    papers_path = Path(papers_dir)
    pdf_files = sorted(papers_path.glob("*.pdf"))

    if not pdf_files:
        console.print(f"[red]No PDF files found in {papers_dir}[/red]")
        return

    console.print(f"\n[bold cyan]BioRAG Ingestion[/bold cyan]")
    console.print(f"Found [bold]{len(pdf_files)}[/bold] PDF(s) in {papers_dir}")

    # Load embedding model
    console.print(f"\nLoading embedding model: [yellow]{EMBED_MODEL}[/yellow]")
    model = SentenceTransformer(EMBED_MODEL)

    # Connect to ChromaDB
    collection = get_collection(persist_dir)

    if force:
        console.print("[yellow]--force flag set: clearing existing collection[/yellow]")
        collection.delete(where={"source": {"$ne": "__nonexistent__"}})

    total_chunks = 0

    for pdf_path in track(pdf_files, description="Processing PDFs..."):
        # Check if already ingested (by filename hash)
        file_hash = hashlib.md5(pdf_path.name.encode()).hexdigest()[:8]
        existing = collection.get(where={"file_hash": file_hash}, limit=1)
        if existing["ids"] and not force:
            console.print(f"  [dim]Skipping {pdf_path.name} (already indexed)[/dim]")
            continue

        # Extract text
        paper = extract_text_from_pdf(pdf_path)
        cleaned = clean_text(paper["text"])

        if len(cleaned) < 200:
            console.print(f"  [yellow]Warning: very little text in {pdf_path.name}, skipping[/yellow]")
            continue

        # Chunk
        chunks = chunk_text(cleaned)

        # Embed
        embeddings = model.encode(chunks, show_progress_bar=False).tolist()

        # Build IDs and metadata for each chunk
        ids = [f"{file_hash}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "title":     paper["title"],
                "filename":  paper["filename"],
                "file_hash": file_hash,
                "chunk_idx": i,
                "total_chunks": len(chunks),
            }
            for i in range(len(chunks))
        ]

        # Upsert into ChromaDB
        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
        )

        total_chunks += len(chunks)
        console.print(f"  [green]✓[/green] {pdf_path.name} → {len(chunks)} chunks")

    console.print(f"\n[bold green]Ingestion complete.[/bold green] "
                  f"Collection now has [bold]{collection.count()}[/bold] total chunks.")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest PDFs into BioRAG ChromaDB store")
    parser.add_argument("--papers_dir", default="data/papers", help="Folder containing PDF files")
    parser.add_argument("--db_dir",     default="chroma_db",   help="ChromaDB persistence directory")
    parser.add_argument("--force",      action="store_true",   help="Re-ingest all files, even if already indexed")
    args = parser.parse_args()

    ingest(args.papers_dir, args.db_dir, args.force)
