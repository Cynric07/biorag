"""
answer.py
---------
Calls the Claude API with the structured RAG prompt and returns a formatted answer.

Supports two output modes:
  - markdown  (default) — human-readable, ready for terminal display
  - json      — structured dict for downstream processing or evaluation pipelines

The JSON output mode is especially relevant for automated scientific document
evaluation workflows (as described in Dyne Therapeutics' RAG pipeline use case).
"""

import json
import os
import re
import anthropic

from retriever import RetrievedChunk
from prompt import SYSTEM_PROMPT, build_user_message

# ── Config ─────────────────────────────────────────────────────────────────────

MODEL         = "claude-sonnet-4-20250514"
MAX_TOKENS    = 1500
MIN_SIMILARITY = 0.30     # passed through to prompt builder


# ── Claude call ─────────────────────────────────────────────────────────────────

def get_answer(
    query: str,
    chunks: list[RetrievedChunk],
    output_format: str = "markdown",
) -> dict:
    """
    Send the query + retrieved chunks to Claude and return a structured result.

    Parameters
    ----------
    query : str
        The user's original question.
    chunks : list[RetrievedChunk]
        Chunks retrieved from ChromaDB.
    output_format : str
        "markdown" or "json"

    Returns
    -------
    dict with keys:
        query          : str
        answer         : str   (markdown) or dict (json)
        sources_used   : list of source labels
        avg_similarity : float
        model          : str
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "ANTHROPIC_API_KEY environment variable not set.\n"
            "Export it with: export ANTHROPIC_API_KEY=your-key-here"
        )

    client = anthropic.Anthropic(api_key=api_key)

    user_message = build_user_message(query, chunks, MIN_SIMILARITY)

    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    raw_answer = response.content[0].text
    avg_sim    = sum(c.similarity for c in chunks) / len(chunks) if chunks else 0.0
    sources    = [c.source_label for c in chunks]

    if output_format == "json":
        structured = _parse_to_json(raw_answer, query, sources, avg_sim)
        return structured

    return {
        "query":          query,
        "answer":         raw_answer,
        "sources_used":   sources,
        "avg_similarity": round(avg_sim, 4),
        "model":          MODEL,
    }


# ── JSON parsing ────────────────────────────────────────────────────────────────

def _parse_to_json(markdown: str, query: str, sources: list[str], avg_sim: float) -> dict:
    """
    Parse Claude's structured markdown response into a JSON-serialisable dict.
    Used for evaluation pipelines and programmatic downstream processing.
    """
    sections = {
        "summary":     _extract_section(markdown, "Summary"),
        "key_findings": _extract_bullets(markdown, "Key Findings"),
        "limitations": _extract_section(markdown, "Limitations & Gaps"),
        "sources":     _extract_section(markdown, "Sources"),
    }

    return {
        "query":          query,
        "answer":         sections,
        "sources_used":   sources,
        "avg_similarity": round(avg_sim, 4),
        "model":          MODEL,
        "raw_markdown":   markdown,
    }


def _extract_section(text: str, heading: str) -> str:
    """Extract the text content of a markdown ## Heading section."""
    pattern = rf"## {re.escape(heading)}\s*\n(.*?)(?=\n## |\Z)"
    match = re.search(pattern, text, re.DOTALL)
    return match.group(1).strip() if match else ""


def _extract_bullets(text: str, heading: str) -> list[str]:
    """Extract bullet points under a heading as a list of strings."""
    section = _extract_section(text, heading)
    bullets = []
    for line in section.splitlines():
        line = line.strip()
        if line.startswith("- ") or line.startswith("* "):
            bullets.append(line[2:].strip())
    return bullets


# ── Pretty printer ──────────────────────────────────────────────────────────────

def format_result(result: dict, output_format: str = "markdown") -> str:
    """
    Return a string ready for console output.
    """
    if output_format == "json":
        return json.dumps(result, indent=2)

    lines = [
        f"\n{'═' * 70}",
        f"  BIORAG ANSWER",
        f"{'═' * 70}",
        f"Query: {result['query']}",
        f"Model: {result['model']}  |  Avg retrieval similarity: {result['avg_similarity']:.3f}",
        f"{'─' * 70}\n",
        result["answer"],
        f"\n{'═' * 70}\n",
    ]
    return "\n".join(lines)
