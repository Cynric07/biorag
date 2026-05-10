"""
prompt.py
---------
Assembles the system prompt and user message sent to Claude.

Design goals:
  1. Ground the model strictly in the retrieved documents.
  2. Enforce citation format so every claim maps back to a source.
  3. Request structured output (Summary / Key Findings / Limitations / Sources).

The prompt architecture mirrors what Dyne Therapeutics describes for their
scientific document drafting pipeline: context injection → constrained generation
→ structured citation output.
"""

from retriever import RetrievedChunk

# ── Prompt templates ───────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are BioRAG, a scientific literature assistant specializing in \
neuromuscular disease research (Duchenne muscular dystrophy, myotonic dystrophy, and \
related conditions).

You answer questions using ONLY the document excerpts provided in the user message. \
You do NOT use general knowledge, training data, or information outside the provided context.

Rules you must always follow:
1. Every factual claim must be followed by a citation in this exact format: [Source N]
2. If the provided documents do not contain enough information to answer the question, \
   state clearly: "The provided documents do not contain sufficient information to answer this question." \
   Then briefly indicate what kind of source would be needed.
3. Never speculate or extrapolate beyond what the documents say.
4. Use precise scientific language appropriate for a graduate-level biomedical audience.

Output format (always use these exact sections):

## Summary
One concise paragraph answering the question, with inline citations.

## Key Findings
- Bullet-point list of the most important evidence, each with a citation.

## Limitations & Gaps
What the provided documents do NOT cover, or caveats about the evidence quality.

## Sources
Numbered list matching your [Source N] citations:
1. <paper title> — chunk <index>
2. ...
"""


def build_user_message(query: str, chunks: list[RetrievedChunk], min_similarity: float = 0.30) -> str:
    """
    Builds the full user-turn message containing:
      - The retrieved document excerpts (numbered, with metadata)
      - A low-confidence warning if retrieval scores are poor
      - The user's question

    Parameters
    ----------
    query : str
        The original natural-language question.
    chunks : list[RetrievedChunk]
        Top-k retrieved chunks from ChromaDB.
    min_similarity : float
        Chunks below this cosine similarity score trigger a warning.
    """
    if not chunks:
        return f"No relevant documents were found for the following question:\n\n{query}"

    # Check average similarity — warn if retrieval quality seems low
    avg_sim = sum(c.similarity for c in chunks) / len(chunks)
    low_confidence = avg_sim < min_similarity

    lines = []

    if low_confidence:
        lines.append(
            "⚠️  WARNING: The retrieved document excerpts have low similarity scores "
            f"(average: {avg_sim:.2f}). The documents may not contain a good answer "
            "to this question. Proceed with caution and indicate uncertainty.\n"
        )

    lines.append("--- RETRIEVED DOCUMENT EXCERPTS ---\n")

    for i, chunk in enumerate(chunks, start=1):
        lines.append(
            f"[Source {i}]\n"
            f"Paper: {chunk.title}\n"
            f"File: {chunk.filename} | Chunk: {chunk.chunk_idx} | "
            f"Similarity: {chunk.similarity:.3f}\n"
            f"\n{chunk.text}\n"
            f"{'─' * 60}\n"
        )

    lines.append("--- END OF EXCERPTS ---\n")
    lines.append(f"Question: {query}")

    return "\n".join(lines)
