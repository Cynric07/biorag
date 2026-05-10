"""
retriever.py
------------
Embeds a natural-language query using the same model used at ingest time,
then retrieves the top-k most similar chunks from ChromaDB.

Returns a list of RetrievedChunk objects ready for the prompt builder.
"""

from dataclasses import dataclass
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

# ── Config ─────────────────────────────────────────────────────────────────────

CHROMA_DIR     = "chroma_db"
COLLECTION     = "biorag_papers"
EMBED_MODEL    = "pritamdeka/S-PubMedBert-MS-MARCO"
TOP_K          = 5       # number of chunks to retrieve
MIN_RELEVANCE  = 0.30    # cosine similarity threshold (0–1); below this → warn


# ── Data model ─────────────────────────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    chunk_id:   str
    text:       str
    title:      str       # paper title
    filename:   str
    chunk_idx:  int
    distance:   float     # cosine distance (lower = more similar)

    @property
    def similarity(self) -> float:
        """Convert cosine distance to similarity score (0–1)."""
        return round(1.0 - self.distance, 4)

    @property
    def source_label(self) -> str:
        """Human-readable source string for citations."""
        return f"{self.title} [chunk {self.chunk_idx}]"


# ── Retriever class ─────────────────────────────────────────────────────────────

class Retriever:
    """
    Loads the embedding model and ChromaDB collection once,
    then answers repeated queries efficiently.
    """

    def __init__(self, db_dir: str = CHROMA_DIR, model_name: str = EMBED_MODEL):
        self.model = SentenceTransformer(model_name)
        client = chromadb.PersistentClient(
            path=db_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = client.get_collection(name=COLLECTION)

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[RetrievedChunk]:
        """
        Embed the query and return the top-k most similar chunks.
        Raises ValueError if the collection is empty.
        """
        count = self.collection.count()
        if count == 0:
            raise ValueError(
                "ChromaDB collection is empty. "
                "Run `python src/ingest.py` first to index your papers."
            )

        query_embedding = self.model.encode([query]).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )

        chunks = []
        for i, (doc, meta, dist) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )):
            chunks.append(RetrievedChunk(
                chunk_id=results["ids"][0][i],
                text=doc,
                title=meta.get("title", "Unknown paper"),
                filename=meta.get("filename", ""),
                chunk_idx=meta.get("chunk_idx", 0),
                distance=dist,
            ))

        return chunks

    def is_empty(self) -> bool:
        return self.collection.count() == 0
