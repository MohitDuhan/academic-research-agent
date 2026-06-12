"""
Session-scoped ChromaDB vector store.

Each research request gets a unique session_id so chunks from different queries
never pollute each other's retrieval results.  The session is deleted once the
request completes to keep storage lean.
"""

import logging
import uuid

import chromadb
from chromadb.config import Settings as ChromaSettings

from backend.config import get_settings
from backend.models import ContentChunk
from backend.store.embeddings import embed_query, embed_texts

logger = logging.getLogger(__name__)


class ResearchVectorStore:
    """Wraps a ChromaDB persistent collection for storing and retrieving research chunks."""

    def __init__(self) -> None:
        settings = get_settings()
        self._client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Write
    # ──────────────────────────────────────────────────────────────────────────

    def add_chunks(self, chunks: list[ContentChunk], session_id: str) -> None:
        """Embeds and persists a list of content chunks tagged with session_id."""
        if not chunks:
            return

        texts = [c.text for c in chunks]
        embeddings = embed_texts(texts)
        ids = [f"{session_id}_{i}_{uuid.uuid4().hex[:6]}" for i in range(len(chunks))]
        metadatas = [
            {
                "source_url": c.source_url,
                "source_title": c.source_title,
                "chunk_index": c.chunk_index,
                "session_id": session_id,
                **{k: str(v) for k, v in c.metadata.items() if v is not None},
            }
            for c in chunks
        ]

        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        logger.info("Stored %d chunks for session %s", len(chunks), session_id)

    # ──────────────────────────────────────────────────────────────────────────
    # Read
    # ──────────────────────────────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int, session_id: str) -> list[dict]:
        """
        Returns the top_k chunks most semantically similar to query,
        restricted to the given session.
        """
        total = self._collection.count()
        if total == 0:
            return []

        results = self._collection.query(
            query_embeddings=[embed_query(query)],
            n_results=min(top_k, total),
            where={"session_id": session_id},
            include=["documents", "metadatas", "distances"],
        )

        chunks = [
            {
                "text": doc,
                "metadata": meta,
                "similarity": round(1.0 - dist, 4),
            }
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]
        return sorted(chunks, key=lambda x: x["similarity"], reverse=True)

    # ──────────────────────────────────────────────────────────────────────────
    # Cleanup
    # ──────────────────────────────────────────────────────────────────────────

    def delete_session(self, session_id: str) -> None:
        """Removes all chunks that belong to a completed session."""
        result = self._collection.get(where={"session_id": session_id})
        if result["ids"]:
            self._collection.delete(ids=result["ids"])
            logger.debug("Deleted %d chunks for session %s", len(result["ids"]), session_id)


# Module-level singleton — shared across all requests in the same process
_store: ResearchVectorStore | None = None


def get_vector_store() -> ResearchVectorStore:
    global _store
    if _store is None:
        _store = ResearchVectorStore()
    return _store
