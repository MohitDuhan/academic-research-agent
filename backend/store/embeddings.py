"""
Local embedding generation using sentence-transformers.

Runs entirely on-device — no embedding API calls, no cost, no data leakage.
The model is downloaded once and cached for the lifetime of the process.
"""

from __future__ import annotations

import hashlib
import logging
import re
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from backend.config import get_settings

logger = logging.getLogger(__name__)


class _FallbackEmbeddingModel:
    """
    Deterministic local fallback used when the sentence-transformer model is not
    available offline. This keeps the application functional in restricted
    environments while preserving the same encode() interface.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _encode_one(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        tokens = re.findall(r"[A-Za-z0-9_]+", text.lower())
        if not tokens:
            return vector

        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[idx] += sign

        norm = np.linalg.norm(vector)
        if norm:
            vector /= norm
        return vector

    def encode(self, texts, batch_size: int = 32, show_progress_bar: bool = False):
        if isinstance(texts, str):
            texts = [texts]
        return np.stack([self._encode_one(text) for text in texts], axis=0)


@lru_cache(maxsize=1)
def _load_model() -> SentenceTransformer:
    """Downloads (first run) and caches the embedding model in memory."""
    settings = get_settings()
    try:
        return SentenceTransformer(settings.embedding_model)
    except Exception as exc:
        logger.warning(
            "Falling back to deterministic local embeddings because the "
            "sentence-transformer model could not be loaded: %s",
            exc,
        )
        return _FallbackEmbeddingModel()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-encodes a list of strings into embedding vectors."""
    model = _load_model()
    return model.encode(texts, batch_size=32, show_progress_bar=False).tolist()


def embed_query(query: str) -> list[float]:
    """Encodes a single query string into an embedding vector."""
    embedding = _load_model().encode(query, show_progress_bar=False)
    if hasattr(embedding, "tolist"):
        embedding = embedding.tolist()
    return embedding[0] if embedding and isinstance(embedding[0], list) else embedding
