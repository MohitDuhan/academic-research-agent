"""
Content fetcher and chunker.

Retrieves full-text content from web pages and PDFs, cleans it, and splits it
into overlapping word-boundary chunks suitable for embedding and retrieval.
"""

import io
import logging
import re

import httpx
from bs4 import BeautifulSoup

from backend.config import get_settings
from backend.models import ContentChunk, SearchSource, SourceType

logger = logging.getLogger(__name__)

_HEADERS = {"User-Agent": "AcademicResearchAgent/1.0 (university-project; non-commercial)"}
_NOISE_TAGS = {"script", "style", "nav", "footer", "header", "aside", "form", "button", "iframe"}


# ──────────────────────────────────────────────────────────────────────────────
# Text utilities
# ──────────────────────────────────────────────────────────────────────────────

def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s{2,}", " ", text).strip()


def _chunk_by_words(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Splits text into overlapping word-boundary chunks.
    Uses a sliding window so that context at chunk edges is not lost.
    """
    words = text.split()
    if not words:
        return []

    step = max(1, chunk_size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        segment = " ".join(words[start : start + chunk_size])
        if len(segment) > 60:  # discard trivially short tail chunks
            chunks.append(segment)
    return chunks


# ──────────────────────────────────────────────────────────────────────────────
# Per-format fetchers
# ──────────────────────────────────────────────────────────────────────────────

async def _fetch_html(url: str, client: httpx.AsyncClient) -> str:
    try:
        resp = await client.get(url, headers=_HEADERS, follow_redirects=True, timeout=12.0)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(_NOISE_TAGS):
            tag.decompose()
        body = soup.find("article") or soup.find("main") or soup.body
        if not body:
            return ""
        return _clean_whitespace(body.get_text(separator=" "))[:9000]
    except Exception as exc:
        logger.debug("HTML fetch skipped for %s: %s", url, exc)
        return ""


async def _fetch_pdf(url: str, client: httpx.AsyncClient) -> str:
    try:
        import fitz  # PyMuPDF

        resp = await client.get(url, headers=_HEADERS, follow_redirects=True, timeout=20.0)
        resp.raise_for_status()
        doc = fitz.open(stream=io.BytesIO(resp.content), filetype="pdf")
        pages = [doc[i].get_text() for i in range(min(8, doc.page_count))]
        return _clean_whitespace(" ".join(pages))[:9000]
    except Exception as exc:
        logger.debug("PDF fetch skipped for %s: %s", url, exc)
        return ""


# ──────────────────────────────────────────────────────────────────────────────
# Public interface
# ──────────────────────────────────────────────────────────────────────────────

async def fetch_and_chunk(sources: list[SearchSource]) -> list[ContentChunk]:
    """
    For each source, retrieves full text (or falls back to the snippet) and
    returns a flat list of overlapping content chunks ready for embedding.
    """
    settings = get_settings()
    all_chunks: list[ContentChunk] = []

    async with httpx.AsyncClient() as http_client:
        for source in sources:
            if source.source_type in (SourceType.ARXIV, SourceType.SEMANTIC_SCHOLAR):
                # Abstract is already in the snippet; full paper PDF is optional
                text = source.snippet
            elif source.url.lower().endswith(".pdf"):
                text = await _fetch_pdf(source.url, http_client) or source.snippet
            else:
                text = await _fetch_html(source.url, http_client) or source.snippet

            if not text.strip():
                continue

            for idx, chunk_text in enumerate(
                _chunk_by_words(text, settings.chunk_size, settings.chunk_overlap)
            ):
                all_chunks.append(
                    ContentChunk(
                        text=chunk_text,
                        source_url=source.url,
                        source_title=source.title,
                        chunk_index=idx,
                        metadata={
                            "source_type": source.source_type.value,
                            "authors": source.authors,
                            "year": source.year,
                        },
                    )
                )

    return all_chunks
