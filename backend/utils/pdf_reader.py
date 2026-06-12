"""
PDF text extraction utility using PyMuPDF (fitz).

Extracts clean, whitespace-normalised text from the first N pages of a PDF
byte stream.  Used by the fetcher when a source URL resolves to a PDF file.
"""

import io
import logging
import re

logger = logging.getLogger(__name__)


def extract_text_from_bytes(pdf_bytes: bytes, max_pages: int = 8) -> str:
    """
    Extracts text from up to max_pages of a PDF supplied as raw bytes.
    Returns an empty string if the file cannot be parsed.
    """
    try:
        import fitz

        doc = fitz.open(stream=io.BytesIO(pdf_bytes), filetype="pdf")
        pages = [doc[i].get_text("text") for i in range(min(max_pages, doc.page_count))]
        raw = " ".join(pages)
        return re.sub(r"\s{3,}", " ", raw).strip()[:10_000]

    except Exception as exc:
        logger.error("PDF extraction failed: %s", exc)
        return ""
