"""
APA 7th edition citation formatter.

Handles three source types: web pages, ArXiv preprints, and Semantic Scholar
peer-reviewed papers.  Output format matches APA 7th edition conventions for
references without a DOI (URL-based retrieval).
"""

from backend.models import Citation, SearchSource, SourceType


# ──────────────────────────────────────────────────────────────────────────────
# Author formatting helpers
# ──────────────────────────────────────────────────────────────────────────────

def _apa_author(raw_name: str) -> str:
    """Converts 'First [Middle] Last' → 'Last, F. [M.]' for APA style."""
    parts = raw_name.strip().split()
    if len(parts) == 1:
        return parts[0]
    last = parts[-1]
    initials = ". ".join(p[0].upper() for p in parts[:-1]) + "."
    return f"{last}, {initials}"


def _format_author_list(authors: list[str]) -> str:
    """
    Formats an author list in APA style.
    - ≤ 7 authors: 'A, B, C, & D'
    - > 7 authors: first 6, then '...', then last author
    """
    if not authors:
        return "Unknown Author"

    formatted = [_apa_author(a) for a in authors]

    if len(formatted) > 7:
        return ", ".join(formatted[:6]) + ", ... " + formatted[-1]
    elif len(formatted) > 1:
        return ", ".join(formatted[:-1]) + ", & " + formatted[-1]
    return formatted[0]


# ──────────────────────────────────────────────────────────────────────────────
# Public formatter
# ──────────────────────────────────────────────────────────────────────────────

def format_apa_citation(source: SearchSource, index: int) -> Citation:
    """
    Builds an APA 7th edition citation string from a SearchSource and assigns
    it the given reference list index number.
    """
    author_str = _format_author_list(source.authors)
    year_str = f"({source.year})" if source.year else "(n.d.)"

    if source.source_type == SourceType.ARXIV:
        apa = (
            f"{author_str} {year_str}. {source.title}. "
            f"*arXiv preprint*. {source.url}"
        )
    elif source.source_type == SourceType.SEMANTIC_SCHOLAR:
        apa = (
            f"{author_str} {year_str}. {source.title}. "
            f"Semantic Scholar. Retrieved from {source.url}"
        )
    else:
        apa = (
            f"{author_str} {year_str}. *{source.title}*. "
            f"Retrieved from {source.url}"
        )

    return Citation(
        index=index,
        apa_text=apa,
        url=source.url,
        title=source.title,
        authors=source.authors,
        year=source.year,
        source_type=source.source_type,
    )
