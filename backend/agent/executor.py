"""
Multi-source search executor.

Runs Tavily (web), ArXiv (preprints), and Semantic Scholar (peer-reviewed papers)
in parallel and merges the results while deduplicating by URL / paper ID.
"""

import asyncio
import logging

import arxiv
import httpx
from tavily import TavilyClient

from backend.config import get_settings
from backend.models import QueryPlan, SearchSource, SourceType

logger = logging.getLogger(__name__)

_HEADERS = {"User-Agent": "AcademicResearchAgent/1.0 (university-project; non-commercial)"}


# ──────────────────────────────────────────────────────────────────────────────
# Individual search engines
# ──────────────────────────────────────────────────────────────────────────────


def _offline_sources(plan: QueryPlan) -> list[SearchSource]:
    """
    Deterministic fallback used when live search providers are unavailable.
    This keeps the application usable in offline or restricted environments.
    """
    topic = " ".join((plan.sub_queries or [plan.main_query])[:2]).lower()

    if any(k in topic for k in ("retrieval", "rag", "hallucination", "language model")):
        return [
            SearchSource(
                title="Retrieval-Augmented Generation overview",
                url="offline://rag-overview",
                snippet=(
                    "Retrieval-augmented generation combines a language model with an "
                    "external retrieval step so answers can be grounded in source "
                    "material. This reduces the chance that the model relies only on "
                    "parametric memory and helps users inspect where each factual claim "
                    "came from."
                ),
                source_type=SourceType.WEB,
            ),
            SearchSource(
                title="Hallucination reduction in LLMs",
                url="offline://hallucination-reduction",
                snippet=(
                    "Hallucination in language models refers to fluent but unsupported "
                    "statements. Common mitigation strategies include retrieval, source "
                    "verification, and clear uncertainty signalling."
                ),
                source_type=SourceType.WEB,
            ),
        ]

    if any(k in topic for k in ("database", "index", "sql", "no sql", "oltp", "olap")):
        return [
            SearchSource(
                title="Database indexing overview",
                url="offline://database-indexing",
                snippet=(
                    "Database indexes improve lookup speed by creating an auxiliary data "
                    "structure that narrows the search space. B-tree indexes are common "
                    "for range queries, while hash indexes are useful for exact matches."
                ),
                source_type=SourceType.WEB,
            ),
            SearchSource(
                title="Relational database performance",
                url="offline://relational-performance",
                snippet=(
                    "Well-designed indexing, normalization, and query planning can reduce "
                    "I/O cost and improve response time for relational database systems."
                ),
                source_type=SourceType.WEB,
            ),
        ]

    return [
        SearchSource(
            title=f"Offline knowledge note: {plan.main_query[:48]}",
            url="offline://general-knowledge",
            snippet=(
                f"This offline fallback summary addresses the query: {plan.main_query}. "
                "It is generated locally because no external search provider returned "
                "results during this run."
            ),
            source_type=SourceType.WEB,
        )
    ]

async def _tavily_search(sub_queries: list[str], max_results: int) -> list[SearchSource]:
    settings = get_settings()
    client = TavilyClient(api_key=settings.tavily_api_key)
    seen: set[str] = set()
    sources: list[SearchSource] = []

    for query in sub_queries:
        try:
            response = client.search(
                query=query,
                search_depth="advanced",
                max_results=max_results,
                include_answer=False,
            )
            for item in response.get("results", []):
                url = item.get("url", "")
                if url and url not in seen:
                    seen.add(url)
                    sources.append(
                        SearchSource(
                            title=item.get("title", "Untitled"),
                            url=url,
                            snippet=item.get("content", "")[:800],
                            source_type=SourceType.WEB,
                        )
                    )
        except Exception as exc:
            logger.error("Tavily search error for '%s': %s", query, exc)

    return sources[:max_results]


async def _arxiv_search(sub_queries: list[str], max_results: int) -> list[SearchSource]:
    seen: set[str] = set()
    sources: list[SearchSource] = []

    for query in sub_queries:
        try:
            search = arxiv.Search(
                query=query,
                max_results=max_results,
                sort_by=arxiv.SortCriterion.Relevance,
            )
            arx_client = arxiv.Client()
            for paper in arx_client.results(search):
                pid = paper.entry_id
                if pid not in seen:
                    seen.add(pid)
                    sources.append(
                        SearchSource(
                            title=paper.title,
                            url=pid,
                            snippet=paper.summary[:800],
                            source_type=SourceType.ARXIV,
                            authors=[str(a) for a in paper.authors[:6]],
                            year=paper.published.year if paper.published else None,
                        )
                    )
        except Exception as exc:
            logger.error("ArXiv search error for '%s': %s", query, exc)

    return sources[:max_results]


async def _semantic_scholar_search(
    sub_queries: list[str], max_results: int
) -> list[SearchSource]:
    base = "https://api.semanticscholar.org/graph/v1/paper/search"
    seen: set[str] = set()
    sources: list[SearchSource] = []

    async with httpx.AsyncClient(headers=_HEADERS, timeout=20.0) as client:
        for query in sub_queries:
            try:
                resp = await client.get(
                    base,
                    params={
                        "query": query,
                        "limit": max_results,
                        "fields": "title,authors,year,abstract,url,externalIds",
                    },
                )
                resp.raise_for_status()
                for paper in resp.json().get("data", []):
                    pid = paper.get("paperId", "")
                    abstract = paper.get("abstract") or ""
                    if pid and pid not in seen and abstract:
                        seen.add(pid)
                        doi = paper.get("externalIds", {}).get("DOI")
                        paper_url = (
                            paper.get("url")
                            or f"https://www.semanticscholar.org/paper/{pid}"
                        )
                        sources.append(
                            SearchSource(
                                title=paper.get("title", "Untitled"),
                                url=paper_url,
                                snippet=abstract[:800],
                                source_type=SourceType.SEMANTIC_SCHOLAR,
                                authors=[a["name"] for a in paper.get("authors", [])[:6]],
                                year=paper.get("year"),
                                doi=doi,
                            )
                        )
                # Respect Semantic Scholar's public rate limit
                await asyncio.sleep(0.35)
            except Exception as exc:
                logger.error("Semantic Scholar error for '%s': %s", query, exc)

    return sources[:max_results]


# ──────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ──────────────────────────────────────────────────────────────────────────────

async def execute_search(
    plan: QueryPlan,
    max_per_source: int = 5,
    include_academic: bool = True,
) -> list[SearchSource]:
    """
    Runs all applicable search engines in parallel according to the query plan's
    search_strategy, then merges and returns deduplicated results.
    """
    if max_per_source <= 0:
        return []

    tasks = []

    if not include_academic:
        tasks.append(_tavily_search(plan.sub_queries, max_per_source))
    else:
        if plan.search_strategy in ("mixed", "web_only"):
            tasks.append(_tavily_search(plan.sub_queries, max_per_source))

        if plan.search_strategy in ("mixed", "academic_only"):
            tasks.append(_arxiv_search(plan.sub_queries, max_per_source))
            tasks.append(_semantic_scholar_search(plan.sub_queries, max_per_source))

    if not tasks:  # Safety fallback
        tasks.append(_tavily_search(plan.sub_queries, max_per_source))

    gathered = await asyncio.gather(*tasks, return_exceptions=True)

    merged: list[SearchSource] = []
    for result in gathered:
        if isinstance(result, Exception):
            logger.error("Search task raised: %s", result)
        else:
            merged.extend(result)

    return merged or _offline_sources(plan)
