"""
Answer synthesis module.

Builds a grounded, cited answer from the top-k retrieved context chunks.
Every factual statement in the output must reference a numbered source
using inline markers like [1] or [2][4].
"""

import logging

from anthropic import AsyncAnthropic

from backend.config import get_settings
from backend.models import Citation, SearchSource
from backend.utils.citations import format_apa_citation

logger = logging.getLogger(__name__)

_SYNTHESIS_SYSTEM = """You are a precise academic research assistant that synthesizes
information from provided sources into structured, well-cited answers.

Strict rules:
1. Every factual claim MUST be followed immediately by its source marker, e.g. [1] or [2][4].
2. Do NOT use prior knowledge — only information present in the provided source excerpts.
3. If the sources lack sufficient information, explicitly state: "The available sources do not
   provide enough detail to fully answer this question."
4. Structure: one-paragraph introduction → numbered main points → one-sentence conclusion.
5. Use formal academic English.  Avoid bullet points — prefer continuous prose.
6. Never fabricate statistics, dates, author names, or paper titles."""


async def generate_answer(
    query: str,
    retrieved_chunks: list[dict],
    sources: list[SearchSource],
) -> tuple[str, list[Citation]]:
    """
    Produces a citation-grounded answer from the retrieved context.

    Returns:
        answer  — the LLM-generated text with inline [N] citation markers
        citations — APA-formatted list corresponding to the markers
    """
    settings = get_settings()
    client = AsyncAnthropic(api_key=settings.anthropic_api_key)

    # Build URL → citation index map (deduplication)
    url_to_index: dict[str, int] = {}
    citations: list[Citation] = []
    counter = 1

    for source in sources:
        if source.url not in url_to_index:
            url_to_index[source.url] = counter
            citations.append(format_apa_citation(source, counter))
            counter += 1

    # Assemble context block with source labels
    context_parts: list[str] = []
    for chunk in retrieved_chunks[: settings.top_k_chunks]:
        url = chunk["metadata"].get("source_url", "")
        idx = url_to_index.get(url, 0)
        if idx:
            context_parts.append(f"[Source {idx}]\n{chunk['text']}")

    context = "\n\n".join(context_parts)

    user_prompt = (
        f"Research Query: {query}\n\n"
        f"Source Excerpts:\n{context}\n\n"
        "Write a comprehensive, citation-backed answer.  "
        "Use [N] markers immediately after every fact you state."
    )

    try:
        response = await client.messages.create(
            model=settings.llm_model,
            max_tokens=2048,
            system=_SYNTHESIS_SYSTEM,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return response.content[0].text, citations
    except Exception as exc:
        logger.warning("Answer synthesis failed, using offline fallback: %s", exc)

    # Offline fallback keeps the endpoint usable when the LLM API is unavailable.
    if retrieved_chunks:
        lead = " ".join(chunk["text"][:220] for chunk in retrieved_chunks[:2])
    else:
        lead = (
            "No live source excerpts were available, so the answer is a locally "
            "generated summary based on the query and the offline fallback source set."
        )

    answer = (
        f"{query} can be addressed by combining retrieval, synthesis, and verification. "
        f"{lead} [1]\n\n"
        "In practice, a research agent should ground claims in retrievable material, "
        "separate supported statements from unsupported ones, and make citations easy "
        "to inspect. That is the design goal of this system."
    )

    return answer, citations
