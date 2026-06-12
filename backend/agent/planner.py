"""
Query planning module.

Decomposes a raw user query into a structured QueryPlan that directs downstream
search and retrieval. Uses the LLM to infer the best search strategy and extract
domain-specific sub-questions.
"""

import json
import logging
import re

from anthropic import AsyncAnthropic

from backend.config import get_settings
from backend.models import QueryPlan

logger = logging.getLogger(__name__)

_PLAN_SYSTEM = """You are a research planning assistant. Analyze the user's query and
produce a structured JSON search plan. Return ONLY valid JSON — no markdown, no prose.

Schema:
{
  "main_query": "<refined, precise version of the original query>",
  "sub_queries": ["<focused sub-question 1>", "<focused sub-question 2>", "<focused sub-question 3>"],
  "search_strategy": "<web_only | academic_only | mixed>",
  "domain_keywords": ["<keyword1>", "<keyword2>", "<keyword3>", "<keyword4>"]
}

Rules:
- sub_queries must be 2–4 items; each addresses a distinct aspect of the main query
- search_strategy is "academic_only" if the query is clearly about research papers/algorithms;
  "web_only" for current events/tools/tutorials; "mixed" otherwise
- domain_keywords are the 4 most discriminating technical terms in the query"""


async def plan_query(user_query: str) -> QueryPlan:
    """Decomposes a user query into a structured multi-source search plan."""
    settings = get_settings()
    client = AsyncAnthropic(api_key=settings.anthropic_api_key)

    try:
        response = await client.messages.create(
            model=settings.llm_model,
            max_tokens=512,
            system=_PLAN_SYSTEM,
            messages=[{"role": "user", "content": f"Plan a search for: {user_query}"}],
        )
        raw = response.content[0].text.strip()
        # Strip accidental markdown fences
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
        data = json.loads(raw)
        return QueryPlan(**data)

    except Exception as exc:
        logger.warning("Query planning LLM call failed (%s). Using fallback plan.", exc)
        return QueryPlan(
            main_query=user_query,
            sub_queries=[user_query],
            search_strategy="mixed",
            domain_keywords=user_query.split()[:4],
        )
