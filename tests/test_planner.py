"""
Unit tests for the query planner module.

Uses unittest.mock to patch the Anthropic client so tests run without an API key.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.models import QueryPlan


@pytest.fixture()
def valid_plan_json():
    return json.dumps({
        "main_query": "How does RAG reduce LLM hallucination?",
        "sub_queries": [
            "retrieval-augmented generation hallucination reduction",
            "RAG vs baseline LLM factual accuracy",
        ],
        "search_strategy": "mixed",
        "domain_keywords": ["RAG", "hallucination", "LLM", "retrieval"],
    })


@pytest.mark.asyncio
async def test_plan_query_returns_valid_plan(valid_plan_json):
    """plan_query should parse a well-formed LLM JSON response into a QueryPlan."""
    mock_content = MagicMock()
    mock_content.text = valid_plan_json

    mock_response = MagicMock()
    mock_response.content = [mock_content]

    with patch("backend.agent.planner.AsyncAnthropic") as MockClient:
        instance = MockClient.return_value
        instance.messages.create = AsyncMock(return_value=mock_response)

        from backend.agent.planner import plan_query

        plan = await plan_query("How does RAG reduce hallucination?")

    assert isinstance(plan, QueryPlan)
    assert len(plan.sub_queries) >= 1
    assert plan.search_strategy in ("web_only", "academic_only", "mixed")
    assert len(plan.domain_keywords) >= 1


@pytest.mark.asyncio
async def test_plan_query_fallback_on_bad_json():
    """plan_query should return a safe fallback plan when the LLM returns invalid JSON."""
    mock_content = MagicMock()
    mock_content.text = "This is not valid JSON at all."

    mock_response = MagicMock()
    mock_response.content = [mock_content]

    with patch("backend.agent.planner.AsyncAnthropic") as MockClient:
        instance = MockClient.return_value
        instance.messages.create = AsyncMock(return_value=mock_response)

        from backend.agent.planner import plan_query

        plan = await plan_query("test query")

    assert isinstance(plan, QueryPlan)
    assert plan.main_query == "test query"
    assert plan.sub_queries == ["test query"]


@pytest.mark.asyncio
async def test_plan_query_fallback_on_api_error():
    """plan_query should not raise — it should return a safe fallback on API failure."""
    with patch("backend.agent.planner.AsyncAnthropic") as MockClient:
        instance = MockClient.return_value
        instance.messages.create = AsyncMock(side_effect=RuntimeError("network error"))

        from backend.agent.planner import plan_query

        plan = await plan_query("some query")

    assert plan.search_strategy == "mixed"
