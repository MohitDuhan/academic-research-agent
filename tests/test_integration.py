"""
Integration tests for the FastAPI application.

These tests spin up the FastAPI app via TestClient (synchronous) and run a
real API call.  They require valid ANTHROPIC_API_KEY and TAVILY_API_KEY
environment variables and will be skipped if neither is present.

Run with:  pytest tests/test_integration.py -v
"""

import os

import pytest
from fastapi.testclient import TestClient


def _has_api_keys() -> bool:
    ant = os.getenv("ANTHROPIC_API_KEY", "")
    tav = os.getenv("TAVILY_API_KEY", "")
    # Real keys have well-known prefixes; dummy/placeholder values are rejected
    return ant.startswith("sk-ant-") and tav.startswith("tvly-")


skip_no_keys = pytest.mark.skipif(
    not _has_api_keys(),
    reason="ANTHROPIC_API_KEY and TAVILY_API_KEY must be set for integration tests",
)


@pytest.fixture(scope="module")
def client():
    from backend.main import app
    with TestClient(app) as c:
        yield c


@skip_no_keys
def test_health_endpoint(client):
    """The /health endpoint should return 200 with status='healthy'."""
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "healthy"


@skip_no_keys
def test_research_returns_answer(client):
    """A well-formed research request should return an answer with citations."""
    payload = {
        "query": "What is retrieval-augmented generation?",
        "max_sources": 3,
        "include_academic": True,
        "enable_verification": True,
    }
    resp = client.post("/research", json=payload, timeout=180)
    assert resp.status_code == 200

    data = resp.json()
    assert len(data["answer"]) > 100, "Answer should be a substantial paragraph"
    assert data["sources_used"] > 0
    assert isinstance(data["citations"], list)
    assert 0.0 <= data["hallucination_rate"] <= 1.0
    assert 0.0 <= data["support_rate"] <= 1.0


@skip_no_keys
def test_research_without_verification(client):
    """Disabling verification should return an answer with no verified_claims."""
    payload = {
        "query": "How does database indexing work?",
        "max_sources": 2,
        "include_academic": False,
        "enable_verification": False,
    }
    resp = client.post("/research", json=payload, timeout=120)
    assert resp.status_code == 200
    data = resp.json()
    assert data["verified_claims"] == []
    assert data["hallucination_rate"] == 0.0


def test_short_query_rejected():
    """Queries shorter than 5 characters should be rejected with 422."""
    from backend.main import app
    with TestClient(app) as c:
        resp = c.post("/research", json={"query": "hi"})
    assert resp.status_code == 422
