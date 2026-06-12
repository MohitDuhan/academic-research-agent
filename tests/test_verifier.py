"""
Unit tests for the hallucination detection (verifier) module.

All LLM and vector-store calls are mocked so tests run offline.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.models import Claim, VerificationVerdict


@pytest.fixture()
def sample_claim():
    return Claim(text="Transformer models use self-attention to relate tokens.", sentence_index=0)


@pytest.fixture()
def sample_chunks():
    return [
        {
            "text": "The transformer architecture relies on self-attention mechanisms "
                    "to compute relationships between all tokens in a sequence.",
            "metadata": {"source_url": "https://example.com/paper", "source_title": "Attention is All You Need"},
            "similarity": 0.91,
        }
    ]


@pytest.mark.asyncio
async def test_extract_claims_parses_json(sample_claim):
    """extract_claims should parse a valid LLM JSON response into Claim objects."""
    payload = json.dumps([{"text": sample_claim.text, "sentence_index": 0}])
    mock_content = MagicMock(); mock_content.text = payload
    mock_response = MagicMock(); mock_response.content = [mock_content]

    with patch("backend.agent.verifier.AsyncAnthropic") as MockClient:
        instance = MockClient.return_value
        instance.messages.create = AsyncMock(return_value=mock_response)

        from backend.agent.verifier import extract_claims

        claims = await extract_claims("Transformer models use self-attention.")

    assert len(claims) == 1
    assert claims[0].text == sample_claim.text


@pytest.mark.asyncio
async def test_extract_claims_returns_empty_on_bad_json():
    """extract_claims should return [] when the LLM produces malformed JSON."""
    mock_content = MagicMock(); mock_content.text = "not json"
    mock_response = MagicMock(); mock_response.content = [mock_content]

    with patch("backend.agent.verifier.AsyncAnthropic") as MockClient:
        instance = MockClient.return_value
        instance.messages.create = AsyncMock(return_value=mock_response)

        from backend.agent.verifier import extract_claims

        claims = await extract_claims("some answer text")

    assert claims == []


@pytest.mark.asyncio
async def test_verify_claim_supported(sample_claim, sample_chunks):
    """A claim that matches source chunks should be marked 'supported'."""
    verify_payload = json.dumps({
        "verdict": "supported",
        "confidence": 0.95,
        "reasoning": "The source directly states that transformers use self-attention.",
        "supporting_excerpt": "The transformer architecture relies on self-attention mechanisms.",
    })
    mock_content = MagicMock(); mock_content.text = verify_payload
    mock_response = MagicMock(); mock_response.content = [mock_content]

    with (
        patch("backend.agent.verifier.AsyncAnthropic") as MockClient,
        patch("backend.agent.verifier.get_vector_store") as mock_store_fn,
    ):
        instance = MockClient.return_value
        instance.messages.create = AsyncMock(return_value=mock_response)

        mock_store = MagicMock()
        mock_store.retrieve.return_value = sample_chunks
        mock_store_fn.return_value = mock_store

        from backend.agent.verifier import _verify_one

        result = await _verify_one(sample_claim, session_id="test-session")

    assert result.verdict == VerificationVerdict.SUPPORTED
    assert result.confidence >= 0.9


@pytest.mark.asyncio
async def test_verify_claim_unverified_when_no_chunks(sample_claim):
    """A claim with no matching chunks should be marked 'unverified'."""
    with patch("backend.agent.verifier.get_vector_store") as mock_store_fn:
        mock_store = MagicMock()
        mock_store.retrieve.return_value = []
        mock_store_fn.return_value = mock_store

        from backend.agent.verifier import _verify_one

        result = await _verify_one(sample_claim, session_id="empty-session")

    assert result.verdict == VerificationVerdict.UNVERIFIED
    assert result.confidence == 0.0
