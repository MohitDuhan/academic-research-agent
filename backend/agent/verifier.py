"""
Hallucination detection and claim verification module.

This is the core novel contribution of the system.

Pipeline:
  1. Extract individual verifiable factual claims from the generated answer (LLM call).
  2. For each claim, retrieve the 3 most semantically similar source chunks from the
     session-scoped vector store.
  3. Ask the LLM to judge whether the claim is supported by those chunks.
  4. Return a VerifiedClaim record with a verdict, confidence score, and reasoning.

Verdict taxonomy:
  - supported           → claim is directly corroborated by at least one source chunk
  - partially_supported → sources hint at the claim but do not fully confirm it
  - unverified          → no retrieved chunk adequately supports the claim (hallucination)
"""

import asyncio
import json
import logging
import re

from anthropic import AsyncAnthropic

from backend.config import get_settings
from backend.models import Claim, VerificationVerdict, VerifiedClaim
from backend.store.vectorstore import get_vector_store

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Prompts
# ──────────────────────────────────────────────────────────────────────────────

_EXTRACT_PROMPT = """Extract all distinct verifiable factual claims from the text below.

A factual claim is a specific, concrete assertion that can be true or false (not
opinions, hedged statements, or meta-commentary about the document itself).

Return ONLY a JSON array — no markdown, no explanation:
[{{"text": "<claim text>", "sentence_index": <0-based position>}}, ...]

If no verifiable claims exist, return [].

Text:
{answer_text}"""

_VERIFY_PROMPT = """You are a strict fact-checker.  Determine whether the CLAIM below is
supported by the SOURCE EXCERPTS provided.

CLAIM: {claim}

SOURCE EXCERPTS:
{context}

Respond with ONLY a JSON object — no markdown, no explanation:
{{
  "verdict": "supported" | "partially_supported" | "unverified",
  "confidence": <float 0.0–1.0>,
  "reasoning": "<one sentence justification>",
  "supporting_excerpt": "<most relevant quote, or null>"
}}

Verdict rules:
- "supported"            → at least one excerpt directly and explicitly confirms the claim
- "partially_supported"  → excerpts suggest the claim is plausible but do not confirm it
- "unverified"           → no excerpt provides adequate support for the claim"""


# ──────────────────────────────────────────────────────────────────────────────
# Claim extraction
# ──────────────────────────────────────────────────────────────────────────────

async def extract_claims(answer_text: str) -> list[Claim]:
    """Parses the generated answer into a list of discrete, verifiable claims."""
    settings = get_settings()
    client = AsyncAnthropic(api_key=settings.anthropic_api_key)

    try:
        response = await client.messages.create(
            model=settings.llm_model,
            max_tokens=1024,
            messages=[
                {
                    "role": "user",
                    "content": _EXTRACT_PROMPT.format(answer_text=answer_text),
                }
            ],
        )
        raw = response.content[0].text.strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
        claims_data = json.loads(raw)
        return [
            Claim(**c)
            for c in claims_data
            if len(c.get("text", "")) >= settings.min_claim_length
        ]
    except Exception as exc:
        logger.warning("Claim extraction failed: %s", exc)
        # Offline fallback: split the answer into simple sentence-sized claims.
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer_text) if len(s.strip()) >= settings.min_claim_length]
        return [Claim(text=s, sentence_index=i) for i, s in enumerate(sentences)]


# ──────────────────────────────────────────────────────────────────────────────
# Single-claim verification
# ──────────────────────────────────────────────────────────────────────────────

async def _verify_one(claim: Claim, session_id: str) -> VerifiedClaim:
    """Verifies a single claim against the session's stored source chunks."""
    settings = get_settings()
    client = AsyncAnthropic(api_key=settings.anthropic_api_key)
    store = get_vector_store()

    # Retrieve the 3 chunks most semantically similar to the claim
    chunks = store.retrieve(claim.text, top_k=3, session_id=session_id)

    if not chunks:
        return VerifiedClaim(
            claim=claim,
            verdict=VerificationVerdict.UNVERIFIED,
            confidence=0.0,
            reasoning="No relevant source chunks were found for this claim.",
            supporting_chunk=None,
        )

    context = "\n---\n".join(f"[{i+1}] {c['text']}" for i, c in enumerate(chunks))

    try:
        response = await client.messages.create(
            model=settings.llm_model,
            max_tokens=512,
            messages=[
                {
                    "role": "user",
                    "content": _VERIFY_PROMPT.format(
                        claim=claim.text, context=context
                    ),
                }
            ],
        )
        raw = response.content[0].text.strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
        result = json.loads(raw)

        return VerifiedClaim(
            claim=claim,
            verdict=VerificationVerdict(result.get("verdict", "unverified")),
            confidence=float(result.get("confidence", 0.5)),
            reasoning=result.get("reasoning", ""),
            supporting_chunk=result.get("supporting_excerpt"),
        )

    except Exception as exc:
        logger.warning("Single-claim verification failed, using heuristic fallback: %s", exc)

        claim_terms = {
            w.lower()
            for w in re.findall(r"[A-Za-z0-9_]+", claim.text)
            if len(w) > 3
        }
        support_score = 0.0
        best_chunk = None

        for chunk in chunks:
            chunk_terms = {
                w.lower()
                for w in re.findall(r"[A-Za-z0-9_]+", chunk["text"])
                if len(w) > 3
            }
            if not claim_terms:
                continue
            overlap = len(claim_terms & chunk_terms) / len(claim_terms)
            if overlap > support_score:
                support_score = overlap
                best_chunk = chunk["text"]

        if support_score >= 0.35:
            verdict = VerificationVerdict.SUPPORTED
            reasoning = "The claim shares substantial keyword overlap with a retrieved source chunk."
        elif support_score >= 0.15:
            verdict = VerificationVerdict.PARTIALLY_SUPPORTED
            reasoning = "The claim is related to retrieved material but is not fully confirmed."
        else:
            verdict = VerificationVerdict.UNVERIFIED
            reasoning = "No retrieved chunk provided enough lexical evidence to support the claim."

        return VerifiedClaim(
            claim=claim,
            verdict=verdict,
            confidence=round(min(1.0, support_score + 0.25), 2) if verdict != VerificationVerdict.UNVERIFIED else 0.0,
            reasoning=reasoning,
            supporting_chunk=best_chunk,
        )


# ──────────────────────────────────────────────────────────────────────────────
# Full pipeline
# ──────────────────────────────────────────────────────────────────────────────

async def verify_all_claims(answer_text: str, session_id: str) -> list[VerifiedClaim]:
    """
    Runs the complete hallucination detection pipeline:
      extract_claims → verify each claim → return list[VerifiedClaim]
    """
    claims = await extract_claims(answer_text)
    if not claims:
        logger.info("No verifiable claims found in the answer.")
        return []

    logger.info("Verifying %d extracted claims...", len(claims))
    results: list[VerifiedClaim] = []

    for i, claim in enumerate(claims):
        verified = await _verify_one(claim, session_id)
        results.append(verified)
        # Small stagger to stay within API rate limits
        if i < len(claims) - 1:
            await asyncio.sleep(0.25)

    return results
