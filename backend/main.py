"""
FastAPI application — orchestrates the full seven-stage research pipeline.

Stages per request:
  1. Query Planning      — decompose query into a search strategy
  2. Multi-source Search — Tavily + ArXiv + Semantic Scholar in parallel
  3. Content Fetching    — retrieve full text; chunk into overlapping segments
  4. Vector Indexing     — embed chunks and store in ChromaDB (session-scoped)
  5. Retrieval & Synthesis — top-k semantic search → LLM answer with [N] citations
  6. Hallucination Check — extract claims → verify each against source chunks
  7. Metrics & Cleanup   — compute support/hallucination rates; purge session data
"""

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.agent.executor import execute_search
from backend.agent.fetcher import fetch_and_chunk
from backend.agent.planner import plan_query
from backend.agent.summarizer import generate_answer
from backend.agent.verifier import verify_all_claims
from backend.config import get_settings
from backend.models import ResearchRequest, ResearchResponse, VerificationVerdict
from backend.store.vectorstore import get_vector_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up the embedding model before the first request arrives."""
    from backend.store.embeddings import _load_model
    logger.info("Pre-loading sentence-transformer embedding model...")
    try:
        _load_model()
    except Exception as exc:
        logger.warning("Embedding warm-up skipped: %s", exc)
    logger.info("Research Agent API is ready.")
    yield


app = FastAPI(
    title="Academic Research Agent API",
    description=(
        "LLM-powered academic research with multi-source retrieval, "
        "hallucination detection, and APA citation generation."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model": get_settings().llm_model}


@app.post("/research", response_model=ResearchResponse)
async def conduct_research(request: ResearchRequest) -> ResearchResponse:
    """Execute the full research pipeline for a user query."""
    t0 = time.perf_counter()
    session_id = uuid.uuid4().hex
    store = get_vector_store()

    try:
        # ── Stage 1: Query Planning ────────────────────────────────────────
        logger.info("[%s] Planning: %s", session_id[:8], request.query[:80])
        plan = await plan_query(request.query)

        sources = []
        chunks = []

        # ── Stage 2: Multi-source Search ──────────────────────────────────
        if request.max_sources > 0:
            logger.info("[%s] Searching (strategy=%s)", session_id[:8], plan.search_strategy)
            sources = await execute_search(
                plan,
                max_per_source=request.max_sources,
                include_academic=request.include_academic,
            )

            if not sources and request.include_academic:
                raise HTTPException(
                    status_code=503, detail="All search engines returned no results."
                )

            # ── Stage 3: Content Fetching & Chunking ──────────────────────
            logger.info("[%s] Fetching content from %d sources", session_id[:8], len(sources))
            chunks = await fetch_and_chunk(sources)

            if sources and not chunks:
                raise HTTPException(
                    status_code=503, detail="Could not extract text from any source."
                )

            # ── Stage 4: Embed & Index ─────────────────────────────────────
            if chunks:
                store.add_chunks(chunks, session_id=session_id)

        # ── Stage 5: Retrieve & Synthesise ────────────────────────────────
        settings = get_settings()
        retrieved = (
            store.retrieve(request.query, top_k=settings.top_k_chunks, session_id=session_id)
            if chunks
            else []
        )
        logger.info("[%s] Retrieved %d chunks for synthesis", session_id[:8], len(retrieved))

        answer, citations = await generate_answer(request.query, retrieved, sources)

        # ── Stage 6: Hallucination Verification ───────────────────────────
        verified_claims = []
        if request.enable_verification:
            logger.info("[%s] Running claim verification...", session_id[:8])
            verified_claims = await verify_all_claims(answer, session_id)

        # ── Stage 7: Metrics ───────────────────────────────────────────────
        if verified_claims:
            total = len(verified_claims)
            n_unverified = sum(
                1 for c in verified_claims if c.verdict == VerificationVerdict.UNVERIFIED
            )
            n_supported = sum(
                1 for c in verified_claims if c.verdict == VerificationVerdict.SUPPORTED
            )
            hallucination_rate = round(n_unverified / total, 3)
            support_rate = round(n_supported / total, 3)
        else:
            hallucination_rate = 0.0
            support_rate = 1.0

        elapsed = round(time.perf_counter() - t0, 2)
        logger.info(
            "[%s] Done in %.2fs — support=%.0f%% hallucination=%.0f%%",
            session_id[:8],
            elapsed,
            support_rate * 100,
            hallucination_rate * 100,
        )

        return ResearchResponse(
            query=request.query,
            answer=answer,
            verified_claims=verified_claims,
            citations=citations,
            sources_used=len(sources),
            hallucination_rate=hallucination_rate,
            support_rate=support_rate,
            processing_time_seconds=elapsed,
            query_plan=plan,
        )

    finally:
        # Always clean up session data to prevent cross-request bleed
        try:
            store.delete_session(session_id)
        except Exception:
            pass
