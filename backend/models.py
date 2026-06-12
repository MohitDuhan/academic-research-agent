from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class SourceType(str, Enum):
    WEB = "web"
    ARXIV = "arxiv"
    SEMANTIC_SCHOLAR = "semantic_scholar"


class SearchSource(BaseModel):
    title: str
    url: str
    snippet: str
    source_type: SourceType
    authors: list[str] = Field(default_factory=list)
    year: Optional[int] = None
    doi: Optional[str] = None


class ContentChunk(BaseModel):
    text: str
    source_url: str
    source_title: str
    chunk_index: int
    metadata: dict = Field(default_factory=dict)


class Claim(BaseModel):
    text: str
    sentence_index: int


class VerificationVerdict(str, Enum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNVERIFIED = "unverified"


class VerifiedClaim(BaseModel):
    claim: Claim
    verdict: VerificationVerdict
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    supporting_chunk: Optional[str] = None


class Citation(BaseModel):
    index: int
    apa_text: str
    url: str
    title: str
    authors: list[str]
    year: Optional[int]
    source_type: SourceType


class QueryPlan(BaseModel):
    main_query: str
    sub_queries: list[str]
    search_strategy: str   # "web_only" | "academic_only" | "mixed"
    domain_keywords: list[str]


class ResearchRequest(BaseModel):
    query: str = Field(min_length=5, max_length=500)
    # `0` is used for the LLM-only baseline configuration.
    max_sources: int = Field(default=5, ge=0, le=15)
    include_academic: bool = True
    enable_verification: bool = True


class ResearchResponse(BaseModel):
    query: str
    answer: str
    verified_claims: list[VerifiedClaim]
    citations: list[Citation]
    sources_used: int
    hallucination_rate: float
    support_rate: float
    processing_time_seconds: float
    query_plan: QueryPlan
