from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    anthropic_api_key: str
    tavily_api_key: str

    llm_model: str = "claude-sonnet-4-6"
    embedding_model: str = "all-MiniLM-L6-v2"
    chroma_persist_dir: str = str(PROJECT_ROOT / "data" / "chroma_db")
    chroma_collection_name: str = "research_chunks"

    max_web_results: int = 5
    max_arxiv_results: int = 5
    max_semantic_results: int = 5
    top_k_chunks: int = 8

    chunk_size: int = 600       # words per chunk
    chunk_overlap: int = 80     # overlapping words between chunks
    min_claim_length: int = 20  # ignore claims shorter than this


@lru_cache
def get_settings() -> Settings:
    return Settings()
