"""Centralized, validated configuration (12-factor style)."""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM
    openai_api_key: str
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    temperature: float = 0.0

    # Vector store
    chroma_dir: str = "./.chroma"
    collection_name: str = "docs"
    vector_top_k: int = 6

    # Knowledge graph
    kg_path: str = "./.kg/graph.json"
    kg_top_k: int = 6

    # Fusion
    fused_top_k: int = 5
    rrf_k: int = 60

    # LangSmith observability — picked up automatically by LangChain
    # via env vars: LANGCHAIN_TRACING_V2, LANGCHAIN_API_KEY, LANGCHAIN_PROJECT
    langchain_tracing_v2: bool = False
    langchain_api_key: str = ""
    langchain_project: str = "modular-rag-agent"


@lru_cache
def get_settings() -> Settings:
    return Settings()
