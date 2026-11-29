"""Centralized configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings validated via Pydantic."""

    database_url: str = ""
    supabase_url: str = ""
    supabase_service_key: str = ""
    storage_bucket: str = "kb-pdfs"

    llm_provider: str = "groq"
    groq_api_key: str = ""
    llm_model: str = "openai/gpt-oss-120b"
    rewrite_model: str = "openai/gpt-oss-20b"

    embed_backend: str = "local"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_dim: int = 384

    admin_api_key: str = ""
    max_pdf_mb: int = 10

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
