"""Environment-driven application settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration loaded from environment variables or optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["mock", "openai"] = "mock"
    embedding_provider: Literal["mock", "openai"] = "mock"
    embedding_dim: int = Field(default=384, ge=64, le=3072)

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    postgres_user: str = "rag"
    postgres_password: str = "ragpassword"
    postgres_db: str = "ragdb"
    postgres_host: str = "localhost"
    postgres_port: int = 5432

    s3_endpoint_url: str = "http://localhost:9000"
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = "minioadmin"
    s3_bucket: str = "rag-docs"
    s3_region: str = "us-east-1"

    use_in_memory_backends: bool = False

    rrf_k: int = Field(default=60, ge=1, le=500)
    chunk_size_words: int = Field(default=120, ge=20, le=1000)
    chunk_overlap_words: int = Field(default=25, ge=0, le=250)

    require_api_key: bool = False
    api_keys_csv: str = ""

    @property
    def asyncpg_dsn(self) -> str:
        """Return PostgreSQL DSN for asyncpg connections."""
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def api_keys(self) -> dict[str, str]:
        """Parse comma-separated ``key:tenant`` pairs into a lookup mapping."""
        mapping: dict[str, str] = {}
        for item in self.api_keys_csv.split(","):
            entry = item.strip()
            if not entry or ":" not in entry:
                continue
            key, tenant = entry.split(":", 1)
            key = key.strip()
            tenant = tenant.strip()
            if key and tenant:
                mapping[key] = tenant
        return mapping


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
