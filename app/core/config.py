"""Environment-driven configuration with validation (fails fast on bad values)."""
from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"

    postgres_host: str = "localhost"
    postgres_port: int = Field(5432, ge=1, le=65535)
    postgres_db: str
    postgres_user: str
    postgres_password: str = Field(min_length=1)

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "conversation_memories"
    embedding_dim: int = Field(1024, gt=0)

    redis_url: str = "redis://localhost:6379/0"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"

    secret_key: str = ""

    @field_validator("log_level")
    @classmethod
    def _valid_level(cls, v: str) -> str:
        v = v.upper()
        if v not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("invalid LOG_LEVEL")
        return v

    @field_validator("postgres_password")
    @classmethod
    def _no_placeholder_in_prod(cls, v: str, info):
        if info.data.get("app_env") == "production" and v == "CHANGE_ME":
            raise ValueError("POSTGRES_PASSWORD placeholder not allowed in production")
        return v

    @property
    def database_url(self) -> str:
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
