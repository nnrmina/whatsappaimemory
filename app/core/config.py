"""Environment-driven configuration with validation (fails fast on bad values)."""
from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.schemas.historical_import import HistoryAccount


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
    webhook_recovery_interval_seconds: int = Field(15, ge=1)
    vector_recovery_interval_seconds: int = Field(30, ge=1)

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:14b"
    ollama_think: bool = True
    ollama_temperature: float = Field(0.2, ge=0.0, le=2.0)
    ollama_top_p: float = Field(0.9, gt=0.0, le=1.0)
    ollama_top_k: int = Field(20, ge=1)
    ollama_num_ctx: int = Field(8192, ge=512)
    ollama_num_predict: int = Field(6144, ge=128)
    ollama_timeout_seconds: float = Field(180.0, gt=0)
    ollama_max_retries: int = Field(2, ge=0, le=5)
    ollama_keep_alive: str = "5m"

    # --- Embedding / Memory (Phase 4) ---
    embedding_model: str = "bge-m3:latest"
    embedding_batch_size: int = Field(16, ge=1, le=128)
    embedding_timeout_seconds: float = Field(60.0, gt=0)
    embedding_max_retries: int = Field(2, ge=0, le=5)
    embedding_keep_alive: str = "5m"
    max_concurrent_ai_tasks: int = Field(1, ge=1, le=4)

    # --- RAG / Chat (Phase 5) ---
    rag_default_top_k: int = Field(8, ge=1, le=50)
    rag_similarity_threshold: float = Field(0.25, ge=0.0, le=1.0)
    rag_candidate_limit: int = Field(25, ge=1, le=100)
    rag_max_evidence_items: int = Field(16, ge=1, le=50)
    rag_auto_recover_outbox: bool = True

    # --- WhatsApp Cloud API (Phase 6) ---
    whatsapp_api_version: str = "v21.0"
    whatsapp_phone_number_id: str = ""
    whatsapp_access_token: str = ""
    whatsapp_verify_token: str = ""
    whatsapp_app_secret: str = ""
    whatsapp_tenant_id: str = "whatsapp"
    whatsapp_reply_on_ingest: bool = True
    whatsapp_outbound_enabled: bool = True
    whatsapp_max_reply_chars: int = Field(3800, ge=200, le=4096)
    whatsapp_timeout_seconds: float = Field(30.0, gt=0)
    whatsapp_max_retries: int = Field(2, ge=0, le=5)

    # --- Evolution API v2 (Passive Memory, Phase 6b) ---
    evolution_api_url: str = "http://127.0.0.1:8085"
    evolution_api_key: str = ""
    evolution_webhook_secret: str = ""
    evolution_instance_name: str = "memory-test"
    evolution_tenant_id: str = "evolution"
    evolution_allowed_chats: str = ""
    evolution_require_allowed_chats: bool = True
    evolution_timeout_seconds: float = Field(30.0, gt=0)
    evolution_max_retries: int = Field(2, ge=0, le=5)
    evolution_history_account: HistoryAccount | None = None

    dashboard_access_token: str = ""
    dashboard_tenant_id: str = ""
    dashboard_user_id: str = ""
    summary_max_messages: int = Field(0, ge=0, le=5000)
    summary_think: bool = True
    summary_chunk_messages: int = Field(40, ge=5, le=200)
    summary_chunk_chars: int = Field(6000, ge=1000, le=30000)
    summary_timezone: str = "Asia/Baku"
    summary_job_ttl_seconds: int = Field(3600, ge=60, le=86400)

    api_key: str = ""
    secret_key: str = ""

    # --- Audio / ASR (Phase 2) ---
    storage_temp_dir: str = "storage/temp"
    whisper_model_path: str = "models/ct2/whisper-large-v3-turbo-fp16"
    whisper_model_name: str = "whisper-large-v3-turbo"
    whisper_device: Literal["cuda", "cpu", "auto"] = "cuda"
    whisper_compute_type: str = "float16"
    whisper_beam_size: int = Field(5, ge=1, le=10)
    whisper_vad_filter: bool = True
    whisper_idle_unload_seconds: int = Field(300, ge=0)  # 0 = never auto-unload
    supported_languages: str = "az,en,ru"
    language_min_probability: float = Field(0.5, ge=0, le=1)
    low_confidence_avg_logprob: float = -1.0
    max_audio_bytes: int = Field(50 * 1024 * 1024, gt=0)
    max_audio_seconds: float = Field(1800.0, gt=0)
    min_audio_seconds: float = Field(0.3, gt=0)
    silence_rms_dbfs: float = -55.0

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

    @field_validator("api_key")
    @classmethod
    def _require_api_key_in_prod(cls, v: str, info):
        if info.data.get("app_env") == "production" and not v.strip():
            raise ValueError("API_KEY must be set in production")
        return v

    @property
    def supported_language_list(self) -> list[str]:
        return [c.strip() for c in self.supported_languages.split(",") if c.strip()]

    @property
    def evolution_allowed_chat_list(self) -> list[str]:
        return [c.strip() for c in self.evolution_allowed_chats.split(",") if c.strip()]

    @property
    def database_url(self) -> str:
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
