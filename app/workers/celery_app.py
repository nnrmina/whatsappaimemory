"""Celery application configured for single-GPU concurrency safety (Phase 6)."""
from celery import Celery

from app.core.config import get_settings

_settings = get_settings()

celery_app = Celery(
    "whatsapp_ai_memory",
    broker=_settings.redis_url,
    backend=_settings.redis_url,
    include=["app.workers.ingestion_worker"],
)
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    worker_concurrency=1,  # prevents concurrent Whisper + Qwen3 + BGE-M3 GPU OOM
    broker_connection_retry_on_startup=True,
)
