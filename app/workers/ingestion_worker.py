"""Durable Celery worker tasks using a persistent per-worker asyncio event loop.

Why a persistent per-worker loop:
`get_engine()` (`asyncpg` QueuePool) and `get_qdrant()` (`httpx.AsyncClient`) are cached
process-wide singletons. Calling `asyncio.run()` per task closes the loop after task 1,
leaving pooled connections bound to a dead loop and raising
`RuntimeError: Event loop is closed` / `Future attached to a different loop` on task 2.
Reusing one event loop per Celery worker process keeps all async pools valid across tasks.
"""
import asyncio
import logging
import threading
from collections.abc import Coroutine
from typing import Any

from celery.signals import worker_process_shutdown

from app.database.postgres import get_engine, get_sessionmaker
from app.database.qdrant import get_qdrant
from app.schemas.evolution import NormalizedEvolutionMessage
from app.schemas.whatsapp import InboundWhatsAppEvent
from app.services.evolution_message_service import EvolutionMessageService
from app.services.whatsapp_message_service import WhatsAppMessageService
from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)

_loop_lock = threading.Lock()
_worker_loop: asyncio.AbstractEventLoop | None = None


def _get_worker_loop() -> asyncio.AbstractEventLoop:
    global _worker_loop
    if _worker_loop is None or _worker_loop.is_closed():
        _worker_loop = asyncio.new_event_loop()
    return _worker_loop


def run_in_worker_loop(coro: Coroutine[Any, Any, Any]) -> Any:
    """Execute an async coroutine on the worker process's persistent event loop."""
    with _loop_lock:
        loop = _get_worker_loop()
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(coro)


@worker_process_shutdown.connect
def _shutdown_worker_loop(**_kwargs: Any) -> None:
    """Cleanly dispose async pools and close the worker event loop on shutdown."""
    global _worker_loop
    if _worker_loop is None or _worker_loop.is_closed():
        return
    try:
        async def _cleanup() -> None:
            if get_engine.cache_info().currsize:
                await get_engine().dispose()
            if get_qdrant.cache_info().currsize:
                await get_qdrant().close()

        _worker_loop.run_until_complete(_cleanup())
    except Exception:
        logger.warning("Error during worker async cleanup", exc_info=True)
    finally:
        _worker_loop.close()
        _worker_loop = None


async def _run_event(event_data: dict) -> dict:
    event = InboundWhatsAppEvent.model_validate(event_data)
    async with get_sessionmaker()() as session:
        svc = WhatsAppMessageService(session)
        return await svc.process_event(event)


@celery_app.task(bind=True, max_retries=3, name="whatsapp.process_event")
def process_whatsapp_event_task(self, event_data: dict) -> dict:
    """Execute voice/text ingestion or RAG query in the background worker."""
    try:
        return run_in_worker_loop(_run_event(event_data))
    except Exception as exc:
        logger.warning(
            "Celery task failed (attempt %d/%d): %s",
            self.request.retries + 1,
            self.max_retries + 1,
            type(exc).__name__,
        )
        raise self.retry(exc=exc, countdown=10 * (2**self.request.retries))


async def _run_evolution_event(msg_data: dict) -> dict:
    msg = NormalizedEvolutionMessage.model_validate(msg_data)
    async with get_sessionmaker()() as session:
        svc = EvolutionMessageService(session)
        return await svc.process_message(msg)


@celery_app.task(bind=True, max_retries=3, name="evolution.process_event")
def process_evolution_event_task(self, msg_data: dict) -> dict:
    """Execute passive Evolution text/voice ingestion in the background worker."""
    try:
        return run_in_worker_loop(_run_evolution_event(msg_data))
    except Exception as exc:
        logger.warning(
            "Evolution Celery task failed (attempt %d/%d): %s",
            self.request.retries + 1,
            self.max_retries + 1,
            type(exc).__name__,
        )
        raise self.retry(exc=exc, countdown=10 * (2**self.request.retries))
