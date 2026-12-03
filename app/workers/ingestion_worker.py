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
import uuid
from collections.abc import Coroutine
from typing import Any

from celery.signals import worker_process_shutdown

from app.database.postgres import get_engine, get_sessionmaker
from app.database.repositories.memory_repository import MemoryRepository
from app.database.repositories.webhook_dispatch_repository import claim_dispatch, finish_dispatch, reserve_due_dispatches
from app.database.repositories.webhook_repository import WEBHOOK_MAX_ATTEMPTS
from app.database.qdrant import check_qdrant, get_qdrant
from app.schemas.evolution import NormalizedEvolutionMessage
from app.schemas.whatsapp import InboundWhatsAppEvent
from app.services.evolution_message_service import EvolutionMessageService
from app.services.memory_ingestion_service import MemoryIngestionService
from app.services.webhook_dispatch import persist_inbound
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


async def _run_dispatch(event_id: uuid.UUID) -> tuple[str, int, dict]:
    async with get_sessionmaker()() as session:
        delivery = await claim_dispatch(session, event_id)
        await session.commit()
        if delivery is None:
            return "not_claimed", 0, {"status": "duplicate"}
        claim, provider, payload = delivery
        error_code = None
        outcome: dict = {}
        try:
            if provider == "whatsapp":
                event = InboundWhatsAppEvent.model_validate(payload)
                outcome = await WhatsAppMessageService(session).process_event(event, claim=claim)
            elif provider == "evolution":
                msg = NormalizedEvolutionMessage.model_validate(payload)
                outcome = await EvolutionMessageService(session).process_message(msg, claim=claim)
            else:
                raise ValueError("invalid provider")
        except Exception as exc:
            await session.rollback()
            error_code = type(exc).__name__[:120]
        rejected = provider == "evolution" and outcome.get("status") == "rejected"
        if rejected:
            error_code = outcome["reason"]
        status = await finish_dispatch(session, claim, error_code, rejected=rejected)
        await session.commit()
        return status or "lease_lost", claim.attempt, outcome


def publish_inbound(event_id: uuid.UUID) -> bool:
    """Publish a pointer only. PostgreSQL retains the job if delivery fails."""
    try:
        process_durable_event_task.apply_async(args=[str(event_id)], retry=False)
    except Exception:
        logger.warning("Inbound dispatch deferred")
        return False
    return True


@celery_app.task(bind=True, max_retries=WEBHOOK_MAX_ATTEMPTS - 1, ignore_result=True,
                 name="webhook.process_durable_event")
def process_durable_event_task(self, event_id: str) -> str:
    """Process a durable claim and let PostgreSQL enforce the cross-delivery retry budget."""
    return _execute_claim(self, _run_dispatch(uuid.UUID(event_id)))["status"]


def _execute_claim(task, work: Coroutine[Any, Any, tuple[str, int, dict]]) -> dict:
    try:
        status, attempt, outcome = run_in_worker_loop(work)
    except Exception as exc:
        # An unavailable database cannot safely attribute this failure to an owner.
        logger.warning("Durable webhook processing unavailable (%s)", type(exc).__name__)
        status, attempt, outcome = "unavailable", task.request.retries + 1, {}
    if status in {"failed", "unavailable"} and task.request.retries < task.max_retries:
        raise task.retry(countdown=10 * 2 ** (attempt - 1) + 1)
    if status in {"exhausted", "failed", "unavailable"}:
        logger.warning("Webhook Celery execution ended (status=%s)", status)
        raise RuntimeError(f"webhook job {status}")
    return outcome if status == "completed" else {"status": status}


async def _bridge_dispatch(event: InboundWhatsAppEvent | NormalizedEvolutionMessage) -> tuple[str, int, dict]:
    event_id = await persist_inbound(event)
    if event_id is None:
        return "completed", 0, {"status": "duplicate"}
    return await _run_dispatch(event_id)


@celery_app.task(bind=True, max_retries=WEBHOOK_MAX_ATTEMPTS - 1, name="whatsapp.process_event", ignore_result=True)
def process_whatsapp_event_task(self, event_data: dict) -> dict:
    """Bridge already-published tasks from the previous deployment."""
    return _execute_claim(self, _bridge_dispatch(InboundWhatsAppEvent.model_validate(event_data)))


@celery_app.task(bind=True, max_retries=WEBHOOK_MAX_ATTEMPTS - 1, name="evolution.process_event", ignore_result=True)
def process_evolution_event_task(self, msg_data: dict) -> dict:
    """Bridge already-published tasks from the previous deployment."""
    return _execute_claim(self, _bridge_dispatch(NormalizedEvolutionMessage.model_validate(msg_data)))


async def _reserve_webhook_dispatches() -> list[uuid.UUID]:
    async with get_sessionmaker()() as session:
        event_ids = await reserve_due_dispatches(session)
        await session.commit()
    return event_ids


@celery_app.task(name="webhook.recover_queued", ignore_result=True)
def recover_queued_webhooks() -> int:
    """Republish lost queued tasks and reclaim expired processing via normal delivery."""
    event_ids = run_in_worker_loop(_reserve_webhook_dispatches())
    return sum(publish_inbound(event_id) for event_id in event_ids)


async def _recover_vectors() -> int:
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as session:
        scopes = await MemoryRepository(session).get_pending_vector_scopes(limit=10)
    if not scopes or not await check_qdrant():
        return 0
    recovered = 0
    for tenant_id, user_id in scopes:
        async with sessionmaker() as session:
            result = await MemoryIngestionService(session).retry_pending_outbox(tenant_id, user_id, limit=25)
            recovered += result.synced
    return recovered


@celery_app.task(name="memory.recover_vectors", ignore_result=True)
def recover_pending_vectors() -> int:
    """Retry vector outbox work even when the user makes no retrieval requests."""
    return run_in_worker_loop(_recover_vectors())
