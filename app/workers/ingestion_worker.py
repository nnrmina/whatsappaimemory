"""Durable Celery worker task for processing inbound WhatsApp messages."""
import asyncio
import logging

from app.database.postgres import get_sessionmaker
from app.schemas.evolution import NormalizedEvolutionMessage
from app.schemas.whatsapp import InboundWhatsAppEvent
from app.services.evolution_message_service import EvolutionMessageService
from app.services.whatsapp_message_service import WhatsAppMessageService
from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)


async def _run_event(event_data: dict) -> dict:
    event = InboundWhatsAppEvent.model_validate(event_data)
    async with get_sessionmaker()() as session:
        svc = WhatsAppMessageService(session)
        return await svc.process_event(event)


@celery_app.task(bind=True, max_retries=3, name="whatsapp.process_event")
def process_whatsapp_event_task(self, event_data: dict) -> dict:
    """Execute voice/text ingestion or RAG query in the background worker."""
    try:
        return asyncio.run(_run_event(event_data))
    except Exception as exc:
        logger.warning("Celery task failed (attempt %d/%d): %s", self.request.retries + 1, self.max_retries + 1, type(exc).__name__)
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
        return asyncio.run(_run_evolution_event(msg_data))
    except Exception as exc:
        logger.warning(
            "Evolution Celery task failed (attempt %d/%d): %s",
            self.request.retries + 1,
            self.max_retries + 1,
            type(exc).__name__,
        )
        raise self.retry(exc=exc, countdown=10 * (2**self.request.retries))
