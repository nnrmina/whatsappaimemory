"""Authenticated Evolution API v2.3.7 webhook endpoint (passive AI memory)."""
import json
import logging

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Request

from app.core.config import Settings, get_settings
from app.database.postgres import get_sessionmaker
from app.schemas.evolution import NormalizedEvolutionMessage
from app.services.evolution_message_service import EvolutionMessageService
from app.services.evolution_service import (
    extract_evolution_messages,
    is_chat_allowed,
    verify_evolution_secret,
)
from app.workers.ingestion_worker import process_evolution_event_task

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/webhooks/evolution", tags=["evolution"])


async def _fallback_process(msg_data: dict) -> None:
    msg = NormalizedEvolutionMessage.model_validate(msg_data)
    async with get_sessionmaker()() as session:
        await EvolutionMessageService(session).process_message(msg)


def enqueue_evolution_message(
    msg: NormalizedEvolutionMessage, background_tasks: BackgroundTasks
) -> str:
    """Enqueue normalized Evolution event to Celery/Redis; fall back to BackgroundTasks."""
    payload = msg.model_dump(mode="json")
    try:
        process_evolution_event_task.delay(payload)
        return "celery"
    except Exception:
        logger.warning("Celery broker unavailable; falling back to in-process background task")
        background_tasks.add_task(_fallback_process, payload)
        return "background_task"


@router.post("")
async def receive_evolution_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    x_evolution_secret: str | None = Header(default=None, alias="X-Evolution-Secret"),
    authorization: str | None = Header(default=None, alias="Authorization"),
    settings: Settings = Depends(get_settings),
) -> dict:
    """Authenticate via shared secret, filter allowed chats, and enqueue immediately."""
    expected_secret = settings.evolution_webhook_secret.strip()
    if not expected_secret:
        raise HTTPException(503, "evolution_webhook_secret_not_configured")
    if not verify_evolution_secret(x_evolution_secret, authorization, expected_secret):
        raise HTTPException(401, "invalid_evolution_webhook_secret")

    try:
        payload = json.loads(await request.body())
    except ValueError as exc:
        raise HTTPException(400, "invalid_json") from exc

    messages = extract_evolution_messages(payload)
    allowed_list = settings.evolution_allowed_chat_list
    require_allow = settings.evolution_require_allowed_chats

    queued = 0
    unauthorized = 0
    backends: list[str] = []
    for msg in messages:
        if not is_chat_allowed(msg.chat_id, allowed_list, require_allow):
            unauthorized += 1
            continue
        backends.append(enqueue_evolution_message(msg, background_tasks))
        queued += 1

    return {
        "status": "accepted",
        "queued": queued,
        "ignored_unauthorized": unauthorized,
        "backends": backends,
    }
