"""Authenticated Evolution API v2.3.7 webhook endpoint (passive AI memory)."""
import asyncio
import json
import logging

from fastapi import APIRouter, Depends, Header, HTTPException, Request

from app.core.config import Settings, get_settings
from app.schemas.evolution import NormalizedEvolutionMessage
from app.services.evolution_identity import EvolutionIdentityRejected, resolve_evolution_route
from app.services.evolution_service import (
    extract_evolution_messages,
    verify_evolution_secret,
)
from app.services.webhook_dispatch import persist_inbound
from app.workers.ingestion_worker import publish_inbound

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/webhooks/evolution", tags=["evolution"])


async def enqueue_evolution_message(msg: NormalizedEvolutionMessage) -> str:
    """Acknowledge only after the normalized payload commits."""
    try:
        event_id = await persist_inbound(msg)
    except Exception as exc:
        logger.warning("Inbound webhook was not persisted (%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail="message_queue_unavailable") from None
    if event_id is None:
        return "duplicate"
    return "celery" if await asyncio.to_thread(publish_inbound, event_id) else "postgresql"


@router.post("")
async def receive_evolution_webhook(
    request: Request,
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

    if not isinstance(payload, dict):
        raise HTTPException(400, "invalid_json_object")
    messages = extract_evolution_messages(payload)

    queued = 0
    unauthorized = 0
    backends: list[str] = []
    for msg in messages:
        try:
            resolve_evolution_route(msg, settings)
        except EvolutionIdentityRejected:
            unauthorized += 1
            continue
        backend = await enqueue_evolution_message(msg)
        backends.append(backend)
        queued += backend != "duplicate"

    return {
        "status": "accepted",
        "queued": queued,
        "duplicates": backends.count("duplicate"),
        "ignored_unauthorized": unauthorized,
        "backends": backends,
    }
