"""Official Meta WhatsApp Cloud API webhook endpoints (Phase 6)."""
import hmac
import asyncio
import json
import logging

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response

from app.core.config import Settings, get_settings
from app.schemas.whatsapp import InboundWhatsAppEvent
from app.services.whatsapp_service import extract_inbound_events, verify_webhook_signature
from app.services.webhook_dispatch import persist_inbound
from app.workers.ingestion_worker import publish_inbound

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/webhooks/whatsapp", tags=["whatsapp"])


async def enqueue_event(event: InboundWhatsAppEvent) -> str:
    """Acknowledge only after the normalized payload commits."""
    try:
        event_id = await persist_inbound(event)
    except Exception as exc:
        logger.warning("Inbound webhook was not persisted (%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail="message_queue_unavailable") from None
    if event_id is None:
        return "duplicate"
    return "celery" if await asyncio.to_thread(publish_inbound, event_id) else "postgresql"


@router.get("")
async def verify_webhook(
    hub_mode: str | None = Query(default=None, alias="hub.mode"),
    hub_verify_token: str | None = Query(default=None, alias="hub.verify_token"),
    hub_challenge: str | None = Query(default=None, alias="hub.challenge"),
    settings: Settings = Depends(get_settings),
) -> Response:
    """Meta Cloud API webhook verification handshake."""
    expected = settings.whatsapp_verify_token.strip()
    if not expected:
        raise HTTPException(503, "whatsapp_verify_token_not_configured")
    if (
        hub_mode == "subscribe"
        and hub_verify_token is not None
        and hub_challenge is not None
        and hmac.compare_digest(hub_verify_token, expected)
    ):
        return Response(content=hub_challenge, media_type="text/plain", status_code=200)
    raise HTTPException(403, "webhook_verification_failed")


@router.post("")
async def receive_webhook(
    request: Request,
    x_hub_signature_256: str | None = Header(default=None, alias="X-Hub-Signature-256"),
    settings: Settings = Depends(get_settings),
) -> dict:
    """Verify Meta HMAC signature, extract supported events, and enqueue immediately."""
    raw_body = await request.body()
    app_secret = settings.whatsapp_app_secret.strip()
    if app_secret:
        if not verify_webhook_signature(raw_body, x_hub_signature_256, app_secret):
            raise HTTPException(403, "invalid_webhook_signature")
    elif settings.app_env == "production":
        raise HTTPException(503, "whatsapp_app_secret_not_configured")

    try:
        payload = json.loads(raw_body)
    except ValueError as exc:
        raise HTTPException(400, "invalid_json") from exc

    events = extract_inbound_events(payload)
    backends = [await enqueue_event(ev) for ev in events]
    return {"status": "accepted", "queued": len(events), "backends": backends}
