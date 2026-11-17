"""Official Meta WhatsApp Cloud API webhook endpoints (Phase 6)."""
import hmac
import json
import logging

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Query, Request, Response

from app.core.config import Settings, get_settings
from app.database.postgres import get_sessionmaker
from app.schemas.whatsapp import InboundWhatsAppEvent
from app.services.whatsapp_message_service import WhatsAppMessageService
from app.services.whatsapp_service import extract_inbound_events, verify_webhook_signature
from app.workers.ingestion_worker import process_whatsapp_event_task

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/webhooks/whatsapp", tags=["whatsapp"])


async def _fallback_process(event_data: dict) -> None:
    event = InboundWhatsAppEvent.model_validate(event_data)
    async with get_sessionmaker()() as session:
        await WhatsAppMessageService(session).process_event(event)


def enqueue_event(event: InboundWhatsAppEvent, background_tasks: BackgroundTasks) -> str:
    """Enqueue to durable Celery/Redis; fall back to FastAPI BackgroundTasks if broker is down."""
    payload = event.model_dump(mode="json")
    try:
        process_whatsapp_event_task.delay(payload)
        return "celery"
    except Exception:
        logger.warning("Celery broker unavailable; falling back to in-process background task")
        background_tasks.add_task(_fallback_process, payload)
        return "background_task"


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
    background_tasks: BackgroundTasks,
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
    backends = [enqueue_event(ev, background_tasks) for ev in events]
    return {"status": "accepted", "queued": len(events), "backends": backends}
