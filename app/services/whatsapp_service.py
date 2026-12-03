"""Official Meta WhatsApp Cloud API client, signature verification & reply formatting."""
import asyncio
import hashlib
import hmac
import logging
from datetime import datetime, timezone
from pathlib import Path

import httpx

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AudioTooLargeError,
    WhatsAppMediaError,
    WhatsAppSendError,
)
from app.schemas.rag import ChatResponse
from app.schemas.whatsapp import InboundWhatsAppEvent

logger = logging.getLogger(__name__)


def verify_webhook_signature(
    raw_body: bytes, signature_header: str | None, app_secret: str
) -> bool:
    """Verify Meta `X-Hub-Signature-256: sha256=<hex>` in constant time."""
    if not app_secret:
        return False
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(
        app_secret.encode("utf-8"), raw_body, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, signature_header.strip())


def extract_inbound_events(payload: dict) -> list[InboundWhatsAppEvent]:
    """Extract supported text/audio/voice messages from a Meta Cloud API webhook payload."""
    events: list[InboundWhatsAppEvent] = []
    if payload.get("object") != "whatsapp_business_account":
        return events

    for entry in payload.get("entry") or []:
        for change in entry.get("changes") or []:
            if change.get("field") != "messages":
                continue
            value = change.get("value") or {}
            metadata = value.get("metadata") or {}
            phone_number_id = str(metadata.get("phone_number_id") or "").strip()
            if not phone_number_id:
                continue

            contacts_by_wa: dict[str, str | None] = {}
            for c in value.get("contacts") or []:
                wa = str(c.get("wa_id") or "").strip()
                prof = (c.get("profile") or {}).get("name")
                if wa:
                    contacts_by_wa[wa] = prof

            for msg in value.get("messages") or []:
                mtype = msg.get("type")
                if mtype not in ("text", "audio", "voice"):
                    continue
                wamid = str(msg.get("id") or "").strip()
                wa_from = str(msg.get("from") or "").strip()
                if not wamid or not wa_from:
                    continue

                ts_raw = msg.get("timestamp")
                try:
                    ts = datetime.fromtimestamp(int(ts_raw), tz=timezone.utc)
                except (TypeError, ValueError):
                    ts = datetime.now(timezone.utc)

                if mtype == "text":
                    body = ((msg.get("text") or {}).get("body") or "").strip()
                    if not body:
                        continue
                    events.append(
                        InboundWhatsAppEvent(
                            external_message_id=wamid,
                            phone_number_id=phone_number_id,
                            wa_id=wa_from,
                            sender_name=contacts_by_wa.get(wa_from),
                            message_type="text",
                            text=body,
                            message_timestamp=ts,
                        )
                    )
                else:
                    media = msg.get(mtype) or msg.get("audio") or {}
                    media_id = str(media.get("id") or "").strip()
                    if not media_id:
                        continue
                    events.append(
                        InboundWhatsAppEvent(
                            external_message_id=wamid,
                            phone_number_id=phone_number_id,
                            wa_id=wa_from,
                            sender_name=contacts_by_wa.get(wa_from),
                            message_type=mtype,
                            media_id=media_id,
                            mime_type=media.get("mime_type"),
                            message_timestamp=ts,
                        )
                    )
    return events


def format_rag_reply(res: ChatResponse, max_chars: int = 3800) -> str:
    """Format a Phase 5 ChatResponse with readable WhatsApp source citations."""
    parts = [res.answer.strip()]
    if res.citations and not res.abstained:
        header = {"az": "Mənbələr:", "en": "Sources:", "ru": "Источники:"}.get(
            res.answer_language, "Mənbələr:"
        )
        lines = [f"\n\n📚 {header}"]
        for cit in res.citations[:5]:
            snippet = " ".join(cit.evidence_text.split())
            if len(snippet) > 120:
                snippet = snippet[:117] + "..."
            lines.append(f"• {cit.whatsapp_label}: \"{snippet}\"")
        parts.append("\n".join(lines))
    full = "".join(parts)
    if len(full) > max_chars:
        full = full[: max_chars - 3] + "..."
    return full


class WhatsAppCloudClient:
    """Async client for Meta Graph WhatsApp Cloud API (media download & text replies)."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._s = settings or get_settings()
        self._external_client = client
        self._base = f"https://graph.facebook.com/{self._s.whatsapp_api_version}"

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._s.whatsapp_access_token}"}

    def _ensure_configured(self) -> None:
        if not self._s.whatsapp_access_token or not self._s.whatsapp_phone_number_id:
            raise WhatsAppSendError("whatsapp_credentials_missing")

    async def download_media(self, media_id: str, dest_path: Path) -> Path:
        """Fetch temporary media URL from Meta Graph API and stream-download safely."""
        if not self._s.whatsapp_access_token:
            raise WhatsAppMediaError("whatsapp_access_token_missing")

        meta_url = f"{self._base}/{media_id}"
        try:
            if self._external_client is not None:
                r1 = await self._external_client.get(
                    meta_url, headers=self._headers(), timeout=self._s.whatsapp_timeout_seconds
                )
                r1.raise_for_status()
                media_url = r1.json().get("url")
                if not media_url:
                    raise WhatsAppMediaError("missing_media_url")
                r2 = await self._external_client.get(
                    media_url, headers=self._headers(), timeout=self._s.whatsapp_timeout_seconds
                )
                r2.raise_for_status()
                data = r2.content
                if len(data) > self._s.max_audio_bytes:
                    raise AudioTooLargeError("downloaded media exceeds limit")
                dest_path.write_bytes(data)
                return dest_path

            async with httpx.AsyncClient(timeout=self._s.whatsapp_timeout_seconds) as client:
                r1 = await client.get(meta_url, headers=self._headers())
                r1.raise_for_status()
                media_url = r1.json().get("url")
                if not media_url:
                    raise WhatsAppMediaError("missing_media_url")

                size = 0
                async with client.stream("GET", media_url, headers=self._headers()) as r2:
                    r2.raise_for_status()
                    with dest_path.open("wb") as f:
                        async for chunk in r2.aiter_bytes(65536):
                            size += len(chunk)
                            if size > self._s.max_audio_bytes:
                                dest_path.unlink(missing_ok=True)
                                raise AudioTooLargeError("downloaded media exceeds limit")
                            f.write(chunk)
                return dest_path
        except AudioTooLargeError:
            raise
        except (httpx.HTTPError, ValueError) as exc:
            dest_path.unlink(missing_ok=True)
            raise WhatsAppMediaError(f"media_download_failed: {type(exc).__name__}") from exc

    async def send_text_message(
        self,
        to_wa_id: str,
        text: str,
        *,
        reply_to_message_id: str | None = None,
    ) -> dict:
        """Send a reply within the 24-hour customer service window with bounded retries."""
        if not self._s.whatsapp_outbound_enabled:
            raise WhatsAppSendError("whatsapp_outbound_disabled")
        self._ensure_configured()
        url = f"{self._base}/{self._s.whatsapp_phone_number_id}/messages"
        body: dict = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": to_wa_id,
            "type": "text",
            "text": {"preview_url": False, "body": text[: self._s.whatsapp_max_reply_chars]},
        }
        if reply_to_message_id:
            body["context"] = {"message_id": reply_to_message_id}

        max_attempts = 1 + self._s.whatsapp_max_retries
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                if self._external_client is not None:
                    resp = await self._external_client.post(
                        url, json=body, headers=self._headers(), timeout=self._s.whatsapp_timeout_seconds
                    )
                else:
                    async with httpx.AsyncClient(timeout=self._s.whatsapp_timeout_seconds) as client:
                        resp = await client.post(url, json=body, headers=self._headers())

                # A rate-limit response is a known rejection. A timeout or 5xx
                # can follow acceptance, so retrying it may duplicate a reply.
                if resp.status_code == 429 and attempt < max_attempts:
                    await asyncio.sleep(0.5 * attempt)
                    continue
                resp.raise_for_status()
                return resp.json()
            except httpx.HTTPError as exc:
                last_exc = exc
                logger.warning("WhatsApp send attempt %d/%d failed (%s)", attempt, max_attempts, type(exc).__name__)
                break

        raise WhatsAppSendError(f"send_failed: {type(last_exc).__name__ if last_exc else 'unknown'}")
