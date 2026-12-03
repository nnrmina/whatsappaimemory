"""Evolution API v2.3.7 webhook parsing, secret verification, allowlist & read-only media client."""
import asyncio
import base64
import binascii
import hmac
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import httpx

from app.core.config import Settings, get_settings
from app.core.exceptions import AudioTooLargeError, EvolutionMediaError
from app.schemas.evolution import NormalizedEvolutionMessage
from app.services.evolution_identity import is_chat_allowed as is_chat_allowed

logger = logging.getLogger(__name__)


def verify_evolution_secret(
    x_evolution_secret: str | None,
    authorization: str | None,
    expected_secret: str,
) -> bool:
    """Verify Evolution shared webhook secret via X-Evolution-Secret or Bearer token."""
    if not expected_secret:
        return False
    provided = x_evolution_secret
    if not provided and authorization:
        parts = authorization.split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            provided = parts[1].strip()
    if not provided:
        return False
    return hmac.compare_digest(provided.strip().encode(), expected_secret.encode())


def _unwrap_message(msg: dict) -> dict:
    """Unwrap ephemeral/viewOnce wrappers if present."""
    for _ in range(8):
        for wrapper in ("ephemeralMessage", "viewOnceMessage", "viewOnceMessageV2",
                        "viewOnceMessageV2Extension"):
            container = msg.get(wrapper)
            if isinstance(container, dict) and isinstance(container.get("message"), dict):
                msg = container["message"]
                break
        else:
            return msg

    return {}


def extract_evolution_messages(payload: dict) -> list[NormalizedEvolutionMessage]:
    """Normalize Evolution API v2 MESSAGES_UPSERT payloads; ignore unsupported events/types."""
    raw_event = str(payload.get("event") or "").strip().lower().replace("_", ".")
    if raw_event != "messages.upsert":
        return []

    instance = payload.get("instance")
    if not isinstance(instance, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,59}", instance):
        return []
    data = payload.get("data")
    if isinstance(data, dict):
        items = [data]
    elif isinstance(data, list):
        items = [x for x in data if isinstance(x, dict)]
    else:
        return []

    results: list[NormalizedEvolutionMessage] = []
    for item in items:
        key = item.get("key")
        if not isinstance(key, dict):
            continue
        msg_id = key.get("id")
        chat_id = key.get("remoteJid")
        from_me = key.get("fromMe")
        if (not isinstance(msg_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", msg_id)
                or len(f"evo:{instance}:{msg_id}") > 128
                or not isinstance(chat_id, str) or not 0 < len(chat_id) <= 64
                or chat_id == "status@broadcast" or type(from_me) is not bool):
            continue

        item_participant = item.get("participant")
        participant = key.get("participant") or item_participant
        chat_id_alt = key.get("remoteJidAlt")
        participant_alt = key.get("participantAlt")
        if any(value is not None and (not isinstance(value, str) or not 0 < len(value) <= 64)
               for value in (participant, chat_id_alt, participant_alt, item_participant)):
            continue
        push_name = item.get("pushName")
        ts_raw = item.get("messageTimestamp")
        if not (type(ts_raw) is int or isinstance(ts_raw, str) and ts_raw.isascii() and ts_raw.isdecimal()):
            continue
        try:
            if int(ts_raw) <= 0:
                continue
            ts = datetime.fromtimestamp(int(ts_raw), tz=timezone.utc)
        except (ValueError, OverflowError, OSError):
            continue

        raw_message = item.get("message")
        if not isinstance(raw_message, dict):
            continue
        msg = _unwrap_message(raw_message)
        fields = dict(
            external_message_id=msg_id, instance=instance, chat_id=chat_id,
            chat_id_alt=chat_id_alt, from_me=from_me, direction="outbound" if from_me else "inbound",
            participant=participant, participant_alt=participant_alt,
            item_participant=item_participant,
            sender_name=push_name[:256] if isinstance(push_name, str) else None,
            message_timestamp=ts, raw_message_key=key,
        )
        if not msg:
            continue

        text_body = msg.get("conversation")
        if text_body is None and isinstance(msg.get("extendedTextMessage"), dict):
            text_body = msg["extendedTextMessage"].get("text")

        if isinstance(text_body, str) and text_body.strip():
            results.append(
                NormalizedEvolutionMessage(
                    **fields, message_type="text", text=text_body.strip(),
                )
            )
            continue

        audio_msg = msg.get("audioMessage")
        if isinstance(audio_msg, dict):
            is_ptt = bool(audio_msg.get("ptt", True))
            inline_b64 = msg.get("base64") or item.get("base64")
            results.append(
                NormalizedEvolutionMessage(
                    **fields, message_type="voice" if is_ptt else "audio",
                    media_base64=inline_b64 if isinstance(inline_b64, str) else None,
                    mime_type=audio_msg["mimetype"] if isinstance(audio_msg.get("mimetype"), str) else None,
                )
            )
    return results


def decode_voice_media(b64_data: str, max_audio_bytes: int) -> bytes:
    """Validate available bytes without contacting Evolution."""
    if "," in b64_data and b64_data.startswith("data:"):
        b64_data = b64_data.split(",", 1)[1]

    if len(b64_data) > 4 * ((max_audio_bytes + 2) // 3):
        raise AudioTooLargeError("evolution media exceeds max_audio_bytes")
    try:
        raw_bytes = base64.b64decode(b64_data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise EvolutionMediaError("invalid_base64_media") from exc

    if not raw_bytes:
        raise EvolutionMediaError("empty_media")
    if len(raw_bytes) > max_audio_bytes:
        raise AudioTooLargeError("evolution media exceeds max_audio_bytes")
    return raw_bytes


class EvolutionAPIClient:
    """Read-only Evolution API client for downloading voice media (never sends messages)."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._s = settings or get_settings()
        self._external_client = client
        self._base = self._s.evolution_api_url.rstrip("/")

    async def download_voice_media(
        self,
        *,
        instance: str,
        message_key: dict,
        dest_path: Path,
        inline_base64: str | None = None,
    ) -> Path:
        """Obtain voice bytes from inline payload or Evolution `getBase64FromMediaMessage`."""
        b64_data = inline_base64
        if not b64_data:
            if not self._s.evolution_api_key:
                raise EvolutionMediaError("evolution_api_key_missing")
            b64_data = await self._fetch_base64(instance, message_key)

        raw_bytes = decode_voice_media(b64_data, self._s.max_audio_bytes)
        dest_path.write_bytes(raw_bytes)
        return dest_path

    async def _fetch_base64(self, instance: str, message_key: dict) -> str:
        url = f"{self._base}/chat/getBase64FromMediaMessage/{instance}"
        headers = {"apikey": self._s.evolution_api_key}
        body = {"message": {"key": message_key}, "convertToMp4": False}

        max_attempts = 1 + self._s.evolution_max_retries
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                if self._external_client is not None:
                    resp = await self._external_client.post(
                        url, json=body, headers=headers, timeout=self._s.evolution_timeout_seconds
                    )
                else:
                    async with httpx.AsyncClient(timeout=self._s.evolution_timeout_seconds) as client:
                        resp = await client.post(url, json=body, headers=headers)
                resp.raise_for_status()
                b64 = (resp.json() or {}).get("base64")
                if not isinstance(b64, str) or not b64.strip():
                    raise EvolutionMediaError("missing_base64_in_response")
                return b64
            except EvolutionMediaError:
                raise
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                logger.warning(
                    "Evolution media fetch failed (attempt %d/%d, err=%s)",
                    attempt,
                    max_attempts,
                    type(exc).__name__,
                )
                if attempt < max_attempts:
                    await asyncio.sleep(0.5 * attempt)

        raise EvolutionMediaError(f"media_fetch_failed: {type(last_exc).__name__ if last_exc else 'unknown'}")
