"""Passive memory ingestion orchestrator for Evolution API events (never replies/modifies chats)."""
import hashlib
import logging
import tempfile
from pathlib import Path
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.exceptions import AudioError, EvolutionMediaError, TranscriptionError
from app.database.repositories.evolution_contact_repository import (
    EvolutionContactConflict, resolve_evolution_contact,
)
from app.database.repositories.webhook_repository import WebhookClaim, LeaseLost, claim_webhook, finish_webhook, reject_busy_event
from app.schemas.evolution import NormalizedEvolutionMessage
from app.schemas.memory import MemoryIngestionRequest
from app.schemas.transcription import TranscriptionStatus
from app.services.evolution_identity import EvolutionIdentityRejected, is_chat_allowed, resolve_evolution_route
from app.services.evolution_service import EvolutionAPIClient, decode_voice_media
from app.services.faster_whisper_adapter import FasterWhisperAdapter
from app.services.historical_identity import HistoricalIngestion
from app.services.memory_ingestion_service import MemoryIngestionService
from app.services.transcription_service import TranscriptionService
from app.services.webhook_lease import WebhookLease

logger = logging.getLogger(__name__)


class EvolutionMessageService:
    """Ingests authorized Evolution API text/voice messages passively into PostgreSQL & Qdrant."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        evo_client: EvolutionAPIClient | None = None,
        transcription_service: TranscriptionService | None = None,
        ingestion_service: MemoryIngestionService | None = None,
        settings: Settings | None = None,
        unload_asr_after_use: bool = True,
    ) -> None:
        self._s = settings or get_settings()
        self._session = session
        self._evo = evo_client or EvolutionAPIClient(self._s)
        self._asr_adapter = FasterWhisperAdapter(self._s) if transcription_service is None else None
        self._transcribe = transcription_service or TranscriptionService(self._asr_adapter, settings=self._s)
        self._ingest = ingestion_service or MemoryIngestionService(session, settings=self._s)
        self._unload_asr = unload_asr_after_use

    async def process_message(
        self, msg: NormalizedEvolutionMessage, *, claim: WebhookClaim | None = None,
        historical: HistoricalIngestion | None = None,
    ) -> dict:
        """Process one Evolution message idempotently and passively (no outbound WhatsApp actions)."""
        route = None
        if historical is None:
            try:
                route = resolve_evolution_route(msg, self._s)
            except EvolutionIdentityRejected as exc:
                return {"status": "rejected", "reason": str(exc)}
        elif not is_chat_allowed(
            msg.chat_id, self._s.evolution_allowed_chat_list, self._s.evolution_require_allowed_chats,
        ):
            return {"status": "unauthorized_chat", "external_message_id": msg.external_message_id}

        scoped_ext_id = f"evo:{msg.instance}:{msg.external_message_id}"
        if historical is not None and claim is None:
            raise ValueError("historical_ingestion_requires_claim")
        owns_claim = claim is None
        if owns_claim:
            claim = await claim_webhook(self._session, external_message_id=scoped_ext_id,
                                        phone_number_id=f"evo:{msg.instance}", wa_id=msg.chat_id,
                                        message_type=msg.message_type)
            await self._session.commit()
            if claim is None:
                await reject_busy_event(self._session, scoped_ext_id)
                return {"status": "duplicate", "external_message_id": msg.external_message_id}

        metadata = {
            "provider": "evolution",
            "instance": msg.instance,
            "chat_id": msg.chat_id,
            "direction": msg.direction,
            "from_me": msg.from_me,
            "participant": msg.participant,
        }

        if historical is not None:
            tenant_id, user_id = historical.tenant_id, historical.user_id
            identity = historical.identity
            sender_label = identity.sender_jid or "unresolved_sender"
            metadata.update(
                historical_import=True, provider_message_id=msg.external_message_id,
                provider_fingerprint=historical.fingerprint, sender_jid=identity.sender_jid,
                historical_batch_id=str(historical.batch_id),
                unresolved_sender_id=identity.unresolved_sender,
            )
            conversation_id = identity.conversation_id

        try:
            async with WebhookLease(self._session.bind, claim) as lease:
                if route is not None:
                    scope = await resolve_evolution_contact(
                        self._session, phone_key=f"evo:{msg.instance}", canonical_jid=route.conversation_id,
                        equivalent_jids=route.contact_jids, default_tenant=f"{self._s.evolution_tenant_id}:{msg.instance}",
                        inbound_at=None if msg.from_me else msg.message_timestamp,
                        display_name=None if route.conversation_id.endswith("@g.us") else msg.sender_name,
                    )
                    await self._session.commit()
                    tenant_id, user_id, conversation_id = scope.tenant_id, scope.user_id, scope.conversation_id
                    sender_label = route.sender_jid or (f"me:{msg.instance}" if msg.from_me else "unresolved_sender")
                    metadata.update(
                        provider_message_id=msg.external_message_id, canonical_chat_id=route.conversation_id,
                        sender_jid=route.sender_jid, unresolved_sender_id=route.unresolved_sender,
                    )
                if msg.message_type in ("audio", "voice"):
                    outcome = await self._ingest_voice(tenant_id, user_id, msg, scoped_ext_id, sender_label, metadata, claim,
                                                       conversation_id=conversation_id)
                else:
                    outcome = await self._ingest_text(tenant_id, user_id, msg, scoped_ext_id, sender_label, metadata, claim,
                                                       conversation_id=conversation_id)
                lease.ensure_active()
            if owns_claim:
                if not await finish_webhook(self._session, claim, "completed"):
                    raise LeaseLost("webhook finalization rejected")
                await self._session.commit()
            return {"status": outcome, "external_message_id": msg.external_message_id, "direction": msg.direction}
        except EvolutionContactConflict as exc:
            await self._session.rollback()
            if owns_claim:
                if not await finish_webhook(self._session, claim, "rejected", str(exc)):
                    raise LeaseLost("webhook rejection finalization failed") from None
                await self._session.commit()
            return {"status": "rejected", "reason": str(exc)}
        except Exception as exc:
            if not owns_claim:
                raise
            error_code = str(getattr(exc, "code", type(exc).__name__))[:120]
            try:
                await self._session.rollback()
                await finish_webhook(self._session, claim, "failed", error_code)
                await self._session.commit()
            except Exception:
                logger.warning("Webhook failure-state recovery failed")
                await self._session.rollback()
            logger.warning("Evolution event failed (code=%s)", error_code)
            raise

    async def retry_vectors(self, tenant_id: str, user_id: str, source_id: UUID) -> None:
        """Recover vectors for an already committed source through the normal outbox."""
        await self._ingest.retry_pending_outbox(tenant_id, user_id, limit=None, message_id=source_id)

    async def _ingest_text(
        self,
        tenant_id: str,
        user_id: str,
        msg: NormalizedEvolutionMessage,
        scoped_ext_id: str,
        sender_label: str,
        metadata: dict,
        claim: WebhookClaim,
        *, conversation_id: str,
    ) -> str:
        await self._ingest.ingest(
            tenant_id,
            user_id,
            MemoryIngestionRequest(
                external_message_id=scoped_ext_id,
                conversation_id=conversation_id,
                sender=sender_label,
                message_type="text",
                text=msg.text,
                message_timestamp=msg.message_timestamp,
                source_metadata=metadata,
            ), webhook_claim=claim,
        )
        return "ingested_text"

    async def _ingest_voice(
        self,
        tenant_id: str,
        user_id: str,
        msg: NormalizedEvolutionMessage,
        scoped_ext_id: str,
        sender_label: str,
        metadata: dict,
        claim: WebhookClaim,
        *, conversation_id: str,
    ) -> str:
        tmp_dir = Path(self._s.storage_temp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=tmp_dir, suffix=".ogg", delete=False) as tf:
            tmp_path = Path(tf.name)

        try:
            if metadata.get("historical_import"):
                if not msg.media_base64:
                    raise EvolutionMediaError("historical_audio_unavailable")
                audio_bytes = decode_voice_media(msg.media_base64, self._s.max_audio_bytes)
                tmp_path.write_bytes(audio_bytes)
                metadata["audio_sha256"] = hashlib.sha256(audio_bytes).hexdigest()
            else:
                await self._evo.download_voice_media(
                    instance=msg.instance,
                    message_key=msg.raw_message_key,
                    dest_path=tmp_path,
                    inline_base64=msg.media_base64,
                )
            tr = await self._transcribe.transcribe_file(tmp_path)
        except (EvolutionMediaError, TranscriptionError):
            raise
        except AudioError as exc:
            if metadata.get("historical_import"):
                raise
            logger.warning("Evolution voice processing skipped (%s)", exc.code)
            return f"voice_error:{exc.code}"
        finally:
            tmp_path.unlink(missing_ok=True)
            if self._unload_asr and self._asr_adapter is not None and self._asr_adapter.loaded:
                self._asr_adapter.unload()

        if tr.status == TranscriptionStatus.NO_SPEECH or not tr.transcript.strip():
            return "no_speech"

        if metadata.get("historical_import"):
            metadata["media_status"] = "processed"

        await self._ingest.ingest(
            tenant_id,
            user_id,
            MemoryIngestionRequest(
                external_message_id=scoped_ext_id,
                conversation_id=conversation_id,
                sender=sender_label,
                message_type=msg.message_type,
                message_timestamp=msg.message_timestamp,
                language=tr.language,
                transcription=tr,
                source_metadata=metadata,
            ), webhook_claim=claim,
        )
        return "ingested_voice"
