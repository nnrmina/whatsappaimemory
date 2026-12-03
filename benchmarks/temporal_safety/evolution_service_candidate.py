"""Passive memory ingestion orchestrator for Evolution API events (never replies/modifies chats)."""
import logging
import tempfile
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.exceptions import AudioError, EvolutionMediaError, TranscriptionError
from app.database.models.whatsapp import WebhookEvent, WhatsAppContact
from app.schemas.evolution import NormalizedEvolutionMessage
from app.schemas.memory import MemoryIngestionRequest
from app.schemas.transcription import TranscriptionStatus
from app.services.evolution_service import EvolutionAPIClient, is_chat_allowed
from app.services.faster_whisper_adapter import FasterWhisperAdapter
from app.services.memory_ingestion_service import MemoryIngestionService
from app.services.transcription_service import TranscriptionService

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

    async def resolve_identity(self, msg: NormalizedEvolutionMessage) -> tuple[str, str]:
        """Map (instance, chat_id) to an isolated (tenant_id, user_id)."""
        phone_key = f"evo:{msg.instance}"
        wa_key = msg.chat_id
        stmt = select(WhatsAppContact).where(
            WhatsAppContact.phone_number_id == phone_key,
            WhatsAppContact.wa_id == wa_key,
        )
        contact = (await self._session.execute(stmt)).scalar_one_or_none()
        if contact is not None:
            contact.last_inbound_at = msg.message_timestamp
            if msg.sender_name and not contact.display_name and not msg.from_me:
                contact.display_name = msg.sender_name
            await self._session.flush()
            return contact.tenant_id, contact.user_id

        tenant_id = f"{self._s.evolution_tenant_id}:{msg.instance}"
        user_id = f"wa:{msg.chat_id.split('@', 1)[0]}"
        contact = WhatsAppContact(
            phone_number_id=phone_key,
            wa_id=wa_key,
            tenant_id=tenant_id,
            user_id=user_id,
            display_name=None if msg.from_me else msg.sender_name,
            last_inbound_at=msg.message_timestamp,
        )
        self._session.add(contact)
        await self._session.flush()
        return contact.tenant_id, contact.user_id

    async def process_message(self, msg: NormalizedEvolutionMessage) -> dict:
        """Process one Evolution message idempotently and passively (no outbound WhatsApp actions)."""
        if not is_chat_allowed(
            msg.chat_id,
            self._s.evolution_allowed_chat_list,
            self._s.evolution_require_allowed_chats,
        ):
            return {"status": "unauthorized_chat", "external_message_id": msg.external_message_id}

        scoped_ext_id = f"evo:{msg.instance}:{msg.external_message_id}"
        existing_evt = (
            await self._session.execute(
                select(WebhookEvent).where(WebhookEvent.external_message_id == scoped_ext_id)
            )
        ).scalar_one_or_none()
        if existing_evt is not None and existing_evt.status in ("completed", "processing"):
            return {"status": "duplicate", "external_message_id": msg.external_message_id}

        if existing_evt is None:
            evt_row = WebhookEvent(
                external_message_id=scoped_ext_id,
                phone_number_id=f"evo:{msg.instance}",
                wa_id=msg.chat_id,
                message_type=msg.message_type,
                status="processing",
            )
            self._session.add(evt_row)
            try:
                await self._session.commit()
            except IntegrityError:
                await self._session.rollback()
                return {"status": "duplicate", "external_message_id": msg.external_message_id}
        else:
            evt_row = existing_evt
            evt_row.status = "processing"
            await self._session.commit()

        tenant_id, user_id = await self.resolve_identity(msg)
        await self._session.commit()

        sender_label = (
            f"me:{msg.instance}"
            if msg.from_me
            else (msg.sender_name or msg.participant or msg.chat_id.split("@", 1)[0])
        )
        metadata = {
            "provider": "evolution",
            "instance": msg.instance,
            "chat_id": msg.chat_id,
            "direction": msg.direction,
            "from_me": msg.from_me,
            "participant": msg.participant,
        }

        try:
            if msg.message_type in ("audio", "voice"):
                outcome = await self._ingest_voice(tenant_id, user_id, msg, scoped_ext_id, sender_label, metadata)
            else:
                outcome = await self._ingest_text(tenant_id, user_id, msg, scoped_ext_id, sender_label, metadata)

            evt_row.status = "completed"
            evt_row.error_code = None
            await self._session.commit()
            return {"status": outcome, "external_message_id": msg.external_message_id, "direction": msg.direction}
        except Exception as exc:
            # Capture ORM values before rollback expires session state.
            event_id = evt_row.id
            error_code = str(
                getattr(exc, "code", type(exc).__name__)
            )[:120]

            try:
                await self._session.rollback()

                recovered_evt = await self._session.get(
                    WebhookEvent, event_id
                )

                if recovered_evt is not None:
                    recovered_evt.status = "failed"
                    recovered_evt.error_code = error_code
                    await self._session.commit()

            except Exception:
                logger.exception(
                    "Webhook failure-state recovery failed"
                )
                await self._session.rollback()
            logger.warning("Evolution event failed (code=%s)", error_code)
            raise

    async def _ingest_text(
        self,
        tenant_id: str,
        user_id: str,
        msg: NormalizedEvolutionMessage,
        scoped_ext_id: str,
        sender_label: str,
        metadata: dict,
    ) -> str:
        await self._ingest.ingest(
            tenant_id,
            user_id,
            MemoryIngestionRequest(
                external_message_id=scoped_ext_id,
                conversation_id=msg.chat_id,
                sender=sender_label,
                message_type="text",
                text=msg.text,
                message_timestamp=msg.message_timestamp,
                source_metadata=metadata,
            ),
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
    ) -> str:
        tmp_dir = Path(self._s.storage_temp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=tmp_dir, suffix=".ogg", delete=False) as tf:
            tmp_path = Path(tf.name)

        try:
            await self._evo.download_voice_media(
                instance=msg.instance,
                message_key=msg.raw_message_key,
                dest_path=tmp_path,
                inline_base64=msg.media_base64,
            )
            tr = await self._transcribe.transcribe_file(tmp_path)
        except (EvolutionMediaError, AudioError, TranscriptionError) as exc:
            logger.warning("Evolution voice processing skipped (%s)", exc.code)
            return f"voice_error:{exc.code}"
        finally:
            tmp_path.unlink(missing_ok=True)
            if self._unload_asr and self._asr_adapter is not None and self._asr_adapter.loaded:
                self._asr_adapter.unload()

        if tr.status == TranscriptionStatus.NO_SPEECH or not tr.transcript.strip():
            return "no_speech"

        await self._ingest.ingest(
            tenant_id,
            user_id,
            MemoryIngestionRequest(
                external_message_id=scoped_ext_id,
                conversation_id=msg.chat_id,
                sender=sender_label,
                message_type=msg.message_type,
                message_timestamp=msg.message_timestamp,
                language=tr.language,
                transcription=tr,
                source_metadata=metadata,
            ),
        )
        return "ingested_voice"
