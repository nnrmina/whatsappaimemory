"""WhatsApp incoming message orchestrator: identity mapping, idempotency, voice/text routing."""
import logging
import re
import tempfile
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AudioError,
    TranscriptionError,
    WhatsAppError,
    WhatsAppMediaError,
    WhatsAppSendError,
)
from app.database.models.memory import SourceMessage
from app.database.models.whatsapp import WebhookEvent, WhatsAppContact
from app.schemas.memory import MemoryIngestionRequest
from app.schemas.rag import ChatRequest
from app.schemas.transcription import TranscriptionStatus
from app.schemas.whatsapp import InboundWhatsAppEvent
from app.services.faster_whisper_adapter import FasterWhisperAdapter
from app.services.memory_ingestion_service import MemoryIngestionService
from app.services.memory_retrieval_service import MemoryRetrievalService
from app.services.query_understanding_service import QueryUnderstandingService
from app.services.rag_service import RAGService
from app.services.transcription_service import TranscriptionService
from app.services.whatsapp_service import WhatsAppCloudClient, format_rag_reply

logger = logging.getLogger(__name__)

_QUESTION_START_RE = re.compile(
    r"^(nə|kim|hansı|neçə|harada|niyə|necə|what|who|when|where|which|how|why|did|is|are|was|were|что|кто|когда|где|какой|какие|сколько|почему)\b",
    re.IGNORECASE,
)


def looks_like_question(text: str) -> bool:
    s = text.strip()
    return s.endswith("?") or bool(_QUESTION_START_RE.match(s))


class WhatsAppMessageService:
    """Connects Meta Cloud API events to Phase 2-5 services with strict tenant isolation."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        wa_client: WhatsAppCloudClient | None = None,
        transcription_service: TranscriptionService | None = None,
        ingestion_service: MemoryIngestionService | None = None,
        rag_service: RAGService | None = None,
        retrieval_service: MemoryRetrievalService | None = None,
        settings: Settings | None = None,
        unload_asr_after_use: bool = True,
    ) -> None:
        self._s = settings or get_settings()
        self._session = session
        self._wa = wa_client or WhatsAppCloudClient(self._s)
        self._asr_adapter = FasterWhisperAdapter(self._s) if transcription_service is None else None
        self._transcribe = transcription_service or TranscriptionService(self._asr_adapter, settings=self._s)
        self._ingest = ingestion_service or MemoryIngestionService(session, settings=self._s)
        self._rag = rag_service or RAGService(session, settings=self._s)
        self._retrieval = retrieval_service or MemoryRetrievalService(session, settings=self._s)
        self._qu = QueryUnderstandingService()
        self._unload_asr = unload_asr_after_use

    async def resolve_identity(self, event: InboundWhatsAppEvent) -> tuple[str, str]:
        """Map (phone_number_id, wa_id) to an authoritative (tenant_id, user_id)."""
        stmt = select(WhatsAppContact).where(
            WhatsAppContact.phone_number_id == event.phone_number_id,
            WhatsAppContact.wa_id == event.wa_id,
        )
        contact = (await self._session.execute(stmt)).scalar_one_or_none()
        if contact is not None:
            contact.last_inbound_at = event.message_timestamp
            if event.sender_name and not contact.display_name:
                contact.display_name = event.sender_name
            await self._session.flush()
            return contact.tenant_id, contact.user_id

        contact = WhatsAppContact(
            phone_number_id=event.phone_number_id,
            wa_id=event.wa_id,
            tenant_id=self._s.whatsapp_tenant_id,
            user_id=f"wa:{event.wa_id}",
            display_name=event.sender_name,
            last_inbound_at=event.message_timestamp,
        )
        self._session.add(contact)
        await self._session.flush()
        return contact.tenant_id, contact.user_id

    async def process_event(self, event: InboundWhatsAppEvent) -> dict:
        """Process one inbound WhatsApp message idempotently and send an appropriate reply."""
        # 1. Idempotency check by external WhatsApp message ID
        existing_evt = (
            await self._session.execute(
                select(WebhookEvent).where(
                    WebhookEvent.external_message_id == event.external_message_id
                )
            )
        ).scalar_one_or_none()
        if existing_evt is not None and existing_evt.status in ("completed", "processing"):
            return {"status": "duplicate", "external_message_id": event.external_message_id}

        if existing_evt is None:
            evt_row = WebhookEvent(
                external_message_id=event.external_message_id,
                phone_number_id=event.phone_number_id,
                wa_id=event.wa_id,
                message_type=event.message_type,
                status="processing",
            )
            self._session.add(evt_row)
            try:
                await self._session.commit()
            except IntegrityError:
                await self._session.rollback()
                return {"status": "duplicate", "external_message_id": event.external_message_id}
        else:
            evt_row = existing_evt
            evt_row.status = "processing"
            await self._session.commit()

        tenant_id, user_id = await self.resolve_identity(event)
        await self._session.commit()

        try:
            if event.message_type in ("audio", "voice"):
                reply_text, outcome = await self._handle_audio(tenant_id, user_id, event)
            else:
                reply_text, outcome = await self._handle_text(tenant_id, user_id, event)

            if reply_text:
                await self._safe_send(event.wa_id, reply_text, event.external_message_id)

            evt_row.status = "completed"
            evt_row.error_code = None
            await self._session.commit()
            return {"status": outcome, "external_message_id": event.external_message_id}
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
            logger.warning("WhatsApp event failed (code=%s)", error_code)
            raise

    async def _handle_audio(
        self, tenant_id: str, user_id: str, event: InboundWhatsAppEvent
    ) -> tuple[str | None, str]:
        if not event.media_id:
            return "⚠️ Səsli mesajın media identifikatoru tapılmadı.", "invalid_media"

        tmp_dir = Path(self._s.storage_temp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=tmp_dir, suffix=".ogg", delete=False) as tf:
            tmp_path = Path(tf.name)

        try:
            await self._wa.download_media(event.media_id, tmp_path)
            tr = await self._transcribe.transcribe_file(tmp_path)
        except (WhatsAppMediaError, AudioError, TranscriptionError) as exc:
            return f"⚠️ Səsli mesaj emal edilə bilmədi ({exc.code}).", f"audio_error:{exc.code}"
        finally:
            tmp_path.unlink(missing_ok=True)
            if self._unload_asr and self._asr_adapter is not None and self._asr_adapter.loaded:
                self._asr_adapter.unload()

        if tr.status == TranscriptionStatus.NO_SPEECH or not tr.transcript.strip():
            return "ℹ️ Səsli mesajda anlaşılan nitq aşkarlanmadı.", "no_speech"

        if looks_like_question(tr.transcript):
            chat_res = await self._rag.answer(
                tenant_id,
                user_id,
                ChatRequest(
                    question=tr.transcript,
                    conversation_id=f"wa:{event.wa_id}",
                    reference_date=event.message_timestamp.date(),
                ),
            )
            return format_rag_reply(chat_res, self._s.whatsapp_max_reply_chars), "rag_answered_voice"

        ing_res = await self._ingest.ingest(
            tenant_id,
            user_id,
            MemoryIngestionRequest(
                external_message_id=event.external_message_id,
                conversation_id=f"wa:{event.wa_id}",
                sender=event.sender_name or event.wa_id,
                message_type=event.message_type,
                message_timestamp=event.message_timestamp,
                language=tr.language,
                transcription=tr,
                source_metadata={"wa_id": event.wa_id, "media_id": event.media_id},
            ),
        )
        if not self._s.whatsapp_reply_on_ingest:
            return None, "ingested_voice"
        return (
            f"✅ Səsli mesaj yaddaşa yazıldı ({tr.language or 'auto'}): "
            f"{ing_res.facts_stored} fakt, {ing_res.action_items_stored} tapşırıq, {ing_res.decisions_stored} qərar.",
            "ingested_voice",
        )

    async def _handle_text(
        self, tenant_id: str, user_id: str, event: InboundWhatsAppEvent
    ) -> tuple[str | None, str]:
        text = (event.text or "").strip()
        if len(text) < 2:
            return "ℹ️ Zəhmət olmasa sualınızı və ya yadda saxlanılacaq məlumatı tam yazın.", "ambiguous"

        parsed = self._qu.parse(text, reference_date=event.message_timestamp.date())

        if parsed.action_kind == "deletion_request":
            return await self._handle_deletion(tenant_id, user_id, event.wa_id)

        if parsed.action_kind == "memory_query" and looks_like_question(text):
            chat_res = await self._rag.answer(
                tenant_id,
                user_id,
                ChatRequest(
                    question=text,
                    conversation_id=f"wa:{event.wa_id}",
                    reference_date=event.message_timestamp.date(),
                ),
            )
            return format_rag_reply(chat_res, self._s.whatsapp_max_reply_chars), "rag_answered"

        # New information or correction -> ingest into Phase 4 memory
        clean_text = re.sub(r"^(yaddaşa yaz|yadda saxla|save this|запомни|düzəliş|correction)\s*:\s*", "", text, flags=re.I)
        ing_res = await self._ingest.ingest(
            tenant_id,
            user_id,
            MemoryIngestionRequest(
                external_message_id=event.external_message_id,
                conversation_id=f"wa:{event.wa_id}",
                sender=event.sender_name or event.wa_id,
                message_type="text",
                text=clean_text or text,
                message_timestamp=event.message_timestamp,
                language=parsed.language,
                source_metadata={"wa_id": event.wa_id},
            ),
        )
        if not self._s.whatsapp_reply_on_ingest:
            return None, "ingested_text"
        return (
            f"✅ Yaddaşa yazıldı: {ing_res.facts_stored} fakt, "
            f"{ing_res.action_items_stored} tapşırıq, {ing_res.decisions_stored} qərar.",
            "ingested_text",
        )

    async def _handle_deletion(
        self, tenant_id: str, user_id: str, wa_id: str
    ) -> tuple[str, str]:
        stmt = (
            select(SourceMessage)
            .where(
                SourceMessage.tenant_id == tenant_id,
                SourceMessage.user_id == user_id,
                SourceMessage.conversation_id == f"wa:{wa_id}",
            )
            .order_by(SourceMessage.message_timestamp.desc())
            .limit(1)
        )
        last_msg = (await self._session.execute(stmt)).scalar_one_or_none()
        if last_msg is None:
            return "ℹ️ Silinəcək saxlanılmış mesaj tapılmadı.", "delete_not_found"
        res = await self._retrieval.delete_message_memory(tenant_id, user_id, last_msg.id)
        return (
            f"🗑️ Son mesajınız yaddaşdan tam silindi (Qdrant: {res.deleted_qdrant_points} vektor).",
            "deleted_last_message",
        )

    async def _safe_send(self, to_wa_id: str, text: str, reply_to_wamid: str) -> None:
        if not self._s.whatsapp_access_token or not self._s.whatsapp_phone_number_id:
            logger.info("Skipping WhatsApp outbound send (credentials not configured)")
            return
        try:
            await self._wa.send_text_message(to_wa_id, text, reply_to_message_id=reply_to_wamid)
        except WhatsAppSendError as exc:
            logger.warning("Outbound WhatsApp reply failed (%s)", exc.code)
