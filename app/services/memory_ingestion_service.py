"""Memory ingestion service: Phase 3 extraction -> PostgreSQL -> BGE-M3 -> Qdrant outbox sync."""
import hashlib
import logging
import uuid
from datetime import datetime, timezone

from qdrant_client.models import PointStruct
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.exceptions import AudioError, EmbeddingError, EvolutionMediaError, VectorStoreError
from app.database.models.memory import SourceMessage, VectorOutbox
from app.database.repositories.memory_repository import MemoryRepository
from app.database.repositories.qdrant_repository import QdrantMemoryRepository
from app.database.repositories.webhook_repository import (
    HistoricalWebhookConflict, WebhookClaim, get_memory_source, lock_for_memory_write, record_memory_source,
)
from app.schemas.analysis import AnalysisInput
from app.schemas.evolution import NormalizedEvolutionMessage
from app.schemas.memory import (
    MemoryIngestionRequest,
    MemoryIngestionResult,
    OutboxRetryResponse,
)
from app.services.analysis_service import AnalysisService
from app.services.embedding_service import EmbeddingService
from app.services.evolution_identity import EvolutionIdentityRejected, resolve_evolution_route
from app.services.evolution_service import decode_voice_media

logger = logging.getLogger(__name__)


class MemoryIngestionService:
    """Orchestrates idempotent, recoverable persistence across PostgreSQL and Qdrant."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        analysis_service: AnalysisService | None = None,
        embedding_service: EmbeddingService | None = None,
        qdrant_repo: QdrantMemoryRepository | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._s = settings or get_settings()
        self._session = session
        self._repo = MemoryRepository(session)
        self._analysis = analysis_service or AnalysisService(settings=self._s)
        self._embed = embedding_service or EmbeddingService(settings=self._s)
        self._qdrant = qdrant_repo or QdrantMemoryRepository(settings=self._s)

    async def ingest(
        self, tenant_id: str, user_id: str, req: MemoryIngestionRequest,
        *, webhook_claim: WebhookClaim | None = None,
    ) -> MemoryIngestionResult:
        existing = await self._repo.get_source_by_external_id(
            tenant_id, user_id, req.external_message_id
        )
        if webhook_claim is not None and not req.reprocess:
            previous_id = await get_memory_source(self._session, webhook_claim)
            if previous_id is not None and (existing is None or existing.id != previous_id):
                return MemoryIngestionResult(
                    source_message_id=previous_id, external_message_id=req.external_message_id,
                    status="deleted", deduplicated=True,
                )
        if existing is not None and not req.reprocess:
            if webhook_claim is not None:
                await lock_for_memory_write(self._session, webhook_claim)
                await record_memory_source(self._session, webhook_claim, existing.id)
                await self._session.commit()
            return self._duplicate(existing)
        if req.reprocess and existing is None:
            raise ValueError("source message is unavailable for reprocessing")

        if req.reprocess:
            orig_text, trans_text = existing.original_text, existing.transcription_text
            sent_at, language = existing.message_timestamp, existing.original_language
        else:
            orig_text, trans_text = self._resolve_texts(req)
            sent_at, language = req.message_timestamp, req.language
        effective_text = trans_text or orig_text
        if not effective_text or not effective_text.strip():
            raise ValueError("either text, transcription.transcript, or analysis must be provided")

        if req.analysis is not None:
            analysis = req.analysis
        elif req.transcription is not None and not req.reprocess:
            analysis = await self._analysis.analyze_transcription(
                req.transcription,
                message_id=req.external_message_id,
                sent_at=sent_at.date(),
                think=req.think,
            )
        else:
            analysis = await self._analysis.analyze(
                AnalysisInput(
                    message_id=req.external_message_id,
                    text=effective_text,
                    sent_at=sent_at.date(),
                    language=language,
                    think=req.think,
                )
            )

        if webhook_claim is not None:
            # This row lock remains held through the following memory commit.
            staged = await lock_for_memory_write(self._session, webhook_claim)
            if staged is not None and req.source_metadata.get("historical_import"):
                incoming = NormalizedEvolutionMessage.model_validate(staged)
                metadata = req.source_metadata
                try:
                    route = resolve_evolution_route(incoming, self._s)
                except EvolutionIdentityRejected as exc:
                    raise HistoricalWebhookConflict() from exc
                if (
                    route.conversation_id != req.conversation_id
                    or incoming.direction != metadata["direction"]
                    or route.sender_jid != metadata["sender_jid"]
                    or route.unresolved_sender != metadata["unresolved_sender_id"]
                    or incoming.message_timestamp != req.message_timestamp
                    or incoming.message_type != req.message_type
                    or (req.text is not None and incoming.text != req.text.strip())
                ):
                    raise HistoricalWebhookConflict()
                if incoming.media_base64 and metadata.get("audio_sha256"):
                    try:
                        audio_bytes = decode_voice_media(incoming.media_base64, self._s.max_audio_bytes)
                    except (EvolutionMediaError, AudioError) as exc:
                        raise HistoricalWebhookConflict() from exc
                    if hashlib.sha256(audio_bytes).hexdigest() != metadata["audio_sha256"]:
                        raise HistoricalWebhookConflict()
        msg, counts, _ = await self._repo.persist_extraction(
            tenant_id=tenant_id,
            user_id=user_id,
            req=req,
            analysis=analysis,
            original_text=orig_text,
            transcription_text=trans_text,
            existing_msg=existing,
        )
        if webhook_claim is not None:
            await record_memory_source(self._session, webhook_claim, msg.id)
        await self._session.commit()

        if not counts:
            return self._duplicate(msg)
        sync = await self.retry_pending_outbox(tenant_id, user_id, limit=None, message_id=msg.id)

        return MemoryIngestionResult(
            source_message_id=msg.id,
            external_message_id=msg.external_message_id,
            status=msg.processing_status,
            deduplicated=False,
            entities_stored=counts["entities"],
            action_items_stored=counts["action_items"],
            decisions_stored=counts["decisions"],
            facts_stored=counts["facts"],
            facts_superseded=counts["facts_superseded"],
            proposals_commitments_stored=counts["proposals_commitments"],
            relationships_stored=counts["relationships"],
            outbox_total=sync.processed,
            outbox_synced=sync.synced,
            outbox_pending=sync.failed,
            warnings=list(analysis.warnings),
        )

    @staticmethod
    def _duplicate(msg: SourceMessage) -> MemoryIngestionResult:
        return MemoryIngestionResult(
            source_message_id=msg.id, external_message_id=msg.external_message_id,
            status=msg.processing_status, deduplicated=True, warnings=["duplicate_external_message_id"],
        )

    async def retry_pending_outbox(
        self, tenant_id: str, user_id: str, limit: int | None = 100,
        *, message_id: uuid.UUID | None = None,
    ) -> OutboxRetryResponse:
        # Read after acquiring the same lock used by deletion/reprocessing. In
        # particular, never send an upsert batch carried over from an earlier commit.
        await self._repo.lock_scope(tenant_id, user_id)
        items = await self._repo.get_pending_outbox(
            tenant_id, user_id, limit=limit, source_message_id=message_id,
        )
        by_msg: dict[uuid.UUID, list[VectorOutbox]] = {}
        if message_id is not None:
            by_msg[message_id] = []
        for ob in items:
            by_msg.setdefault(ob.source_message_id, []).append(ob)

        total_synced = 0
        total_failed = 0
        for msg_id, msg_items in by_msg.items():
            msg = await self._repo.get_source_by_id(tenant_id, user_id, msg_id)
            for operation in ("delete_message", "delete", "upsert"):
                batch = [ob for ob in msg_items if ob.operation == operation]
                if batch:
                    synced, failed = await self._sync_outbox_items(msg, batch)
                    total_synced += synced
                    total_failed += failed
            unknown = [ob for ob in msg_items if ob.operation not in {"delete_message", "delete", "upsert"}]
            if unknown:
                _, failed = await self._sync_outbox_items(msg, unknown)
                total_failed += failed
            if msg is not None:
                await self._session.flush()
                pending = await self._repo.has_pending_outbox(tenant_id, user_id, msg_id)
                msg.processing_status = "partial_qdrant_pending" if pending else "completed"
        await self._session.commit()
        return OutboxRetryResponse(processed=len(items), synced=total_synced, failed=total_failed)

    async def _sync_outbox_items(
        self, msg: SourceMessage | None, items: list[VectorOutbox]
    ) -> tuple[int, int]:
        if not items:
            return 0, 0
        first = items[0]
        try:
            if first.operation == "delete_message":
                count = await self._qdrant.delete_by_message(
                    first.tenant_id, first.user_id, first.source_message_id,
                )
                first.payload = {"point_count": count}
            elif first.operation == "delete":
                await self._qdrant.delete_by_point_ids(
                    first.tenant_id, first.user_id, first.source_message_id,
                    [str(ob.point_id) for ob in items],
                )
            elif first.operation == "upsert":
                if msg is None:
                    raise VectorStoreError("upsert source is unavailable")
                await self._qdrant.ensure_collection()
                vectors = await self._embed.embed_many([ob.text_to_embed for ob in items])
                if len(vectors) != len(items):
                    raise EmbeddingError("embedding count does not match outbox batch")
                await self._qdrant.upsert_points([
                    PointStruct(id=str(ob.point_id), vector=vec, payload=ob.payload)
                    for ob, vec in zip(items, vectors)
                ])
            else:
                raise VectorStoreError("unsupported outbox operation")
        except (EmbeddingError, VectorStoreError) as exc:
            error = exc.code
            logger.warning("Vector sync deferred to outbox (reason=%s)", error)
        else:
            error = None

        now = datetime.now(timezone.utc)
        for ob in items:
            ob.attempts += 1
            ob.last_attempt_at = now
            ob.last_error = error
            ob.status = "failed" if error else "synced"
            ob.synced_at = None if error else now
        if msg is not None:
            msg.processing_status = "partial_qdrant_pending" if error else "completed"
        return (0, len(items)) if error else (len(items), 0)

    @staticmethod
    def _resolve_texts(req: MemoryIngestionRequest) -> tuple[str | None, str | None]:
        orig = req.text
        trans = req.transcription.transcript if req.transcription else None
        if orig is None and req.analysis is not None:
            orig = req.analysis.summary
        return orig, trans
