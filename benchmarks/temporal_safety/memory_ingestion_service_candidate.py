"""Memory ingestion service: Phase 3 extraction -> PostgreSQL -> BGE-M3 -> Qdrant outbox sync."""
import logging
import uuid
from datetime import datetime, timezone

from qdrant_client.models import PointStruct
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.exceptions import EmbeddingError, VectorStoreError
from app.database.models.memory import SourceMessage, VectorOutbox
from benchmarks.temporal_safety.memory_repository_candidate import MemoryRepository
from benchmarks.temporal_safety.memory_write_fencing_candidate import lock_webhook_for_memory_write
from app.database.repositories.qdrant_repository import QdrantMemoryRepository
from app.schemas.analysis import AnalysisInput
from app.schemas.memory import (
    MemoryIngestionRequest,
    MemoryIngestionResult,
    OutboxRetryResponse,
)
from app.services.analysis_service import AnalysisService
from app.services.embedding_service import EmbeddingService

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
        self,
        tenant_id: str,
        user_id: str,
        req: MemoryIngestionRequest,
        *,
        webhook_event_id: uuid.UUID | None = None,
        processing_token: uuid.UUID | None = None,
    ) -> MemoryIngestionResult:
        # Both fencing arguments must be supplied together.
        if (webhook_event_id is None) != (processing_token is None):
            raise ValueError(
                "webhook_event_id and processing_token must be paired"
            )

        # Reprocessing currently has external Qdrant side effects
        # before PostgreSQL commit. Do not enable fenced reprocess
        # until that workflow is transactionally redesigned.
        if processing_token is not None and req.reprocess:
            raise ValueError(
                "Fenced reprocess is not supported yet"
            )

        existing = await self._repo.get_source_by_external_id(
            tenant_id, user_id, req.external_message_id
        )
        if existing is not None and not req.reprocess:
            return MemoryIngestionResult(
                source_message_id=existing.id,
                external_message_id=existing.external_message_id,
                status=existing.processing_status,
                deduplicated=True,
                warnings=["duplicate_external_message_id"],
            )

        orig_text, trans_text = self._resolve_texts(req)
        effective_text = trans_text or orig_text
        if not effective_text or not effective_text.strip():
            raise ValueError("either text, transcription.transcript, or analysis must be provided")

        if req.analysis is not None:
            analysis = req.analysis
        elif req.transcription is not None:
            analysis = await self._analysis.analyze_transcription(
                req.transcription,
                message_id=req.external_message_id,
                sent_at=req.message_timestamp.date(),
                think=req.think,
            )
        else:
            analysis = await self._analysis.analyze(
                AnalysisInput(
                    message_id=req.external_message_id,
                    text=effective_text,
                    sent_at=req.message_timestamp.date(),
                    language=req.language,
                    think=req.think,
                )
            )

        if existing is not None and req.reprocess:
            old_pids = await self._repo.clear_derived_for_reprocess(tenant_id, user_id, existing.id)
            if old_pids:
                try:
                    await self._qdrant.delete_by_point_ids(old_pids)
                except VectorStoreError:
                    logger.warning("Could not delete stale Qdrant points during reprocess")

        # Acquire the webhook row lock in the SAME transaction
        # that persists the memory facts.
        #
        # Do not commit or perform external operations between
        # this lock and the repository persistence commit.
        if processing_token is not None:
            await lock_webhook_for_memory_write(
                self._session,
                event_id=webhook_event_id,
                processing_token=processing_token,
            )

        msg, counts, outbox_items = await self._repo.persist_extraction(
            tenant_id=tenant_id,
            user_id=user_id,
            req=req,
            analysis=analysis,
            original_text=orig_text,
            transcription_text=trans_text,
            existing_msg=existing,
        )
        await self._session.commit()

        synced, pending = await self._sync_outbox_items(msg, outbox_items)
        await self._session.commit()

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
            outbox_total=len(outbox_items),
            outbox_synced=synced,
            outbox_pending=pending,
            warnings=list(analysis.warnings),
        )

    async def retry_pending_outbox(
        self, tenant_id: str, user_id: str, limit: int = 100
    ) -> OutboxRetryResponse:
        items = await self._repo.get_pending_outbox(tenant_id, user_id, limit=limit)
        if not items:
            return OutboxRetryResponse(processed=0, synced=0, failed=0)

        by_msg: dict = {}
        for ob in items:
            by_msg.setdefault(ob.source_message_id, []).append(ob)

        total_synced = 0
        total_failed = 0
        for msg_id, msg_items in by_msg.items():
            msg = await self._repo.get_source_by_id(tenant_id, user_id, msg_id)
            synced, pending = await self._sync_outbox_items(msg, msg_items)
            total_synced += synced
            total_failed += pending
        await self._session.commit()
        return OutboxRetryResponse(
            processed=len(items), synced=total_synced, failed=total_failed
        )

    async def _sync_outbox_items(
        self, msg: SourceMessage | None, items: list[VectorOutbox]
    ) -> tuple[int, int]:
        if not items:
            if msg is not None:
                msg.processing_status = "completed"
            return 0, 0

        try:
            await self._qdrant.ensure_collection()
            vectors = await self._embed.embed_many([ob.text_to_embed for ob in items])
            points = [
                PointStruct(id=str(ob.point_id), vector=vec, payload=ob.payload)
                for ob, vec in zip(items, vectors)
            ]
            await self._qdrant.upsert_points(points)
        except (EmbeddingError, VectorStoreError) as exc:
            err = exc.code
            for ob in items:
                ob.status = "failed"
                ob.attempts += 1
                ob.last_error = err[:250]
            if msg is not None:
                msg.processing_status = "partial_qdrant_pending"
            logger.warning("Vector sync deferred to outbox (reason=%s)", err)
            return 0, len(items)

        now = datetime.now(timezone.utc)
        for ob in items:
            ob.status = "synced"
            ob.attempts += 1
            ob.last_error = None
            ob.synced_at = now
        if msg is not None:
            msg.processing_status = "completed"
        return len(items), 0

    @staticmethod
    def _resolve_texts(req: MemoryIngestionRequest) -> tuple[str | None, str | None]:
        orig = req.text
        trans = req.transcription.transcript if req.transcription else None
        if orig is None and req.analysis is not None:
            orig = req.analysis.summary
        return orig, trans
