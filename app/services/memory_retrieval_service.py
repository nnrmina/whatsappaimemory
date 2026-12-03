"""Low-level, tenant-isolated memory retrieval primitives (Phase 4, pre-RAG)."""
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.exceptions import MemoryNotFoundError
from app.database.repositories.memory_repository import MemoryRepository
from app.database.repositories.qdrant_repository import QdrantMemoryRepository
from app.schemas.memory import (
    FactHistoryOut,
    MemoryDeleteResult,
    MessageMemoryOut,
    SemanticSearchHit,
    SemanticSearchRequest,
    SemanticSearchResponse,
)
from app.services.embedding_service import EmbeddingService
from app.services.memory_ingestion_service import MemoryIngestionService


class MemoryRetrievalService:
    """Provides tenant-scoped semantic search, structured lookups, and full deletion."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        embedding_service: EmbeddingService | None = None,
        qdrant_repo: QdrantMemoryRepository | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._s = settings or get_settings()
        self._session = session
        self._repo = MemoryRepository(session)
        self._embed = embedding_service or EmbeddingService(settings=self._s)
        self._qdrant = qdrant_repo or QdrantMemoryRepository(settings=self._s)

    async def search_semantic(
        self, tenant_id: str, user_id: str, req: SemanticSearchRequest
    ) -> SemanticSearchResponse:
        query_vec = await self._embed.embed_one(req.query)
        raw_hits = await self._qdrant.search(
            tenant_id=tenant_id,
            user_id=user_id,
            query_vector=query_vec,
            conversation_id=req.conversation_id,
            sender=req.contact,
            date_from=req.date_from,
            date_to=req.date_to,
            memory_types=req.memory_types,
            language=req.language,
            limit=req.limit,
        )
        raw_hits = await self._repo.filter_active_vector_hits(tenant_id, user_id, raw_hits)
        return SemanticSearchResponse(
            query=req.query,
            embedding_model=self._embed.model_name,
            hits=[SemanticSearchHit(**h) for h in raw_hits],
        )

    async def get_by_message_id(
        self, tenant_id: str, user_id: str, message_id: uuid.UUID
    ) -> MessageMemoryOut:
        res = await self._repo.get_message_details(tenant_id, user_id, message_id)
        if res is None:
            raise MemoryNotFoundError("message_not_found")
        return res

    async def get_by_entity(
        self, tenant_id: str, user_id: str, entity_name: str, entity_type: str | None = None
    ) -> dict:
        return await self._repo.find_by_entity(tenant_id, user_id, entity_name, entity_type)

    async def get_facts_history(
        self,
        tenant_id: str,
        user_id: str,
        *,
        subject: str | None = None,
        current_only: bool = False,
    ) -> list[FactHistoryOut]:
        return await self._repo.get_facts_history(
            tenant_id, user_id, subject=subject, current_only=current_only
        )

    async def delete_message_memory(
        self, tenant_id: str, user_id: str, message_id: uuid.UUID
    ) -> MemoryDeleteResult:
        marker = await self._repo.delete_message(tenant_id, user_id, message_id)
        if marker is None:
            raise MemoryNotFoundError("message_not_found")
        await self._session.commit()
        await MemoryIngestionService(
            self._session, embedding_service=self._embed, qdrant_repo=self._qdrant, settings=self._s,
        ).retry_pending_outbox(tenant_id, user_id, message_id=message_id)
        marker = await self._repo.get_delete_marker(tenant_id, user_id, message_id) or marker
        return MemoryDeleteResult(
            source_message_id=message_id,
            deleted_postgres=True,
            deleted_qdrant_points=marker.payload.get("point_count", 0),
            qdrant_delete_pending=marker.status != "synced",
        )
