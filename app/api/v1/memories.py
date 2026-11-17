"""Authenticated, tenant-scoped memory ingestion & retrieval API (Phase 4)."""
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import (
    AnalysisError,
    EmbeddingError,
    MemoryNotFoundError,
    VectorStoreError,
)
from app.core.security import AuthContext, get_auth_context
from app.database.postgres import get_session
from app.schemas.memory import (
    FactHistoryOut,
    MemoryDeleteResult,
    MemoryIngestionRequest,
    MemoryIngestionResult,
    MessageMemoryOut,
    OutboxRetryResponse,
    SemanticSearchRequest,
    SemanticSearchResponse,
)
from app.services.memory_ingestion_service import MemoryIngestionService
from app.services.memory_retrieval_service import MemoryRetrievalService

router = APIRouter(prefix="/api/v1/memories", tags=["memories"])


def _get_ingestion(session: AsyncSession = Depends(get_session)) -> MemoryIngestionService:
    return MemoryIngestionService(session)


def _get_retrieval(session: AsyncSession = Depends(get_session)) -> MemoryRetrievalService:
    return MemoryRetrievalService(session)


@router.post("/ingest", response_model=MemoryIngestionResult)
async def ingest_memory(
    payload: MemoryIngestionRequest,
    auth: AuthContext = Depends(get_auth_context),
    service: MemoryIngestionService = Depends(_get_ingestion),
) -> MemoryIngestionResult:
    try:
        return await service.ingest(auth.tenant_id, auth.user_id, payload)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except AnalysisError as exc:
        raise HTTPException(502, exc.code) from exc


@router.post("/outbox/retry", response_model=OutboxRetryResponse)
async def retry_outbox(
    auth: AuthContext = Depends(get_auth_context),
    service: MemoryIngestionService = Depends(_get_ingestion),
) -> OutboxRetryResponse:
    return await service.retry_pending_outbox(auth.tenant_id, auth.user_id)


@router.post("/search", response_model=SemanticSearchResponse)
async def search_memories(
    payload: SemanticSearchRequest,
    auth: AuthContext = Depends(get_auth_context),
    service: MemoryRetrievalService = Depends(_get_retrieval),
) -> SemanticSearchResponse:
    try:
        return await service.search_semantic(auth.tenant_id, auth.user_id, payload)
    except (EmbeddingError, VectorStoreError) as exc:
        raise HTTPException(503, exc.code) from exc


@router.get("/messages/{message_id}", response_model=MessageMemoryOut)
async def get_message_memory(
    message_id: uuid.UUID,
    auth: AuthContext = Depends(get_auth_context),
    service: MemoryRetrievalService = Depends(_get_retrieval),
) -> MessageMemoryOut:
    try:
        return await service.get_by_message_id(auth.tenant_id, auth.user_id, message_id)
    except MemoryNotFoundError as exc:
        raise HTTPException(404, exc.code) from exc


@router.get("/entities/{entity_name}")
async def get_entity_memories(
    entity_name: str,
    entity_type: str | None = Query(default=None),
    auth: AuthContext = Depends(get_auth_context),
    service: MemoryRetrievalService = Depends(_get_retrieval),
) -> dict:
    return await service.get_by_entity(auth.tenant_id, auth.user_id, entity_name, entity_type)


@router.get("/facts", response_model=list[FactHistoryOut])
async def get_facts_history(
    subject: str | None = Query(default=None),
    current_only: bool = Query(default=False),
    auth: AuthContext = Depends(get_auth_context),
    service: MemoryRetrievalService = Depends(_get_retrieval),
) -> list[FactHistoryOut]:
    return await service.get_facts_history(
        auth.tenant_id, auth.user_id, subject=subject, current_only=current_only
    )


@router.delete("/messages/{message_id}", response_model=MemoryDeleteResult)
async def delete_message_memory(
    message_id: uuid.UUID,
    auth: AuthContext = Depends(get_auth_context),
    service: MemoryRetrievalService = Depends(_get_retrieval),
) -> MemoryDeleteResult:
    try:
        return await service.delete_message_memory(auth.tenant_id, auth.user_id, message_id)
    except MemoryNotFoundError as exc:
        raise HTTPException(404, exc.code) from exc
    except VectorStoreError as exc:
        raise HTTPException(503, exc.code) from exc
