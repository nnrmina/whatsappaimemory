"""Authenticated RAG Chat API endpoint (Phase 5)."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import (
    AnalysisError,
    LLMOutputValidationError,
    LLMTimeoutError,
    LLMUnavailableError,
    RAGError,
)
from app.core.security import AuthContext, get_auth_context
from app.database.postgres import get_session
from app.schemas.rag import ChatRequest, ChatResponse
from app.services.rag_service import RAGService

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])

_STATUS = {
    LLMUnavailableError: 503,
    LLMTimeoutError: 504,
    LLMOutputValidationError: 502,
    AnalysisError: 502,
    RAGError: 500,
}


def _get_rag(session: AsyncSession = Depends(get_session)) -> RAGService:
    return RAGService(session)


@router.post("", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    auth: AuthContext = Depends(get_auth_context),
    service: RAGService = Depends(_get_rag),
) -> ChatResponse:
    """Answer a natural-language question using tenant-isolated hybrid RAG."""
    try:
        return await service.answer(auth.tenant_id, auth.user_id, payload)
    except (AnalysisError, RAGError) as exc:
        raise HTTPException(_STATUS.get(type(exc), 500), exc.code) from exc
