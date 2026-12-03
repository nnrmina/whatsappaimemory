"""Authenticated dashboard endpoints."""
import hashlib
import hmac
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.dashboard_security import get_dashboard_auth
from app.core.security import AuthContext
from app.database.postgres import get_session
from app.database.repositories.dashboard_repository import DashboardRepository
from app.schemas.dashboard import DashboardConversation, DashboardMessage, Insights, SummaryJob, SummaryRequest
from app.schemas.rag import ChatRequest, ChatResponse
from app.services.rag_service import RAGService
from app.services.dashboard_service import scope_contact_question
from app.services.summary_jobs import SummaryJobManager, get_summary_jobs

router = APIRouter(prefix="/api/v1/dashboard", tags=["dashboard"])


@router.get("/session")
async def session(auth: AuthContext = Depends(get_dashboard_auth)) -> dict[str, bool]:
    return {"authenticated": True}


@router.get("/conversations", response_model=list[DashboardConversation])
async def conversations(q: str = Query("", max_length=128), limit: int = Query(40, ge=1, le=100),
                        offset: int = Query(0, ge=0), auth: AuthContext = Depends(get_dashboard_auth),
                        db: AsyncSession = Depends(get_session)):
    return await DashboardRepository(db).conversations(auth.tenant_id, auth.user_id, q, limit, offset)


@router.get("/conversations/{conversation_id}/messages", response_model=list[DashboardMessage])
async def messages(conversation_id: str, limit: int = Query(40, ge=1, le=100),
                   offset: int = Query(0, ge=0), auth: AuthContext = Depends(get_dashboard_auth),
                   db: AsyncSession = Depends(get_session)):
    return await DashboardRepository(db).messages(auth.tenant_id, auth.user_id, conversation_id, limit, offset)


@router.get("/conversations/{conversation_id}/insights", response_model=Insights)
async def insights(conversation_id: str, auth: AuthContext = Depends(get_dashboard_auth),
                   db: AsyncSession = Depends(get_session)):
    return await DashboardRepository(db).insights(auth.tenant_id, auth.user_id, conversation_id)


@router.get("/messages/{source_id}", response_model=DashboardMessage)
async def source(source_id: uuid.UUID, auth: AuthContext = Depends(get_dashboard_auth),
                 db: AsyncSession = Depends(get_session)):
    result = await DashboardRepository(db).source(auth.tenant_id, auth.user_id, source_id)
    if result is None:
        raise HTTPException(404, "message_not_found")
    return result


@router.post("/search", response_model=ChatResponse)
async def search(payload: ChatRequest, auth: AuthContext = Depends(get_dashboard_auth),
                 db: AsyncSession = Depends(get_session)):
    payload = await scope_contact_question(DashboardRepository(db), auth.tenant_id, auth.user_id, payload)
    return await RAGService(db).answer(auth.tenant_id, auth.user_id, payload)


def _signature(task_id: str, auth: AuthContext, settings: Settings) -> str:
    message = f"{task_id}\0{auth.tenant_id}\0{auth.user_id}".encode()
    return hmac.new(settings.dashboard_access_token.encode(), message, hashlib.sha256).hexdigest()


@router.post("/summaries", response_model=SummaryJob)
async def create_summary(payload: SummaryRequest, auth: AuthContext = Depends(get_dashboard_auth),
                         db: AsyncSession = Depends(get_session), settings: Settings = Depends(get_settings),
                         jobs: SummaryJobManager = Depends(get_summary_jobs)):
    if not await DashboardRepository(db).messages(auth.tenant_id, auth.user_id, payload.conversation_id, 1, 0):
        raise HTTPException(404, "conversation_not_found")
    try:
        task_id = await jobs.submit(auth.tenant_id, auth.user_id, payload)
    except Exception:
        raise HTTPException(503, "summary_queue_unavailable") from None
    return SummaryJob(id=task_id + "." + _signature(task_id, auth, settings), status="queued")


@router.get("/summaries/{job_id}", response_model=SummaryJob)
async def summary_status(job_id: str, auth: AuthContext = Depends(get_dashboard_auth),
                         settings: Settings = Depends(get_settings),
                         jobs: SummaryJobManager = Depends(get_summary_jobs)):
    task_id, separator, signature = job_id.partition(".")
    try:
        uuid.UUID(task_id)
    except ValueError:
        raise HTTPException(404, "summary_not_found") from None
    if not separator or not hmac.compare_digest(signature.encode(), _signature(task_id, auth, settings).encode()):
        raise HTTPException(404, "summary_not_found")
    try:
        state = await jobs.get(task_id, auth.tenant_id, auth.user_id)
    except Exception:
        raise HTTPException(503, "summary_queue_unavailable") from None
    if state is None:
        raise HTTPException(404, "summary_not_found")
    return SummaryJob(id=job_id, status=state["status"], stage=state.get("stage", "queued"),
                      progress_done=state.get("progress_done", 0), progress_total=state.get("progress_total", 0),
                      error_code=state.get("error_code"), error_message=state.get("error_message"),
                      result=state.get("result") if state["status"] == "completed" else None)
