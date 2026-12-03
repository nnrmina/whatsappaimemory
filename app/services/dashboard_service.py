"""Dashboard summary and search orchestration."""
from datetime import date, datetime, time, timedelta
import re
from zoneinfo import ZoneInfo

from app.core.config import Settings, get_settings
from app.database.repositories.dashboard_repository import DashboardRepository
from app.schemas.dashboard import SummaryRequest
from app.schemas.rag import ChatRequest
from app.services.conversation_summary_service import ConversationSummarizer, ProgressCallback


async def generate_summary(
    session,
    tenant: str,
    user: str,
    request: SummaryRequest,
    progress_cb: ProgressCallback | None = None,
    settings: Settings | None = None,
    summarizer: ConversationSummarizer | None = None,
) -> dict:
    """Load authorized conversation messages in local date bounds and summarize them."""
    cfg = settings or get_settings()
    tz = ZoneInfo(cfg.summary_timezone)
    start = datetime.combine(request.date_from, time.min, tzinfo=tz) if request.date_from else None
    end = datetime.combine(request.date_to, time.min, tzinfo=tz) + timedelta(days=1) if request.date_to and request.date_to != date.max else None
    repo = DashboardRepository(session)
    try:
        messages, truncated = await repo.conversation_messages(
            tenant, user, request.conversation_id, start, end, cfg.summary_max_messages,
        )
        contact = await repo.contact_name(tenant, user, request.conversation_id)
    finally:
        await session.close()

    engine = summarizer or ConversationSummarizer(settings=cfg)
    result = await engine.summarize(
        conversation_id=request.conversation_id,
        contact_name=contact,
        messages=messages,
        mode=request.mode,
        truncated=truncated,
        progress_cb=progress_cb,
    )
    return result.model_dump(mode="json")


async def scope_contact_question(
    repo: DashboardRepository, tenant_id: str, user_id: str, request: ChatRequest,
) -> ChatRequest:
    """Resolve an unambiguous saved contact name within the authenticated scope."""
    if request.conversation_id or request.contact or (
        request.retrieval and (request.retrieval.conversation_id or request.retrieval.contact)
    ):
        return request
    contacts = await repo.contact_conversations(tenant_id, user_id)
    question = request.question.casefold()
    matches = {
        conversation_id for name, conversation_id in contacts
        if name.strip() and re.search(r"(?<!\w)" + re.escape(name.casefold().strip()) + r"(?!\w)", question)
    }
    if len(matches) != 1:
        return request
    return request.model_copy(update={"conversation_id": next(iter(matches))})
