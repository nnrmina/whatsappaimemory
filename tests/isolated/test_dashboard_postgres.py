"""Dashboard queries use real isolated PostgreSQL with server-selected identity."""
from datetime import datetime, timezone
from uuid import uuid4

from app.database.models.memory import SourceMessage
from app.database.repositories.dashboard_repository import DashboardRepository
from tests.isolated.test_webhook_postgres import sessions  # noqa: F401


async def test_dashboard_conversations_messages_and_tenant_isolation(sessions):
    now = datetime.now(timezone.utc)
    async with sessions() as session:
        for owner, conversation, body in [
            ("user", "chat", "first"), ("user", "chat", "second"),
            ("other", "chat", "private"), ("user", "different", "another"),
        ]:
            session.add(SourceMessage(
                id=uuid4(), tenant_id="tenant", user_id=owner,
                external_message_id=str(uuid4()), conversation_id=conversation, sender="Alice",
                message_type="text", original_text=body, message_timestamp=now,
                processing_status="completed", source_metadata={},
            ))
        await session.commit()
        repo = DashboardRepository(session)
        conversations = await repo.conversations("tenant", "user", "", 40, 0)
        assert {row.id for row in conversations} == {"chat", "different"}
        assert len(await repo.conversations("tenant", "user", "", 1, 0)) == 1
        assert len(await repo.messages("tenant", "user", "chat", 1, 0)) == 1
        messages = await repo.messages("tenant", "user", "chat", 40, 0)
        assert {row.original_text for row in messages} == {"first", "second"}
        assert await repo.source("tenant", "other", messages[0].id) is None
        insights = await repo.insights("tenant", "user", "chat")
        assert not insights.facts and not insights.entities


async def test_conversation_contact_names_are_scoped_and_searchable(sessions):
    from app.database.models.whatsapp import WhatsAppContact

    now = datetime.now(timezone.utc)
    async with sessions() as session:
        for tenant, user, chat, name in [
            ("tenant", "owner", "123@s.whatsapp.net", "Cinara"),
            ("tenant", "other", "456@s.whatsapp.net", "Cinara"),
            ("another", "owner", "789@s.whatsapp.net", "Cinara"),
        ]:
            session.add(WhatsAppContact(phone_number_id="evo:instance", wa_id=chat,
                                        tenant_id=tenant, user_id=user, display_name=name))
            session.add(SourceMessage(
                id=uuid4(), tenant_id=tenant, user_id=user, external_message_id=str(uuid4()),
                conversation_id=chat, sender="me:instance", message_type="text", original_text="example",
                message_timestamp=now, processing_status="completed", source_metadata={"direction":"outbound"},
            ))
        await session.commit()
        repo=DashboardRepository(session)
        rows=await repo.conversations("tenant","owner","Cinara",40,0)
        assert len(rows)==1 and rows[0].id=="123@s.whatsapp.net" and rows[0].sender=="Cinara"
        contacts=await repo.contact_conversations("tenant","owner")
        assert contacts==[("Cinara","123@s.whatsapp.net")]
        assert await repo.conversations("tenant","other","Cinara",40,0) != rows


async def test_contact_question_returns_only_its_conversation_sources(sessions, monkeypatch):
    import httpx
    from unittest.mock import AsyncMock
    from app.core.config import Settings, get_settings
    from app.core.exceptions import EmbeddingUnavailableError
    from app.database.models.memory import FactRecord
    from app.database.models.whatsapp import WhatsAppContact
    from app.database.postgres import get_session
    from app.main import app
    from app.schemas.analysis import RawLLMResponse
    from app.schemas.rag import RAGLLMResponse
    from app.services.embedding_service import EmbeddingService
    from app.services.llm_service import LLMService

    now=datetime.now(timezone.utc)
    contact_source=uuid4()
    async with sessions() as session:
        for chat,name,source_id in [
            ("123@s.whatsapp.net","Cinara",contact_source),
            ("456@s.whatsapp.net","Other",uuid4()),
        ]:
            session.add(WhatsAppContact(phone_number_id="evo:instance",wa_id=chat,tenant_id="tenant",
                                        user_id="owner",display_name=name))
            session.add(SourceMessage(id=source_id,tenant_id="tenant",user_id="owner",
                external_message_id=str(uuid4()),conversation_id=chat,sender="me:instance",
                message_type="text",original_text="We discussed a meeting",message_timestamp=now,
                processing_status="completed",source_metadata={}))
            await session.flush()
            session.add(FactRecord(tenant_id="tenant",user_id="owner",source_message_id=source_id,
                subject="meeting",predicate="meeting",value="We discussed a meeting",
                confirmation_status="stated",evidence="We discussed a meeting",observation_timestamp=now,
                valid_from=now,is_current=True,version=1))
        await session.commit()

    settings=Settings(_env_file=None,postgres_db="test",postgres_user="test",postgres_password="test",
                      dashboard_access_token="test-token",dashboard_tenant_id="tenant",
                      dashboard_user_id="owner",rag_auto_recover_outbox=False,
                      qdrant_url="http://127.0.0.1:1")
    async def db_session():
        async with sessions() as session:
            yield session

    monkeypatch.setenv("RAG_AUTO_RECOVER_OUTBOX","false")
    monkeypatch.setenv("QDRANT_URL","http://127.0.0.1:1")
    get_settings.cache_clear()
    monkeypatch.setattr(EmbeddingService,"embed_one",AsyncMock(side_effect=EmbeddingUnavailableError("isolated")))
    monkeypatch.setattr(LLMService,"generate_structured",AsyncMock(return_value=(
        RAGLLMResponse(answer="Meeting [C1]",answer_language="en",used_citation_ids=["C1"],
                       abstained=False,uncertainty_note=None),
        RawLLMResponse(content="{}",model="mock"),1,
    )))
    app.dependency_overrides[get_session]=db_session
    app.dependency_overrides[get_settings]=lambda:settings
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test") as client:
            headers={"Authorization":"Bearer test-token"}
            listing=await client.get("/api/v1/dashboard/conversations",headers=headers,params={"q":"Cinara"})
            assert listing.status_code==200 and [item["id"] for item in listing.json()]==["123@s.whatsapp.net"]
            response=await client.post("/api/v1/dashboard/search",headers=headers,
                                       json={"question":"Cinara ilə söhbətim nə olub?"})
            assert response.status_code==200
            assert response.json()["citations"]
            assert {item["source_message_id"] for item in response.json()["citations"]}=={str(contact_source)}
    finally:
        app.dependency_overrides.clear()
        get_settings.cache_clear()


async def test_summary_scope_uses_baku_dates_and_unbounded_authorized_history(sessions):
    from datetime import date
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from app.core.config import Settings
    from app.schemas.dashboard import SummaryRequest, SummaryResult
    from app.services.dashboard_service import generate_summary

    async with sessions() as session:
        for owner, hour in [("owner", 19), ("owner", 20), ("owner", 21), ("different", 22)]:
            session.add(SourceMessage(
                id=uuid4(), tenant_id="tenant", user_id=owner, external_message_id=str(uuid4()),
                conversation_id="chat", sender="test", message_type="text", original_text="Nümunə",
                message_timestamp=datetime(2026, 11, 22, hour, tzinfo=timezone.utc),
                source_metadata={}, processing_status="completed",
            ))
        await session.commit()

    settings = Settings(_env_file=None, postgres_db="fixture", postgres_user="fixture", postgres_password="fixture")
    fn = AsyncMock(return_value=SummaryResult(answer="test", overview="test"))
    summarizer = SimpleNamespace(summarize=fn)
    async with sessions() as session:
        await generate_summary(session, "tenant", "owner", SummaryRequest(conversation_id="chat"),
                               settings=settings, summarizer=summarizer)
    assert [m.message_timestamp.hour for m in fn.call_args.kwargs["messages"]] == [19, 20, 21]
    async with sessions() as session:
        await generate_summary(
            session, "tenant", "owner",
            SummaryRequest(conversation_id="chat", date_from=date(2026, 11, 22), date_to=date(2026, 11, 22)),
            settings=settings, summarizer=summarizer,
        )
    assert [m.message_timestamp.hour for m in fn.call_args.kwargs["messages"]] == [19]
    async with sessions() as session:
        await generate_summary(
            session, "tenant", "owner",
            SummaryRequest(conversation_id="chat", date_from=date(2026, 11, 24)),
            settings=settings, summarizer=summarizer,
        )
    assert fn.call_args.kwargs["messages"] == []
