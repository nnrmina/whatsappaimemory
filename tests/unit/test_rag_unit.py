from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from app.api.v1 import chat as api_chat
from app.core.config import Settings, get_settings
from app.core.exceptions import LLMUnavailableError
from app.main import app
from app.schemas.analysis import RawLLMResponse
from app.schemas.rag import ChatRequest, ParsedQuery, RAGLLMResponse
from app.services.evidence_assembler import EvidenceAssembler
from app.services.hybrid_retrieval_service import RetrievalOutput
from app.services.llm_service import LLMService
from app.services.query_understanding_service import QueryUnderstandingService
from app.services.rag_service import RAGService
from tests.unit.test_llm_service import FakeLLMAdapter

S = dict(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None)


def test_query_understanding_multilingual_and_dates():
    qu = QueryUnderstandingService()
    ref = date(2026, 11, 17)  # Tuesday

    q1 = qu.parse("Muradla keçən ay nə danışmışdıq?", known_entities=["Murad", "Nərgiz"], reference_date=ref)
    assert q1.language == "az"
    assert q1.entities == ["Murad"]
    assert q1.date_from.date() == date(2026, 10, 1)
    assert q1.date_to.date() == date(2026, 10, 31)

    q2 = qu.parse("Layihənin hazırkı büdcəsi nə qədərdir?", reference_date=ref)
    assert q2.temporal_focus == "current" and "fact" in q2.requested_memory_types

    q3 = qu.parse("Əvvəlki büdcə nə idi?", reference_date=ref)
    assert q3.temporal_focus == "historical"

    q4 = qu.parse("Nərgizin tamamlamadığı tapşırıqlar hansılardır?", known_entities=["Nərgiz"], reference_date=ref)
    assert q4.entities == ["Nərgiz"]
    assert "action_item" in q4.requested_memory_types
    assert q4.action_status_filter == "pending"

    q5 = qu.parse("What decisions did we make last week?", reference_date=ref)
    assert q5.language == "en" and "decision" in q5.requested_memory_types
    assert q5.date_from.date() == date(2026, 11, 9)
    assert q5.date_to.date() == date(2026, 11, 15)

    q6 = qu.parse("Что мы обсуждали с Мурадом вчера?", known_entities=["Мурад"], reference_date=ref)
    assert q6.language == "ru" and q6.entities == ["Мурад"]
    assert q6.date_from.date() == date(2026, 11, 16)

    q7 = qu.parse("Yaddaşa yaz: yeni büdcə 20000 manatdır.", reference_date=ref)
    assert q7.action_kind == "new_information"


def test_evidence_assembler_tenant_isolation_and_conflict():
    asm = EvidenceAssembler(max_items=10)
    ts1 = datetime(2026, 11, 17, 10, 0, tzinfo=timezone.utc)
    ts2 = datetime(2026, 11, 19, 10, 0, tzinfo=timezone.utc)
    msg_a1 = SimpleNamespace(
        id="11111111-1111-1111-1111-111111111111", external_message_id="w1",
        tenant_id="tA", user_id="u1", conversation_id="c1", sender="Nərgiz",
        message_timestamp=ts1, message_type="text", original_language="az",
        original_text="Budget is 15,000 AZN, pending approval.", transcription_text=None,
    )
    msg_a2 = SimpleNamespace(
        id="22222222-2222-2222-2222-222222222222", external_message_id="w2",
        tenant_id="tA", user_id="u1", conversation_id="c1", sender="Nərgiz",
        message_timestamp=ts2, message_type="text", original_language="az",
        original_text="Budget is now 18,000 AZN and approved.", transcription_text=None,
    )
    msg_other_tenant = SimpleNamespace(
        id="33333333-3333-3333-3333-333333333333", external_message_id="w3",
        tenant_id="tB", user_id="u1", conversation_id="c1", sender="Hacker",
        message_timestamp=ts2, message_type="text", original_language="az",
        original_text="Secret tenant B data", transcription_text=None,
    )
    f1 = SimpleNamespace(subject="project", predicate="budget", value="15,000 AZN", confirmation_status="unconfirmed",
                         evidence="15,000 AZN", observation_timestamp=ts1, valid_from=ts1, valid_to=ts2, is_current=False, version=1)
    f2 = SimpleNamespace(subject="project", predicate="budget", value="18,000 AZN", confirmation_status="stated",
                         evidence="18,000 AZN", observation_timestamp=ts2, valid_from=ts2, valid_to=None, is_current=True, version=2)
    f_b = SimpleNamespace(subject="project", predicate="budget", value="99,999 AZN", confirmation_status="stated",
                          evidence="99,999 AZN", observation_timestamp=ts2, valid_from=ts2, valid_to=None, is_current=True, version=1)

    ret = RetrievalOutput(
        qdrant_hits=[], pg_messages={},
        structured={"entity_msgs": [], "lexical_msgs": [], "fact_rows": [(f1, msg_a1), (f2, msg_a2), (f_b, msg_other_tenant)],
                    "action_rows": [], "decision_rows": [], "proposal_rows": []},
        qdrant_count=0, postgres_count=3, lexical_count=0,
        embedding_seconds=0.0, postgres_seconds=0.01, qdrant_seconds=0.0,
        stale_outbox_pending=False, warnings=[],
    )
    bundle = asm.assemble(tenant_id="tA", user_id="u1", parsed=ParsedQuery(raw_query="budget?"), retrieval=ret)
    assert len(bundle.items) == 2
    assert all(it.tenant_id == "tA" for it in bundle.items)
    assert bundle.has_conflicts is True
    assert [it.citation_id for it in bundle.items] == ["C1", "C2"]


async def test_rag_service_abstains_and_filters_fabricated_citations():
    session = AsyncMock()
    repo_mock = AsyncMock()
    repo_mock.list_entity_names = AsyncMock(return_value=[])
    ret_mock = AsyncMock()
    ret_mock.retrieve = AsyncMock(
        return_value=RetrievalOutput(
            qdrant_hits=[], pg_messages={},
            structured={"entity_msgs": [], "lexical_msgs": [], "fact_rows": [], "action_rows": [], "decision_rows": [], "proposal_rows": []},
            qdrant_count=0, postgres_count=0, lexical_count=0,
            embedding_seconds=0.01, postgres_seconds=0.01, qdrant_seconds=0.0,
            stale_outbox_pending=False, warnings=[],
        )
    )
    adapter = FakeLLMAdapter([])
    svc = RAGService(session, llm_service=LLMService(adapter, Settings(**S)), retrieval_service=ret_mock, settings=Settings(**S))
    svc._repo = repo_mock

    res = await svc.answer("tA", "u1", ChatRequest(question="Heç danışılmamış mövzu nədir?"))
    assert res.abstained is True and res.citations == [] and len(adapter.calls) == 0


def test_chat_api_auth_and_error_handling():
    s = Settings(**S, api_key="k123")
    app.dependency_overrides[get_settings] = lambda: s
    try:
        c = TestClient(app)
        assert c.post("/api/v1/chat", json={"question": "test"}).status_code == 401
    finally:
        app.dependency_overrides.clear()

    rag_mock = AsyncMock()
    rag_mock.answer = AsyncMock(side_effect=LLMUnavailableError("down"))
    app.dependency_overrides[api_chat._get_rag] = lambda: rag_mock
    try:
        c = TestClient(app)
        assert c.post("/api/v1/chat", json={"question": "test"}).status_code == 503
    finally:
        app.dependency_overrides.clear()
