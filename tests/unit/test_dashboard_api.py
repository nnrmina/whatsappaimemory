"""Dashboard authentication and identity scoping."""
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from app.api.v1 import dashboard
from app.core.config import Settings, get_settings
from app.database.postgres import get_session
from app.main import app
from app.schemas.rag import ChatRequest


def test_dashboard_identity_is_server_controlled(monkeypatch):
    settings = Settings(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None,
                        dashboard_access_token="token", dashboard_tenant_id="real-tenant",
                        dashboard_user_id="real-user")
    reader = AsyncMock(return_value=[])
    monkeypatch.setattr(dashboard.DashboardRepository, "conversations", reader)
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_session] = lambda: None
    try:
        client = TestClient(app)
        assert client.get("/api/v1/dashboard/conversations").status_code == 401
        response = client.get("/api/v1/dashboard/conversations", headers={
            "Authorization": "Bearer token", "X-Tenant-ID": "attacker", "X-User-ID": "attacker",
        })
        assert response.status_code == 200
        assert reader.await_args.args[:2] == ("real-tenant", "real-user")
        assert client.get("/api/v1/dashboard/conversations?limit=101",
                          headers={"Authorization": "Bearer token"}).status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_summary_rejects_invalid_date_range():
    from pydantic import ValidationError
    import pytest
    from app.schemas.dashboard import SummaryRequest
    with pytest.raises(ValidationError):
        SummaryRequest(conversation_id="x", date_from="2026-02-01", date_to="2026-01-01")


def test_invalid_summary_signature_is_rejected():
    settings = Settings(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None,
                        dashboard_access_token="token", dashboard_tenant_id="tenant",
                        dashboard_user_id="user")
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        result = TestClient(app).get(
            "/api/v1/dashboard/summaries/00000000-0000-0000-0000-000000000000.bad",
            headers={"Authorization": "Bearer token"},
        )
        assert result.status_code == 404
    finally:
        app.dependency_overrides.clear()


async def test_summary_applies_conversation_scope_and_local_date_filters(monkeypatch):
    from types import SimpleNamespace
    from app.schemas.dashboard import SummaryRequest
    from app.services import dashboard_service

    settings = Settings(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None)
    reader = AsyncMock(return_value=([], False))
    monkeypatch.setattr(dashboard_service.DashboardRepository, "conversation_messages", reader)
    monkeypatch.setattr(dashboard_service.DashboardRepository, "contact_name", AsyncMock(return_value=None))
    summarize = AsyncMock(return_value=SimpleNamespace(model_dump=lambda **kw: {"answer": "ok"}))
    session = SimpleNamespace(close=AsyncMock())
    result = await dashboard_service.generate_summary(
        session, "tenant", "user",
        SummaryRequest(conversation_id="chat", mode="detailed", date_from="2026-01-01", date_to="2026-01-31"),
        settings=settings, summarizer=SimpleNamespace(summarize=summarize),
    )
    assert result["answer"] == "ok"
    tenant, user, conversation, start, end, limit = reader.await_args.args
    assert (tenant, user, conversation) == ("tenant", "user", "chat")
    assert start.isoformat() == "2026-01-01T00:00:00+04:00"
    assert end.isoformat() == "2026-02-01T00:00:00+04:00"
    assert limit == settings.summary_max_messages
    session.close.assert_awaited()
