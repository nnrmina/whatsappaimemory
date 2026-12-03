"""Verify the history reader uses only the bounded provider endpoint."""
import httpx
import pytest

from app.core.config import Settings
from app.services.evolution_history_source import EvolutionHistorySource


@pytest.mark.parametrize("total,pages,returned_id,valid", [
    (1, 1, "abc", True), (101, 2, "abc", False), (1, 1, "different", False),
    (2, 1, "abc", False),
])
async def test_requires_all_exact_id_variants(total, pages, returned_id, valid):
    settings = Settings(_env_file=None, postgres_db="test", postgres_user="test", postgres_password="test",
                        evolution_api_url="https://example.test", evolution_api_key="mock",
                        evolution_instance_name="fixture")
    record = {"key": {"id": returned_id}}

    async def handler(request):
        assert request.url.path == "/chat/findMessages/fixture"
        assert request.method == "POST"
        assert request.headers["apikey"] == "mock"
        assert b'"where":{"key":{"id":"abc"}}' in request.content
        return httpx.Response(200, json={
            "messages": {"total": total, "pages": pages, "currentPage": 1, "records": [record]}
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        source = EvolutionHistorySource(settings, client)
        assert await source.variants("abc") == ([record] if valid else None)
