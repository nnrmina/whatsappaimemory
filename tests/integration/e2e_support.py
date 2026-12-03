"""Fail-closed infrastructure and synthetic fixtures for Memory and RAG E2E."""
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
from qdrant_client import AsyncQdrantClient, models
from sqlalchemy import delete, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import Settings
from app.database.models.memory import Entity, MemoryAuditLog, SourceMessage, VectorOutbox
from app.database.repositories.qdrant_repository import QdrantMemoryRepository
from app.schemas.analysis import AnalysisResult, AnalysisTimings, FactExtraction
from app.schemas.memory import MemoryIngestionRequest

EXPECTED = {
    "APP_ENV": "test", "POSTGRES_HOST": "127.0.0.1", "POSTGRES_PORT": "55432",
    "POSTGRES_DB": "wam_e2e", "POSTGRES_USER": "wam_e2e",
    "QDRANT_URL": "http://127.0.0.1:16333", "QDRANT_COLLECTION": "conversation_memories_e2e",
    "OLLAMA_BASE_URL": "http://127.0.0.1:11434", "OLLAMA_MODEL": "qwen3:14b",
    "EMBEDDING_MODEL": "bge-m3:latest",
}


@dataclass(frozen=True)
class IsolatedMemory:
    settings: Settings
    session: AsyncSession
    client: AsyncQdrantClient
    qdrant: QdrantMemoryRepository
    tenant: str
    other_tenant: str
    user: str = "e2e_user"

    def points(self, **extra: str) -> models.Filter:
        fields = {"tenant_id": self.tenant, "user_id": self.user, **extra}
        return models.Filter(must=[
            models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in fields.items()
        ])


@pytest_asyncio.fixture
async def memory_lab():
    mismatches = [name for name, value in EXPECTED.items() if os.environ.get(name) != value]
    if mismatches or os.environ.get("POSTGRES_PASSWORD") in (None, "", "test"):
        pytest.fail("Explicit isolated E2E environment required. Check: " + ", ".join(mismatches))
    settings = Settings(_env_file=None, whatsapp_access_token="", evolution_api_key="",
                        whatsapp_reply_on_ingest=False, whatsapp_outbound_enabled=False)
    engine = create_async_engine(settings.database_url, hide_parameters=True)
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SET TRANSACTION READ ONLY"))
            identity = (await conn.execute(text(
                "SELECT current_database(), current_user, current_setting('transaction_read_only')"
            ))).one()
            assert tuple(identity) == ("wam_e2e", "wam_e2e", "on")
            assert (await conn.execute(text("SELECT version_num FROM alembic_version"))).scalars().all() == [
                "90ea1ab42861"
            ]
        async with httpx.AsyncClient(timeout=10, trust_env=False) as http:
            response = await http.get(settings.ollama_base_url + "/api/tags")
            response.raise_for_status()
            assert {settings.embedding_model, settings.ollama_model} <= {
                model["name"] for model in response.json()["models"]
            }
        client = AsyncQdrantClient(url=settings.qdrant_url, check_compatibility=False)
        try:
            await client.get_collections()
            repository = QdrantMemoryRepository(client=client, settings=settings)
            await repository.ensure_collection()
            async with async_sessionmaker(engine, expire_on_commit=False)() as session:
                lab = IsolatedMemory(
                    settings, session, client, repository,
                    "e2e_" + uuid4().hex, "e2e_" + uuid4().hex,
                )
                try:
                    yield lab
                finally:
                    await session.rollback()
                    try:
                        await client.delete(settings.qdrant_collection, points_selector=lab.points(), wait=True)
                    finally:
                        # Vector outbox rows survive source deletion by design.
                        for model in (VectorOutbox, MemoryAuditLog, SourceMessage, Entity):
                            await session.execute(delete(model).where(
                                model.tenant_id == lab.tenant, model.user_id == lab.user,
                            ))
                        await session.commit()
        finally:
            await client.close()
    finally:
        await engine.dispose()


def message(
    external_id: str, body: str, day: int, *, project: str | None = None, language: str = "en",
    conversation: str = "atlas-chat", sender: str = "Fixture sender", source: str | None = None,
    with_fact: bool = True,
) -> MemoryIngestionRequest:
    timestamp = datetime(2026, 11, day, 10, tzinfo=timezone.utc)
    return MemoryIngestionRequest(
        external_message_id=external_id, conversation_id=conversation, sender=sender,
        message_timestamp=timestamp, text=source or body, language=language,
        analysis=AnalysisResult(
            source_message_id=external_id, sent_at=timestamp.date(), model="synthetic-fixture",
            think=False, summary=body, language=language, facts=[
                FactExtraction(text=body, evidence=body, entity_name=project,
                               entity_type="project" if project else None, source_message_id=external_id)
            ] if with_fact else [],
            timings=AnalysisTimings(llm_seconds=0, total_seconds=0, attempts=1),
        ),
    )


def diagnostic(event: str, **fields: object) -> None:
    """Emit only fixture content and synthetic storage identifiers."""
    print(json.dumps({"event": event, **fields}, ensure_ascii=False, default=str), flush=True)
