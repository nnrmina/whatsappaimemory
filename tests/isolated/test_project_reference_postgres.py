"""Real SQL persistence checks for same-message project references."""
from datetime import date, datetime, timezone

import pytest
from sqlalchemy import select

from app.database.models.memory import Entity, FactRecord, SourceMessage
from app.database.repositories.memory_repository import MemoryRepository
from app.schemas.analysis import AnalysisResult, AnalysisTimings, FactExtraction
from app.schemas.memory import MemoryIngestionRequest
from tests.isolated.test_webhook_postgres import sessions  # noqa: F401


@pytest.mark.parametrize(("named", "first", "generic", "second", "ambiguous"), [
    ("Kamera layihəsi", "Kamera layihəsinin büdcəsi 20 manatdır", "Layihə",
     "Layihə büdcəsi 25 manatdır", "Alpha layihəsinin büdcəsi 30 manatdır"),
    ("Camera project", "The Camera project budget is 20", "project",
     "The project budget is 25", "The Alpha project budget is 30"),
    ("Проект Камера", "Проект Камера бюджет 20", "Проект",
     "Проект бюджет 25", "Проект Альфа бюджет 30"),
])
async def test_project_reference_temporal_history_and_isolation(sessions, named, first, generic, second, ambiguous):
    async def persist(tenant, external, source, facts):
        request = MemoryIngestionRequest(
            external_message_id=external, conversation_id="chat", sender="sender",
            text=source, message_timestamp=datetime(2026, 11, 20, tzinfo=timezone.utc),
        )
        analysis = AnalysisResult(
            sent_at=date(2026, 11, 20), model="mock", think=False, summary=source,
            facts=facts, timings=AnalysisTimings(llm_seconds=0, total_seconds=0, attempts=1),
        )
        async with sessions() as session:
            await MemoryRepository(session).persist_extraction(
                tenant_id=tenant, user_id="user", req=request, analysis=analysis,
                original_text=source, transcription_text=None,
            )
            await session.commit()

    source = first + ". " + second + "."
    facts = [
        FactExtraction(text=first, evidence=first, entity_name=named, entity_type="project"),
        FactExtraction(text=second, evidence=second, entity_name=generic, entity_type="project"),
    ]
    await persist("tenant-a", "a", source, facts)
    await persist("tenant-b", "b", source, facts)
    ambiguous_source = first + ". " + ambiguous + ". " + second + "."
    await persist("tenant-c", "c", ambiguous_source, facts)

    async with sessions() as session:
        entities = (await session.scalars(select(Entity))).all()
        assert len(entities) == 3
        assert all(entity.canonical_name == named for entity in entities)
        rows = (await session.scalars(select(FactRecord).order_by(FactRecord.created_at, FactRecord.id))).all()
        for tenant in ("tenant-a", "tenant-b"):
            scoped = [row for row in rows if row.tenant_id == tenant]
            assert len(scoped) == 2 and scoped[0].subject_entity_id == scoped[1].subject_entity_id
            assert sorted(row.version for row in scoped) == [1, 2]
            assert sum(row.is_current for row in scoped) == 1
            assert {row.evidence for row in scoped} == {first, second}
        assert next(row for row in rows if row.tenant_id == "tenant-a").subject_entity_id != next(
            row for row in rows if row.tenant_id == "tenant-b"
        ).subject_entity_id
        unresolved = next(row for row in rows if row.tenant_id == "tenant-c" and row.evidence == second)
        assert unresolved.subject_entity_id is None
        stored = (await session.scalars(select(SourceMessage).where(SourceMessage.tenant_id == "tenant-a"))).one()
        assert stored.original_text == source
