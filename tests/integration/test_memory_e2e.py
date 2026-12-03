"""Isolated SQL → BGE-M3 → Qdrant → SQL/Qdrant lifecycle checks."""
import math
from time import perf_counter

import pytest
from sqlalchemy import select

from app.core.exceptions import MemoryNotFoundError, VectorStoreError
from app.database.models.memory import Entity, FactRecord, VectorOutbox
from app.database.repositories.qdrant_repository import QdrantMemoryRepository
from app.schemas.memory import SemanticSearchRequest
from app.services.embedding_service import EmbeddingService
from app.services.memory_ingestion_service import MemoryIngestionService
from app.services.memory_retrieval_service import MemoryRetrievalService
from tests.integration.e2e_support import diagnostic, memory_lab, message


async def test_bge_m3_multilingual_dimensions(memory_lab):
    start = perf_counter()
    embed = EmbeddingService(settings=memory_lab.settings)
    vecs = await embed.embed_many([
        "Nərgiz müqavilə və qiymət təklifi haqqında danışdı.",
        "We agreed on the project budget and delivery date.",
        "Договор подписан, платёж будет в пятницу.",
        "Salam Elçin, tomorrow client call var.",
    ])
    assert len(vecs) == 4
    for vector in vecs:
        assert len(vector) == 1024 and all(math.isfinite(value) for value in vector)
        assert math.isclose(sum(value * value for value in vector), 1.0, rel_tol=1e-4)
    diagnostic("embedding", model=embed.model_name, vectors=len(vecs), dimensions=1024,
               seconds=round(perf_counter() - start, 3))


async def test_ingestion_temporal_isolation_outbox_and_delete(memory_lab):
    lab = memory_lab
    session, tenant, user = lab.session, lab.tenant, lab.user
    options = {"settings": lab.settings, "qdrant_repo": lab.qdrant}
    ing = MemoryIngestionService(session, **options)
    ret = MemoryRetrievalService(session, **options)

    async def ingest(request):
        start = perf_counter()
        result = await ing.ingest(tenant, user, request)
        stored = await ret.get_by_message_id(tenant, user, result.source_message_id)
        assert stored.original_text == request.text
        facts = (await session.execute(select(FactRecord, Entity.canonical_name).outerjoin(
            Entity, (Entity.id == FactRecord.subject_entity_id) & (Entity.tenant_id == tenant)
                    & (Entity.user_id == user),
        ).where(FactRecord.tenant_id == tenant, FactRecord.user_id == user,
                FactRecord.source_message_id == result.source_message_id))).all()
        assert len(facts) == result.facts_stored
        diagnostic("ingestion", source_message_id=result.source_message_id,
                   persisted=stored.processing_status, vectors_synced=result.outbox_synced,
                   facts_superseded=result.facts_superseded,
                   facts=[{"text": row.value, "subject": subject, "predicate": row.predicate,
                           "confirmation_status": row.confirmation_status} for row, subject in facts],
                   seconds=round(perf_counter() - start, 3))
        return result

    proposal = message("proposal", "Atlas project budget is 15,000 AZN, pending approval.", 17,
                       project="Atlas", source="Atlas project budget is 15,000 AZN, pending approval. Delta Group ilə görüş.")
    proposal.analysis.people = ["Delta Group"]
    first = await ingest(proposal)
    assert first.status == "completed" and first.outbox_synced == first.outbox_total >= 3
    duplicate = await ing.ingest(tenant, user, proposal)
    assert duplicate.deduplicated and duplicate.source_message_id == first.source_message_id
    assert duplicate.outbox_total == 0
    assert (await ret.get_by_entity(tenant, user, "Delta Group"))["types"] == ["organization"]

    previous = await ingest(message("confirmed", "Atlas layihəsinin büdcəsi 16,000 AZN-dir.", 18,
                                    project="Atlas", language="az"))
    latest = await ingest(message("update", "Проект Atlas: утверждённый бюджет 18,000 AZN.", 19,
                                  project="Atlas", language="ru"))
    assert latest.facts_superseded == 1
    # Different projects and unidentified projects do not inherit the Atlas chain,
    # including unidentified budgets written by different contacts/conversations.
    other = await ingest(message("other", "Orion project budget is 22,000 AZN.", 20, project="Orion",
                                 conversation="orion-chat", sender="Orion fixture sender"))
    unnamed_a = await ingest(message("generic-a", "Project budget is 33,000 AZN.", 20, project="project"))
    unnamed_b = await ingest(message("generic-b", "Project budget is 55,000 AZN.", 21, project="project",
                                     conversation="orion-chat", sender="Orion fixture sender"))
    late_proposal = await ingest(message("late-proposal", "Atlas project budget is 19,000 AZN, not confirmed.", 22,
                                         project="Atlas"))
    assert all(row.facts_superseded == 0 for row in (other, unnamed_a, unnamed_b, late_proposal))

    history = await ret.get_facts_history(tenant, user, subject="Atlas")
    assert {row.source_message_id for row in history} == {
        first.source_message_id, previous.source_message_id, latest.source_message_id, late_proposal.source_message_id,
    }
    initial, before, current, pending = history
    assert initial.confirmation_status == pending.confirmation_status == "unconfirmed"
    assert initial.superseded_by_id is None and pending.superseded_by_id is None
    assert not before.is_current and before.superseded_by_id == current.id and before.valid_to == current.valid_from
    assert current.is_current and current.confirmation_status == "stated"
    assert [row.source_message_id for row in history if row.is_current and row.confirmation_status == "stated"] == [
        latest.source_message_id
    ]
    diagnostic("temporal_history", sources=[row.model_dump() for row in history])
    rows = (await session.scalars(select(FactRecord).where(
        FactRecord.tenant_id == tenant, FactRecord.user_id == user,
        FactRecord.source_message_id.in_([other.source_message_id, unnamed_a.source_message_id, unnamed_b.source_message_id]),
    ))).all()
    subjects = {row.source_message_id: row.subject_entity_id for row in rows}
    assert subjects[unnamed_a.source_message_id] is None and subjects[unnamed_b.source_message_id] is None
    assert subjects[other.source_message_id] is not None
    assert all(row.is_current and row.superseded_by_id is None for row in rows)

    hits = await ret.search_semantic(tenant, user, SemanticSearchRequest(
        query="Atlas layihəsinin büdcəsi nə qədərdir?", conversation_id="atlas-chat", limit=15,
    ))
    assert hits.hits and any(hit.source_message_id == str(latest.source_message_id) for hit in hits.hits)
    assert all(hit.conversation_id == "atlas-chat" for hit in hits.hits)
    diagnostic("semantic_retrieval", evidence=[hit.model_dump() for hit in hits.hits])
    for outside_tenant, outside_user in ((lab.other_tenant, user), (tenant, "unrelated_user")):
        assert (await ret.search_semantic(outside_tenant, outside_user, SemanticSearchRequest(query="Atlas"))).hits == []
        with pytest.raises(MemoryNotFoundError):
            await ret.get_by_message_id(outside_tenant, outside_user, first.source_message_id)
        with pytest.raises(MemoryNotFoundError):
            await ret.delete_message_memory(outside_tenant, outside_user, first.source_message_id)

    class FailingQdrant(QdrantMemoryRepository):
        async def upsert_points(self, points):
            raise VectorStoreError("simulated_outage")

    failing = MemoryIngestionService(session, settings=lab.settings,
                                    qdrant_repo=FailingQdrant(client=lab.client, settings=lab.settings))
    req = message("retry", "Договор подписан вчера в Москве.", 22, language="ru", with_fact=False)
    failed = await failing.ingest(tenant, user, req)
    assert failed.status == "partial_qdrant_pending" and failed.outbox_pending > 0
    condition = lab.points(source_message_id=str(failed.source_message_id))
    collection = lab.settings.qdrant_collection
    assert (await lab.client.count(collection, count_filter=condition, exact=True)).count == 0
    retry = await ing.retry_pending_outbox(tenant, user)
    assert retry.synced == failed.outbox_pending and retry.failed == 0
    assert (await ret.get_by_message_id(tenant, user, failed.source_message_id)).processing_status == "completed"
    old_points, _ = await lab.client.scroll(collection, scroll_filter=condition)
    assert len(old_points) == retry.synced
    updated = await ing.ingest(tenant, user, req.model_copy(update={"reprocess": True}))
    current_points, _ = await lab.client.scroll(collection, scroll_filter=condition)
    assert updated.source_message_id == failed.source_message_id
    assert len(current_points) == len(old_points) and not {p.id for p in current_points} & {p.id for p in old_points}
    diagnostic("outbox_recovery", source_message_id=failed.source_message_id, retry=retry.model_dump(),
               replaced_points=len(current_points))

    deleted = await ret.delete_message_memory(tenant, user, first.source_message_id)
    assert deleted.deleted_postgres and not deleted.qdrant_delete_pending and deleted.deleted_qdrant_points > 0
    with pytest.raises(MemoryNotFoundError):
        await ret.get_by_message_id(tenant, user, first.source_message_id)
    assert (await lab.client.count(collection, count_filter=lab.points(source_message_id=str(first.source_message_id)),
                                   exact=True)).count == 0
    assert not (await session.scalars(select(VectorOutbox).where(
        VectorOutbox.tenant_id == tenant, VectorOutbox.user_id == user, VectorOutbox.status != "synced",
    ))).all()
    diagnostic("deleted", result=deleted.model_dump())


async def test_real_analysis_reaches_scoped_memory(memory_lab):
    lab = memory_lab
    start = perf_counter()
    example = "The approved budget for the Atlas project is 42,000 AZN."
    request = message("real-analysis", example, 23).model_copy(update={"analysis": None, "think": False})
    ingestion = MemoryIngestionService(lab.session, qdrant_repo=lab.qdrant, settings=lab.settings)
    outcome = await ingestion.ingest(lab.tenant, lab.user, request)
    rows = (await lab.session.execute(select(FactRecord, Entity.canonical_name).join(
        Entity, (Entity.id == FactRecord.subject_entity_id) & (Entity.tenant_id == lab.tenant)
                & (Entity.user_id == lab.user),
    ).where(FactRecord.tenant_id == lab.tenant, FactRecord.user_id == lab.user,
            FactRecord.source_message_id == outcome.source_message_id))).all()
    assert outcome.status == "completed" and outcome.outbox_synced == outcome.outbox_total >= 3
    assert any("atlas" in name.casefold() and row.predicate == "budget" and "42000" in
               "".join(c for c in row.value if c.isdigit()) and row.confirmation_status == "stated"
               for row, name in rows)
    assert all(row.evidence.rstrip(".").casefold() in example.casefold() for row, _ in rows)
    diagnostic("real_analysis", model=lab.settings.ollama_model, source_message_id=outcome.source_message_id,
               persisted=outcome.status, vectors_synced=outcome.outbox_synced,
               facts=[{"text": row.value, "subject": name, "predicate": row.predicate,
                       "confirmation_status": row.confirmation_status} for row, name in rows],
               seconds=round(perf_counter() - start, 3))
