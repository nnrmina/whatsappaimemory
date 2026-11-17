"""Integration tests against real local PostgreSQL, Qdrant, and Ollama bge-m3."""
import math
import uuid
from datetime import date, datetime, timezone

import httpx
import pytest
from sqlalchemy import text

from app.core.config import Settings
from app.core.exceptions import MemoryNotFoundError, VectorStoreError
from app.database.postgres import get_engine, get_sessionmaker
from app.database.qdrant import get_qdrant
from app.database.repositories.qdrant_repository import QdrantMemoryRepository
from app.schemas.analysis import (
    ActionItemExtraction,
    AnalysisResult,
    AnalysisTimings,
    EvidenceItem,
    FactExtraction,
)
from app.schemas.memory import MemoryIngestionRequest, SemanticSearchRequest
from app.services.embedding_service import EmbeddingService
from app.services.memory_ingestion_service import MemoryIngestionService
from app.services.memory_retrieval_service import MemoryRetrievalService


def _infra_ready() -> bool:
    try:
        r_qd = httpx.get("http://localhost:6333/collections", timeout=2.0)
        r_ol = httpx.get("http://localhost:11434/api/tags", timeout=2.0)
        if r_qd.status_code != 200 or r_ol.status_code != 200:
            return False
        models = {m.get("name", "") for m in r_ol.json().get("models", [])}
        return "bge-m3:latest" in models
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _infra_ready(), reason="Local Qdrant or Ollama bge-m3 not available")


def _analysis(
    msg_id: str,
    summary: str,
    lang: str,
    *,
    people: list[str] | None = None,
    orgs: list[str] | None = None,
    facts: list[tuple[str, str]] | None = None,
    decisions: list[tuple[str, str]] | None = None,
    actions: list[tuple[str, str | None, str | None, str]] | None = None,
) -> AnalysisResult:
    return AnalysisResult(
        source_message_id=msg_id,
        sent_at=date(2026, 11, 17),
        model="qwen3:14b",
        think=True,
        summary=summary,
        language=lang,
        people=people or [],
        organizations=orgs or [],
        facts=[
            FactExtraction(text=t, confirmation_status="stated", evidence=ev, source_message_id=msg_id)
            for t, ev in (facts or [])
        ],
        decisions=[
            EvidenceItem(text=t, evidence=ev, source_message_id=msg_id) for t, ev in (decisions or [])
        ],
        action_items=[
            ActionItemExtraction(
                task=task, assignee=ass, due_iso=due, evidence=ev, source_message_id=msg_id
            )
            for task, ass, due, ev in (actions or [])
        ],
        timings=AnalysisTimings(llm_seconds=1.0, total_seconds=1.0, attempts=1),
    )


async def _cleanup(tenant_id: str) -> None:
    async with get_sessionmaker()() as s:
        await s.execute(text("DELETE FROM memory_audit_logs WHERE tenant_id = :t"), {"t": tenant_id})
        await s.execute(text("DELETE FROM source_messages WHERE tenant_id = :t"), {"t": tenant_id})
        await s.execute(text("DELETE FROM entities WHERE tenant_id = :t"), {"t": tenant_id})
        await s.commit()


async def test_bge_m3_multilingual_dimensions():
    embed = EmbeddingService()
    vecs = await embed.embed_many([
        "Nərgiz müqavilə və qiymət təklifi haqqında danışdı.",
        "We agreed on the project budget and delivery date.",
        "Договор подписан, платёж будет в пятницу.",
        "Salam Elçin, tomorrow client call var.",
    ])
    assert len(vecs) == 4
    for v in vecs:
        assert len(v) == 1024
        assert all(math.isfinite(x) for x in v)
        assert math.isclose(sum(x * x for x in v), 1.0, rel_tol=1e-4)


async def test_ingestion_temporal_isolation_outbox_and_delete():
    # Reset cached asyncpg/qdrant singletons bound to any previous test event loop
    get_engine.cache_clear()
    get_sessionmaker.cache_clear()
    get_qdrant.cache_clear()

    tenant_a = f"t_a_{uuid.uuid4().hex[:8]}"
    tenant_b = f"t_b_{uuid.uuid4().hex[:8]}"
    user_1 = "u_1"

    try:
        async with get_sessionmaker()() as session:
            ing = MemoryIngestionService(session)
            ret = MemoryRetrievalService(session)

            # 1. Ingest message with misclassified "Delta Group" in people + unconfirmed Nov 17 budget
            req1 = MemoryIngestionRequest(
                external_message_id="wamid_1",
                conversation_id="conv_proj",
                sender="Nərgiz",
                message_type="text",
                text="Project budget is 15,000 AZN, pending approval. Delta Group ilə görüş.",
                message_timestamp=datetime(2026, 11, 17, 10, 0, tzinfo=timezone.utc),
                language="az",
                analysis=_analysis(
                    "wamid_1",
                    "Layihə büdcəsi 15,000 AZN-dir, təsdiq gözləyir.",
                    "az",
                    people=["Nərgiz", "Delta Group"],  # Delta Group must become organization
                    facts=[("Project budget is 15,000 AZN, pending approval.", "Project budget is 15,000 AZN, pending approval.")],
                    actions=[("Qiymət təklifini göndər", "Nərgiz", "2026-11-20", "Delta Group ilə görüş.")],
                ),
            )
            res1 = await ing.ingest(tenant_a, user_1, req1)
            assert res1.status == "completed"
            assert res1.outbox_synced == res1.outbox_total >= 3

            # Duplicate external_message_id must be idempotent
            dup = await ing.ingest(tenant_a, user_1, req1)
            assert dup.deduplicated is True and dup.source_message_id == res1.source_message_id

            # Entity type guard check
            ent_res = await ret.get_by_entity(tenant_a, user_1, "Delta Group")
            assert ent_res["found"] is True and ent_res["types"] == ["organization"]

            # 2. Temporal update: Nov 18 stated -> Nov 19 stated (supersedes Nov 18, preserves both)
            req2 = MemoryIngestionRequest(
                external_message_id="wamid_2",
                conversation_id="conv_proj",
                sender="Nərgiz",
                message_type="text",
                text="Project budget is 16,000 AZN.",
                message_timestamp=datetime(2026, 11, 18, 10, 0, tzinfo=timezone.utc),
                language="en",
                analysis=_analysis(
                    "wamid_2", "Project budget is 16,000 AZN.", "en",
                    facts=[("Project budget is 16,000 AZN.", "Project budget is 16,000 AZN.")],
                ),
            )
            await ing.ingest(tenant_a, user_1, req2)

            req3 = MemoryIngestionRequest(
                external_message_id="wamid_3",
                conversation_id="conv_proj",
                sender="Nərgiz",
                message_type="text",
                text="Project budget is now 18,000 AZN and approved.",
                message_timestamp=datetime(2026, 11, 19, 10, 0, tzinfo=timezone.utc),
                language="en",
                analysis=_analysis(
                    "wamid_3", "Project budget is now 18,000 AZN and approved.", "en",
                    facts=[("Project budget is now 18,000 AZN and approved.", "Project budget is now 18,000 AZN and approved.")],
                ),
            )
            res3 = await ing.ingest(tenant_a, user_1, req3)
            assert res3.facts_superseded >= 1

            all_facts = await ret.get_facts_history(tenant_a, user_1, subject="project", current_only=False)
            assert len(all_facts) == 3
            curr_facts = await ret.get_facts_history(tenant_a, user_1, subject="project", current_only=True)
            assert any("18,000" in f.value for f in curr_facts)
            assert any(f.is_current is False and f.superseded_by_id is not None for f in all_facts)

            # 3. Multilingual semantic search (AZ query finding EN/AZ records)
            hits = await ret.search_semantic(
                tenant_a, user_1, SemanticSearchRequest(query="layihə büdcəsi nə qədərdir?", limit=5)
            )
            assert len(hits.hits) >= 1

            # 4. Cross-tenant isolation (Tenant B sees nothing & cannot delete Tenant A)
            hits_b = await ret.search_semantic(
                tenant_b, user_1, SemanticSearchRequest(query="layihə büdcəsi", limit=5)
            )
            assert hits_b.hits == []
            with pytest.raises(MemoryNotFoundError):
                await ret.get_by_message_id(tenant_b, user_1, res1.source_message_id)
            with pytest.raises(MemoryNotFoundError):
                await ret.delete_message_memory(tenant_b, user_1, res1.source_message_id)

            # 5. Simulated Qdrant failure -> partial_qdrant_pending -> outbox retry recovery
            class FailingQdrant(QdrantMemoryRepository):
                async def upsert_points(self, points):
                    raise VectorStoreError("simulated_outage")

            ing_fail = MemoryIngestionService(session, qdrant_repo=FailingQdrant())
            req4 = MemoryIngestionRequest(
                external_message_id="wamid_4",
                conversation_id="conv_proj",
                sender="Rəşad",
                message_type="text",
                text="Договор подписан вчера в Москве.",
                message_timestamp=datetime(2026, 11, 19, 12, 0, tzinfo=timezone.utc),
                language="ru",
                analysis=_analysis("wamid_4", "Договор подписан в Москве.", "ru"),
            )
            res4 = await ing_fail.ingest(tenant_a, user_1, req4)
            assert res4.status == "partial_qdrant_pending" and res4.outbox_pending > 0

            retry_res = await ing.retry_pending_outbox(tenant_a, user_1)
            assert retry_res.synced == res4.outbox_pending and retry_res.failed == 0
            msg4 = await ret.get_by_message_id(tenant_a, user_1, res4.source_message_id)
            assert msg4.processing_status == "completed"

            # 6. Reprocessing without duplicates + full deletion (PG + Qdrant)
            req4_re = req4.model_copy(update={"reprocess": True})
            res4_re = await ing.ingest(tenant_a, user_1, req4_re)
            assert res4_re.source_message_id == res4.source_message_id

            del_res = await ret.delete_message_memory(tenant_a, user_1, res1.source_message_id)
            assert del_res.deleted_postgres is True
            with pytest.raises(MemoryNotFoundError):
                await ret.get_by_message_id(tenant_a, user_1, res1.source_message_id)
    finally:
        q = QdrantMemoryRepository()
        # Clean up Qdrant points for test tenants
        from qdrant_client.models import FieldCondition, Filter, MatchValue
        for t in (tenant_a, tenant_b):
            await get_qdrant().delete(
                collection_name=Settings(
                    postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None
                ).qdrant_collection,
                points_selector=Filter(must=[FieldCondition(key="tenant_id", match=MatchValue(value=t))]),
                wait=True,
            )
        await _cleanup(tenant_a)
        await _cleanup(tenant_b)
