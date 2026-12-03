"""Historical import against migrated PostgreSQL and a private Qdrant server."""
import asyncio
import base64
from copy import deepcopy
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from qdrant_client import AsyncQdrantClient
from sqlalchemy import func, select, text

from app.api.v1 import dashboard
from app.core.config import get_settings
from app.core.exceptions import EmbeddingError
from app.database.models.historical_import import HistoricalBatch
from app.database.models.memory import FactRecord, MemoryAuditLog, SourceMessage, VectorOutbox
from app.database.postgres import get_session
from app.database.repositories.memory_repository import MemoryRepository
from app.database.repositories.webhook_dispatch_repository import claim_dispatch, finish_dispatch, store_inbound
from app.schemas.analysis import AnalysisResult, AnalysisTimings, FactExtraction, RawLLMResponse
from app.schemas.evolution import NormalizedEvolutionMessage
from app.schemas.historical_import import HistoryAccount, HistorySelection
from app.schemas.rag import RAGLLMResponse
from app.schemas.transcription import AudioInfo, LanguageDetection, TranscriptionResult, TranscriptionStatus, TranscriptionTimings
from app.services.evolution_message_service import EvolutionMessageService
from app.services.evolution_service import extract_evolution_messages
from app.services.historical_import import HistoricalImporter
from app.services.hybrid_retrieval_service import HybridRetrievalService
from app.services.memory_ingestion_service import MemoryIngestionService
from app.services.rag_service import RAGService
from tests.isolated.test_vector_recovery import adapters, qdrant_server, request
from tests.isolated.test_webhook_postgres import sessions

TENANT = "historical-tenant"
USER = "account-owner"
OWNER = "1001@s.whatsapp.net"
DIRECT = "1002@s.whatsapp.net"
SECOND = "1003@s.whatsapp.net"
LID = "2002@lid"
UNKNOWN = "2003@lid"
GROUP = "111-222@g.us"
CHATS = {DIRECT, SECOND, LID, UNKNOWN, GROUP}


def instant(day=1):
    return datetime(2025, 1, day, tzinfo=timezone.utc)


def provider_row(message_id, chat=DIRECT, *, outgoing=False, day=1, body="Synthetic field note"):
    return {
        "key": {"id": message_id, "remoteJid": chat, "fromMe": outgoing},
        "messageTimestamp": int(instant(day).timestamp()),
        "message": {"conversation": body},
    }


def selection(ids, chats=None):
    return HistorySelection(batch_id=uuid4(), conversations=chats or CHATS, message_ids=ids,
                            since=instant(), until=datetime(2026, 1, 1, tzinfo=timezone.utc))


async def analysis(req):
    facts = []
    if "büdcəsi" in req.text:
        facts.append(FactExtraction(text=req.text, evidence=req.text, entity_name="Kamera layihəsi",
                                    entity_type="project"))
    return AnalysisResult(sent_at=req.sent_at, model="qwen-stub", think=False, summary=req.text.strip(),
                          facts=facts, language="az",
                          timings=AnalysisTimings(llm_seconds=0, total_seconds=0, attempts=1))


def configure(client, tmp_path):
    components = adapters(client)
    settings = components.pop("settings").model_copy(update={
        "dashboard_tenant_id": TENANT, "dashboard_user_id": USER, "dashboard_access_token": "test-access",
        "evolution_instance_name": "synthetic", "evolution_allowed_chats": ",".join(sorted(CHATS)),
        "evolution_history_account": HistoryAccount(owner_jid=OWNER, conversations=CHATS,
                                                    aliases={LID: DIRECT}),
        "storage_temp_dir": str(tmp_path),
    })
    return settings, components


def transcript():
    return TranscriptionResult(
        status=TranscriptionStatus.OK, transcript="Synthetic audio transcript", segments=[],
        model="whisper-stub", duration=1.0, low_confidence=False,
        language="az", language_probability=0.98,
        language_detection=LanguageDetection(language="az", probability=0.98),
        audio=AudioInfo(duration=1.0, sample_rate=16000, channels=1, format_name="ogg", codec="opus", size_bytes=1),
        timings=TranscriptionTimings(preprocess_seconds=0, asr_seconds=0, total_seconds=0),
    )


@pytest_asyncio.fixture
async def qdrant_client(qdrant_server):
    client = AsyncQdrantClient(url=qdrant_server.url, api_key=qdrant_server.key,
                               timeout=3, check_compatibility=False)
    try:
        yield client
    finally:
        await client.close()


class Interrupted(Exception):
    pass


async def test_historical_batch_recovery_dashboard_and_rag(sessions, qdrant_client, tmp_path, monkeypatch):
    settings, components = configure(qdrant_client, tmp_path)
    adapter = SimpleNamespace(analyze=AsyncMock(side_effect=analysis),
                              analyze_transcription=AsyncMock(side_effect=analysis_from_audio))
    audio_model = SimpleNamespace(transcribe_file=AsyncMock(return_value=transcript()))

    def memory(session):
        return MemoryIngestionService(session, settings=settings, analysis_service=adapter, **components)

    def processor(session):
        return EvolutionMessageService(session, settings=settings, ingestion_service=memory(session),
                                       transcription_service=audio_model)

    rows = {f"m{i:03}": [provider_row(f"m{i:03}", [DIRECT, SECOND, GROUP][i % 3],
                                     outgoing=i % 2 == 0, day=1 + i % 20)] for i in range(100)}
    rows["m000"] = [provider_row("m000", body="Kamera layihəsinin büdcəsi 1000 manatdır")]
    rows["m001"].append(deepcopy(rows["m001"][0]))
    rows["m002"][0]["key"].update(fromMe=False, participant=SECOND)
    rows["m003"] = [provider_row("m003", LID, body="  original spaces  ")]
    rows["m003"][0]["key"]["remoteJidAlt"] = DIRECT
    rows["m004"] = [provider_row("m004", GROUP)]
    rows["m004"][0]["key"]["participant"] = UNKNOWN
    rows["m094"].append(provider_row("m094", SECOND, body="Conflicting variant"))
    rows["m095"] = [provider_row("m095", UNKNOWN)]
    rows["m096"][0]["message"] = {"audioMessage": {"ptt": True, "mimetype": "audio/ogg", "url": "stored"}}
    rows["m099"][0]["message"] = {"audioMessage": {"ptt": True, "mimetype": "audio/ogg"},
                                 "base64": base64.b64encode(b"synthetic audio bytes").decode()}
    rows["current"] = [provider_row("current", day=24, body="Kamera layihəsinin büdcəsi 3000 manatdır")]

    async def fetch(message_id):
        return rows[message_id]

    importer = HistoricalImporter(settings, sessions, fetch, processor)
    async with sessions() as db:
        legacy = await memory(db).ingest(TENANT, USER, request("evo:synthetic:m097", with_fact=False))
        await MemoryRepository(db).delete_message(TENANT, USER, legacy.source_message_id)
        # Emulate a pre-migration deletion audit that omitted the provider key.
        deletion = await db.scalar(select(MemoryAuditLog).where(
            MemoryAuditLog.target_id == legacy.source_message_id, MemoryAuditLog.action == "delete"))
        deletion.details = {}
        await db.commit()
        await memory(db).retry_pending_outbox(TENANT, USER, message_id=legacy.source_message_id)
        foreign = await memory(db).ingest("other-tenant", USER, request("evo:synthetic:m098", with_fact=False))
    newest = selection(["current"], {DIRECT})
    assert (await importer.apply(newest, (await importer.preview(newest)).approval_digest)).counts["imported"] == 1

    manifest = selection(list(reversed([f"m{i:03}" for i in range(100)])))
    preview = await importer.preview(manifest)
    async with sessions() as db:
        assert await db.scalar(select(func.count()).select_from(HistoricalBatch)) == 1
    assert preview.counts["candidate"] == 95
    assert preview.counts["media_unavailable"] == 1
    assert preview.counts["quarantined"] == 4
    outside = selection(["m006"]).model_copy(update={"since": instant(8)})
    assert (await importer.preview(outside)).items[0].reason == "variant_outside_date_range"
    rows["m003"][0]["key"]["remoteJidAlt"] = SECOND
    assert (await importer.preview(selection(["m003"]))).items[0].reason == "conflicting_conversation_alias"
    with pytest.raises(ValueError, match="preview_digest_mismatch"):
        await importer.apply(manifest, preview.approval_digest)
    rows["m003"][0]["key"]["remoteJidAlt"] = DIRECT
    assert audio_model.transcribe_file.await_count == 0

    def stop(index, total, result):
        if index == 17:
            raise Interrupted()

    with pytest.raises(Interrupted):
        await importer.apply(manifest, preview.approval_digest, stop)
    assert (await importer.status(manifest.batch_id)).counts["unprocessed"] == 83
    report = await importer.apply(manifest, preview.approval_digest)
    assert report.counts["imported"] == 95
    assert report.counts["quarantined"] == 4
    assert report.counts["media_unavailable"] == 1
    assert report.counts["failed"] == report.counts["vector_pending"] == 0
    assert audio_model.transcribe_file.await_count == 1
    results = {item.message_id: item for item in report.items}
    assert results["m096"].audio_metadata_present and not results["m096"].source_id
    assert results["m099"].media_status == "processed"
    duplicate = await importer.preview(selection(["m003"]))
    assert duplicate.items[0].status == "duplicate"
    assert results["m094"].reason == "conflicting_provider_records"
    assert results["m095"].reason == "unresolved_conversation_identity"
    assert results["m097"].reason == "previously_deleted"
    assert results["m098"].reason == "provider_id_already_reserved"

    async with sessions() as db:
        sources = {row.external_message_id.split(":")[-1]: row for row in await db.scalars(
            select(SourceMessage).filter_by(tenant_id=TENANT, user_id=USER))}
        assert len(sources) == 96
        assert sources["m003"].conversation_id == DIRECT
        assert sources["m003"].original_text == "  original spaces  "
        assert sources["m003"].source_metadata["provider_message_id"] == "m003"
        assert sources["m002"].sender == SECOND
        assert sources["m004"].sender == "unresolved_sender"
        assert sources["m004"].source_metadata["unresolved_sender_id"] == UNKNOWN
        assert sources["m006"].sender == OWNER
        assert sources["m006"].message_timestamp == instant(7)
        facts = (await db.scalars(select(FactRecord).filter_by(tenant_id=TENANT, user_id=USER)
                                  .order_by(FactRecord.observation_timestamp))).all()
        assert [fact.is_current for fact in facts] == [False, True]
        assert facts[0].valid_to == facts[1].valid_from == instant(24)
        assert await db.scalar(select(func.count()).select_from(VectorOutbox)
                               .filter_by(tenant_id=TENANT, user_id=USER, status="failed")) == 0

    async def fake_rag(**kwargs):
        return RAGLLMResponse(answer="Synthetic grounded result", answer_language="en",
                              used_citation_ids=["C1", "C2"], abstained=False, uncertainty_note=None), RawLLMResponse(
            content="", model="qwen-stub",
        ), 1

    def create_rag(db):
        retrieval = HybridRetrievalService(db, settings=settings, **components)
        return RAGService(db, settings=settings, retrieval_service=retrieval,
                          llm_service=SimpleNamespace(generate_structured=fake_rag, model_name="qwen-stub"))

    monkeypatch.setattr(dashboard, "RAGService", create_rag)
    import json
    from app.services.conversation_summary_service import ConversationSummaryService
    from app.services.dashboard_service import generate_summary
    from app.services.summary_jobs import SummaryJobManager, get_summary_jobs
    from tests.unit.test_summary_service import MemoryRedis

    seen_prompts = []

    async def fake_summary(*, user_prompt, schema_model, **kwargs):
        seen_prompts.append(user_prompt)
        if schema_model.__name__ == "LanguageReview":
            return schema_model.model_validate({"corrections": []}), None, 1
        if schema_model.__name__ == "GroundingReview":
            data = json.loads(user_prompt)
            return schema_model.model_validate({"reviews": [{
                "claim_id": data["claims"][0]["claim_id"], "supported": True, "language_ok": True,
                "witnesses": [{"citation_id": data["sources"][0]["citation_id"],
                               "excerpt": data["sources"][0]["text"].strip()}],
            }]}), None, 1
        return schema_model.model_validate({"sections": [{"kind": "topics", "points": [
            {"text": "Synthetic grounded point", "citation_ids": ["C1", "C9999"]},
        ]}]}), None, 1

    summarizer_llm = SimpleNamespace(generate_structured=fake_summary, model_name="qwen-stub")

    async def summary_runner(tenant, user, request, progress):
        async with sessions() as db:
            return await generate_summary(db, tenant, user, request, progress, settings,
                                          ConversationSummaryService(summarizer_llm, settings))

    jobs = SummaryJobManager(MemoryRedis(), settings, summary_runner)
    app = FastAPI()
    app.include_router(dashboard.router)
    app.dependency_overrides[get_summary_jobs] = lambda: jobs
    auth = settings

    async def db_dependency():
        async with sessions() as db:
            yield db

    app.dependency_overrides[get_session] = db_dependency
    app.dependency_overrides[get_settings] = lambda: auth
    headers = {"Authorization": "Bearer test-access"}
    path = "/api/v1/dashboard"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api:
        assert (await api.get(f"{path}/conversations")).status_code == 401
        listed = (await api.get(f"{path}/conversations", headers=headers)).json()
        assert {row["id"] for row in listed} == {DIRECT, SECOND, GROUP}
        messages = (await api.get(f"{path}/conversations/{DIRECT}/messages", headers=headers)).json()
        assert {row["outgoing"] for row in messages} == {True, False}
        summary = await api.post(f"{path}/summaries", json={"conversation_id": DIRECT}, headers=headers)
        assert summary.status_code == 200
        await asyncio.gather(*list(jobs._tasks))
        job = (await api.get(f"{path}/summaries/{summary.json()['id']}", headers=headers)).json()
        assert job["status"] == "completed", job
        summary_citations = job["result"]["citations"]
        assert len(summary_citations) == 1 and summary_citations[0]["conversation_id"] == DIRECT
        assert job["result"]["coverage"]["message_count"] == len(messages)
        assert "<MESSAGES>" in seen_prompts[0]
        assert (await api.get(f'{path}/messages/{summary_citations[0]["source_message_id"]}',
                              headers=headers)).status_code == 200
        query = {"question": "What is the camera project budget?", "conversation_id": DIRECT}
        result = await api.post(f"{path}/search", json=query, headers=headers)
        assert result.status_code == 200
        search = result.json()
        assert search["retrieval_metadata"]["qdrant_hits"] > 0
        citations = search["citations"]
        assert citations
        for citation in citations:
            assert citation["conversation_id"] == DIRECT
            assert citation["external_message_id"].startswith("evo:synthetic:")
            assert (await api.get(f'{path}/messages/{citation["source_message_id"]}', headers=headers)).status_code == 200
        assert (await api.get(f"{path}/messages/{foreign.source_message_id}", headers=headers)).status_code == 404

        auth = settings.model_copy(update={"dashboard_tenant_id": "other-tenant"})
        assert (await api.get(f"{path}/conversations/{DIRECT}/messages", headers=headers)).json() == []
        assert (await api.post(f"{path}/summaries", json={"conversation_id": DIRECT}, headers=headers)).status_code == 404
        assert (await api.post(f"{path}/search", json=query, headers=headers)).json()["citations"] == []
    foreign_importer = HistoricalImporter(auth, sessions, fetch, processor)
    with pytest.raises(ValueError, match="batch_not_found"):
        await foreign_importer.status(manifest.batch_id)


async def analysis_from_audio(tr, **kwargs):
    return await analysis(SimpleNamespace(text=tr.transcript, sent_at=kwargs["sent_at"]))


@pytest.mark.parametrize("conflicting", [False, True])
async def test_live_delivery_racing_history_has_one_writer(
    sessions, qdrant_client, tmp_path, conflicting,
):
    settings, components = configure(qdrant_client, tmp_path)
    analyzing = asyncio.Event()
    release = asyncio.Event()
    historical_row = provider_row("race")
    live_row = provider_row("race", body="Different live text") if conflicting else historical_row
    live = extract_evolution_messages(
        {"event": "messages.upsert", "instance": "synthetic", "data": live_row},
    )[0]

    async def gated(req):
        analyzing.set()
        await release.wait()
        return await analysis(req)

    def make_processor(session, analyze=gated):
        memory = MemoryIngestionService(session, settings=settings,
                                       analysis_service=SimpleNamespace(analyze=analyze), **components)
        return EvolutionMessageService(session, settings=settings, ingestion_service=memory)

    async def fetch(message_id):
        return [historical_row]

    plan = selection(["race"], {DIRECT})
    importer = HistoricalImporter(settings, sessions, fetch, make_processor)
    preview = await importer.preview(plan)
    task = asyncio.create_task(importer.apply(plan, preview.approval_digest))
    try:
        await asyncio.wait_for(analyzing.wait(), 5)
        async with sessions() as db:
            event_id = await store_inbound(
                db, provider="evolution", external_message_id="evo:synthetic:race",
                phone_number_id="evo:synthetic", wa_id=DIRECT, message_type="text",
                payload=live.model_dump(mode="json"),
            )
            assert event_id is not None
            assert await claim_dispatch(db, event_id) is None
            await db.commit()
        release.set()
        report = await asyncio.wait_for(task, 10)
    finally:
        release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async with sessions() as db:
        if conflicting:
            assert report.items[0].reason == "conflicting_live_webhook"
            await db.execute(text("UPDATE webhook_events SET updated_at=now()-interval '1 hour'"))
            await db.commit()
            claim, provider, payload = await claim_dispatch(db, event_id)
            assert provider == "evolution"
            await db.commit()
            await make_processor(db, analysis).process_message(
                NormalizedEvolutionMessage.model_validate(payload), claim=claim,
            )
            assert await finish_dispatch(db, claim, None) == "completed"
            await db.commit()
        else:
            assert report.counts["imported"] == 1
            assert await claim_dispatch(db, event_id) is None
        copies = (await db.scalars(select(SourceMessage).where(
            SourceMessage.external_message_id == "evo:synthetic:race",
        ))).all()
        assert len(copies) == 1
        assert copies[0].tenant_id == ("evolution:synthetic" if conflicting else TENANT)


async def test_cancelled_analysis_and_vector_retry(sessions, qdrant_client, tmp_path):
    settings, components = configure(qdrant_client, tmp_path)
    analysis_calls, embed_calls = 0, 0
    normal_embed = components["embedding_service"].embed_many

    async def analyze(req):
        nonlocal analysis_calls
        analysis_calls += 1
        if analysis_calls == 1:
            raise asyncio.CancelledError()
        return await analysis(req)

    async def embed(values):
        nonlocal embed_calls
        embed_calls += 1
        if embed_calls == 1:
            raise EmbeddingError("synthetic")
        return await normal_embed(values)

    components["embedding_service"].embed_many = embed

    def processor(session):
        memory = MemoryIngestionService(session, settings=settings,
                                       analysis_service=SimpleNamespace(analyze=analyze), **components)
        return EvolutionMessageService(session, settings=settings, ingestion_service=memory)

    async def fetch(message_id):
        return [provider_row(message_id)]

    importer = HistoricalImporter(settings, sessions, fetch, processor)
    plan = selection(["retry"], {DIRECT})
    digest = (await importer.preview(plan)).approval_digest
    with pytest.raises(asyncio.CancelledError):
        await importer.apply(plan, digest)
    assert (await importer.status(plan.batch_id)).counts["candidate"] == 1
    failed = await importer.apply(plan, digest)
    assert failed.counts["vector_pending"] == 1
    source_id = failed.items[0].source_id
    recovered = await importer.apply(plan, digest)
    assert recovered.counts["imported"] == 1
    assert recovered.items[0].source_id == source_id
    assert analysis_calls == embed_calls == 2
