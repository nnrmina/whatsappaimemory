"""Real PostgreSQL lease tests, restricted to the designated test database."""
import asyncio
import importlib
import os
import uuid
from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy import select, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from alembic.migration import MigrationContext
from alembic.operations import Operations

from app.core.config import Settings
from app.core.exceptions import EmbeddingError
from app.database.models.memory import FactRecord, SourceMessage, VectorOutbox
from app.database.models.whatsapp import WhatsAppContact
from app.database.repositories.evolution_contact_repository import (
    EvolutionContactConflict, resolve_evolution_contact,
)
from app.database.repositories.memory_repository import MemoryRepository
from app.database.repositories.webhook_repository import (
    LeaseLost, claim_webhook, finish_webhook, heartbeat_webhook, lock_for_memory_write, reserve_reply,
)
from app.schemas.analysis import AnalysisResult, AnalysisTimings, FactExtraction
from app.schemas.memory import MemoryIngestionRequest
from app.schemas.whatsapp import InboundWhatsAppEvent
from app.schemas.evolution import NormalizedEvolutionMessage
from app.schemas.transcription import AudioInfo, LanguageDetection, TranscriptionResult, TranscriptionStatus, TranscriptionTimings
from app.services.memory_ingestion_service import MemoryIngestionService
from app.services.whatsapp_message_service import WhatsAppMessageService
from app.services.evolution_message_service import EvolutionMessageService


def run_revision(connection, revision_name, operation):
    """Apply the repository's real revision operations to this isolated schema."""
    revision = importlib.import_module(f"migrations.versions.{revision_name}")
    previous = revision.op
    revision.op = Operations(MigrationContext.configure(connection))
    try:
        getattr(revision, operation)()
    finally:
        revision.op = previous


@pytest_asyncio.fixture
async def sessions():
    raw = os.environ.get("ISOLATED_TEST_DATABASE_URL")
    if not raw:
        pytest.skip("ISOLATED_TEST_DATABASE_URL is not set")
    url = make_url(raw)
    target = (url.port, url.database, url.username)
    targets = {(55432, "wam_e2e", "wam_e2e"), (55432, "whatsapp_memory_test", "wam_test"),
               (55433, "whatsapp_memory_test", "wam_test")}
    if (url.drivername != "postgresql+asyncpg" or url.host != "127.0.0.1"
            or url.query or target not in targets):
        pytest.fail("Refusing database URL outside the designated isolated test database")
    admin = create_async_engine(url)
    schema = "wam_test_" + uuid.uuid4().hex
    created = False
    try:
        async with admin.begin() as connection:
            identity = (await connection.execute(text("SELECT current_database(), current_user"))).one()
            if tuple(identity) != target[1:]:
                raise RuntimeError("Unexpected database identity")
            if target[1] == "wam_e2e":
                assert (await connection.execute(text("SELECT version_num FROM public.alembic_version"))).scalars().all() == [
                    "90ea1ab42861"
                ]
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        created = True
        engine = create_async_engine(url, connect_args={"server_settings": {"search_path": schema}})
        try:
            async with engine.begin() as connection:
                for revision in (
                    "f1405fee8bc7_phase4_memory_schema",
                    "38652143029b_phase6_whatsapp_tables",
                    "0e4a18f14f01_entity_facts",
                    "81f03d4f5b62_webhook_lease",
                    "b17c1eb91d4a_reply_attempt",
                    "c02fa123d9ab_durable_recovery",
                    "90ea1ab42861_historical_import",
                ):
                    await connection.run_sync(run_revision, revision, "upgrade")
            yield async_sessionmaker(engine, expire_on_commit=False)
        finally:
            await engine.dispose()
    finally:
        try:
            if created:
                async with admin.begin() as connection:
                    identity = (await connection.execute(text("SELECT current_database(), current_user"))).one()
                    if tuple(identity) != target[1:]:
                        raise RuntimeError("Unexpected database identity during cleanup")
                    await connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        finally:
            await admin.dispose()


async def test_claim_heartbeat_reclaim_and_fencing(sessions):
    async with sessions() as session:
        first = await claim_webhook(session, external_message_id="m1", phone_number_id="p", wa_id="w", message_type="text")
        assert first is not None
        await session.commit()
    async with sessions() as session:
        assert await claim_webhook(session, external_message_id="m1", phone_number_id="p", wa_id="w", message_type="text") is None
        assert await heartbeat_webhook(session, first)
        await session.commit()
    async with sessions() as session:
        await session.execute(text("UPDATE webhook_events SET lease_expires_at=clock_timestamp()-interval '1 second'"))
        await session.commit()
    async with sessions() as session:
        second = await claim_webhook(session, external_message_id="m1", phone_number_id="p", wa_id="w", message_type="text")
        assert second and second.token != first.token and second.attempt == 2
        await session.commit()
    async with sessions() as session:
        assert not await heartbeat_webhook(session, first)
        with pytest.raises(LeaseLost):
            await lock_for_memory_write(session, first)
        await session.rollback()
        await lock_for_memory_write(session, second)
        assert await finish_webhook(session, second, "completed")
        await session.commit()


async def test_parallel_claim_has_one_winner(sessions):
    async def attempt():
        async with sessions() as session:
            result = await claim_webhook(session, external_message_id="parallel", phone_number_id="p", wa_id="w", message_type="text")
            await session.commit()
            return result
    claims = await asyncio.gather(attempt(), attempt())
    assert sum(claim is not None for claim in claims) == 1


async def test_reply_reservation_survives_reclaim(sessions):
    async with sessions() as session:
        first = await claim_webhook(session, external_message_id="reply", phone_number_id="p", wa_id="w", message_type="text")
        assert first is not None
        await session.commit()
        assert await reserve_reply(session, first)
        await session.commit()
        await session.execute(text("UPDATE webhook_events SET lease_expires_at=clock_timestamp()-interval '1 second' WHERE external_message_id='reply'"))
        await session.commit()
        second = await claim_webhook(session, external_message_id="reply", phone_number_id="p", wa_id="w", message_type="text")
        assert second is not None
        await session.commit()
        assert not await reserve_reply(session, second)
        await session.commit()


async def test_concurrent_entity_history_and_tenant_isolation(sessions):
    async def persist(external_id, project, amount, day, tenant="tenant"):
        sentence = f"{project} layihəsinin büdcəsi {amount} manatdır"
        request = MemoryIngestionRequest(
            external_message_id=external_id, conversation_id="chat", sender="sender", text=sentence,
            message_timestamp=datetime(2026, 1, day, tzinfo=timezone.utc),
        )
        analysis = AnalysisResult(
            sent_at=date(2026, 1, day), model="test", think=False, summary=sentence,
            facts=[FactExtraction(text=sentence, evidence=sentence, entity_name=f"{project} layihəsi", entity_type="project")],
            timings=AnalysisTimings(llm_seconds=0, total_seconds=0, attempts=1),
        )
        async with sessions() as session:
            await MemoryRepository(session).persist_extraction(
                tenant_id=tenant, user_id="user", req=request, analysis=analysis,
                original_text=sentence, transcription_text=None,
            )
            await session.commit()

    await asyncio.gather(persist("camera-late", "Kamera", 25000, 3),
                         persist("camera-early", "Kamera", 20000, 1),
                         persist("other-project", "WhatsApp", 35000, 2),
                         persist("other-tenant", "Kamera", 90000, 4, "other"))
    async with sessions() as session:
        rows = (await session.execute(select(FactRecord).order_by(FactRecord.observation_timestamp))).scalars().all()
        camera = [row for row in rows if row.tenant_id == "tenant" and row.subject == "kamera layihəsi"]
        assert len(camera) == 2
        assert [row.version for row in camera] == [1, 2]
        assert [row.is_current for row in camera] == [False, True]
        assert camera[0].superseded_by_id == camera[1].id
        assert all(row.is_current for row in rows if row not in camera)


async def test_migration_round_trip_preserves_legacy_webhook(sessions):
    """Exercise actual Alembic operations exclusively inside the disposable schema."""
    async with sessions() as session:
        connection = await session.connection()
        fk_names = (await session.execute(text("""
            SELECT conname FROM pg_constraint
            WHERE conrelid='facts'::regclass AND contype='f'
        """))).scalars().all()
        assert "fk_facts_subject_entity" in fk_names
        source_id, fact_id = uuid.uuid4(), uuid.uuid4()
        await session.execute(text("""
            INSERT INTO source_messages
              (id, tenant_id, user_id, external_message_id, conversation_id, sender, message_type,
               message_timestamp, processing_status, source_metadata)
            VALUES (:id, 't', 'u', 'original', 'chat', 'sender', 'text', now(), 'completed', '{}')
        """), {"id": source_id})
        await session.execute(text("""
            INSERT INTO facts
              (id, tenant_id, user_id, source_message_id, subject, predicate, value,
               confirmation_status, evidence, observation_timestamp, is_current, version)
            VALUES (:id, 't', 'u', :source, 'legacy', 'budget', '123', 'stated', '123', now(), true, 1)
        """), {"id": fact_id, "source": source_id})
        await connection.run_sync(run_revision, "c02fa123d9ab_durable_recovery", "downgrade")
        await connection.run_sync(run_revision, "b17c1eb91d4a_reply_attempt", "downgrade")
        await connection.run_sync(run_revision, "81f03d4f5b62_webhook_lease", "downgrade")
        await connection.run_sync(run_revision, "0e4a18f14f01_entity_facts", "downgrade")
        column_exists = await session.scalar(text("""
            SELECT EXISTS (SELECT 1 FROM information_schema.columns
              WHERE table_schema=current_schema() AND table_name='facts'
                AND column_name='subject_entity_id')
        """))
        assert not column_exists
        assert await session.scalar(text("SELECT value FROM facts WHERE id=:id"), {"id": fact_id}) == "123"
        await session.execute(text("""
            INSERT INTO webhook_events (id, external_message_id, phone_number_id, wa_id, message_type, status)
            VALUES (:id, 'legacy', 'p', 'w', 'text', 'processing')
        """), {"id": uuid.uuid4()})
        await connection.run_sync(run_revision, "0e4a18f14f01_entity_facts", "upgrade")
        await connection.run_sync(run_revision, "81f03d4f5b62_webhook_lease", "upgrade")
        await connection.run_sync(run_revision, "b17c1eb91d4a_reply_attempt", "upgrade")
        await connection.run_sync(run_revision, "c02fa123d9ab_durable_recovery", "upgrade")
        fk_names = (await session.execute(text("""
            SELECT conname FROM pg_constraint
            WHERE conrelid='facts'::regclass AND contype='f'
        """))).scalars().all()
        assert "fk_facts_subject_entity" in fk_names
        fact = (await session.execute(text("SELECT value, subject_entity_id FROM facts WHERE id=:id"),
                                      {"id": fact_id})).one()
        assert tuple(fact) == ("123", None)
        row = (await session.execute(text("""
            SELECT status, processing_token, lease_expires_at, attempt_count, reply_attempted
            FROM webhook_events WHERE external_message_id='legacy'
        """))).one()
        assert tuple(row) == ("processing", None, None, 0, True)
        assert await claim_webhook(session, external_message_id="legacy", phone_number_id="p", wa_id="w", message_type="text") is None
        await session.execute(text("UPDATE webhook_events SET updated_at=clock_timestamp()-interval '2 hours' WHERE external_message_id='legacy'"))
        assert await claim_webhook(session, external_message_id="legacy", phone_number_id="p", wa_id="w", message_type="text") is not None
        await session.commit()


async def test_text_pipelines_with_mocked_external_services(sessions):
    settings = Settings(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None,
                        whatsapp_access_token="", whatsapp_phone_number_id="",
                        whatsapp_reply_on_ingest=False, evolution_require_allowed_chats=False,
                        evolution_instance_name="instance")
    sentence = "Kamera layihəsinin büdcəsi 20000 manatdır"
    analysis = AnalysisResult(sent_at=date(2026, 1, 1), model="mock", think=False, summary=sentence,
                              facts=[FactExtraction(text=sentence, evidence=sentence,
                                                    entity_name="Kamera layihəsi", entity_type="project")],
                              timings=AnalysisTimings(llm_seconds=0, total_seconds=0, attempts=1))
    async def embed_many(values):
        return [[1.0, 0.0] for _ in values]
    qdrant = SimpleNamespace(ensure_collection=AsyncMock(), upsert_points=AsyncMock())
    embed = SimpleNamespace(embed_many=embed_many)
    analyzer = SimpleNamespace(analyze=AsyncMock(return_value=analysis))
    instant = datetime(2026, 1, 1, tzinfo=timezone.utc)
    async with sessions() as session:
        ingestion = MemoryIngestionService(session, analysis_service=analyzer, embedding_service=embed,
                                           qdrant_repo=qdrant, settings=settings)
        wa = WhatsAppMessageService(session, wa_client=object(), transcription_service=object(),
                                    ingestion_service=ingestion, rag_service=object(), retrieval_service=object(),
                                    settings=settings)
        event = InboundWhatsAppEvent(external_message_id="wa-1", phone_number_id="phone", wa_id="contact",
                                     message_type="text", text=sentence, message_timestamp=instant)
        assert (await wa.process_event(event))["status"] == "ingested_text"
        assert (await wa.process_event(event))["status"] == "duplicate"
        evo = EvolutionMessageService(session, evo_client=object(), transcription_service=object(),
                                      ingestion_service=ingestion, settings=settings)
        message = NormalizedEvolutionMessage(external_message_id="evo-1", instance="instance",
                                             chat_id="1001@s.whatsapp.net", from_me=False,
                                             direction="inbound", message_type="text", text=sentence,
                                             message_timestamp=instant, raw_message_key={})
        assert (await evo.process_message(message))["status"] == "ingested_text"
        assert (await evo.process_message(message))["status"] == "duplicate"
        assert len((await session.execute(select(SourceMessage))).scalars().all()) == 2
        outbox = (await session.execute(select(VectorOutbox))).scalars().all()
        assert outbox and all(item.status == "synced" for item in outbox)
        assert qdrant.upsert_points.await_count == 2


async def test_memory_commit_outbox_outage_and_recovery(sessions):
    settings = Settings(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None)
    sentence = "Kamera layihəsinin büdcəsi 20000 manatdır"
    analysis = AnalysisResult(sent_at=date(2026, 1, 1), model="mock", think=False, summary=sentence,
                              facts=[FactExtraction(text=sentence, evidence=sentence,
                                                    entity_name="Kamera layihəsi", entity_type="project")],
                              timings=AnalysisTimings(llm_seconds=0, total_seconds=0, attempts=1))
    request = MemoryIngestionRequest(external_message_id="outbox-retry", conversation_id="c", sender="s",
                                     text=sentence, analysis=analysis,
                                     message_timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc))
    failing = True
    async def embed_many(values):
        if failing:
            raise EmbeddingError("mock outage")
        return [[1.0, 0.0] for _ in values]
    qdrant = SimpleNamespace(ensure_collection=AsyncMock(), upsert_points=AsyncMock())
    async with sessions() as session:
        service = MemoryIngestionService(session, analysis_service=object(),
                                         embedding_service=SimpleNamespace(embed_many=embed_many),
                                         qdrant_repo=qdrant, settings=settings)
        result = await service.ingest("tenant", "user", request)
        assert result.status == "partial_qdrant_pending" and result.outbox_pending > 0
    async with sessions() as session:
        assert len((await session.execute(select(SourceMessage))).scalars().all()) == 1
        items = (await session.execute(select(VectorOutbox))).scalars().all()
        point_ids = {item.point_id for item in items}
        assert items and all(item.status == "failed" for item in items)
        failing = False
        service = MemoryIngestionService(session, analysis_service=object(),
                                         embedding_service=SimpleNamespace(embed_many=embed_many),
                                         qdrant_repo=qdrant, settings=settings)
        first = await service.retry_pending_outbox("tenant", "user", limit=1)
        assert first.synced == 1 and first.failed == 0
        message = (await session.execute(select(SourceMessage))).scalar_one()
        assert message.processing_status == "partial_qdrant_pending"
        retried = await service.retry_pending_outbox("tenant", "user")
        assert retried.synced == len(items) - 1 and retried.failed == 0
        assert message.processing_status == "completed"
        assert {item.point_id for item in items} == point_ids
        assert all(item.status == "synced" for item in items)


async def test_failure_before_memory_commit_rolls_back(sessions):
    settings = Settings(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None)
    sentence = "Kamera layihəsinin büdcəsi 20000 manatdır"
    analysis = AnalysisResult(sent_at=date(2026, 1, 1), model="mock", think=False, summary=sentence,
                              timings=AnalysisTimings(llm_seconds=0, total_seconds=0, attempts=1))
    request = MemoryIngestionRequest(external_message_id="rollback", conversation_id="c", sender="s",
                                     text=sentence, analysis=analysis,
                                     message_timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc))
    async with sessions() as session:
        service = MemoryIngestionService(session, analysis_service=object(), embedding_service=object(),
                                         qdrant_repo=object(), settings=settings)
        persist = service._repo.persist_extraction
        async def fail_after_flush(**kwargs):
            await persist(**kwargs)
            raise RuntimeError("simulated failure before commit")
        service._repo.persist_extraction = fail_after_flush
        with pytest.raises(RuntimeError, match="before commit"):
            await service.ingest("tenant", "user", request)
        await session.rollback()
    async with sessions() as session:
        assert not (await session.execute(select(SourceMessage))).scalars().all()
        assert not (await session.execute(select(VectorOutbox))).scalars().all()


async def test_voice_pipelines_with_mocked_external_services(sessions, tmp_path):
    settings = Settings(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None,
                        whatsapp_access_token="", whatsapp_phone_number_id="", whatsapp_reply_on_ingest=False,
                        evolution_require_allowed_chats=False, evolution_instance_name="instance",
                        storage_temp_dir=str(tmp_path))
    sentence = "Kamera layihəsinin büdcəsi 20000 manatdır"
    analysis = AnalysisResult(sent_at=date(2026, 1, 1), model="mock", think=False, summary=sentence,
                              facts=[FactExtraction(text=sentence, evidence=sentence,
                                                    entity_name="Kamera layihəsi", entity_type="project")],
                              timings=AnalysisTimings(llm_seconds=0, total_seconds=0, attempts=1))
    transcript = TranscriptionResult(
        status=TranscriptionStatus.OK, language="az", language_probability=0.99,
        language_detection=LanguageDetection(language="az", detected_code="az", probability=0.99, supported=True),
        transcript=sentence, segments=[], model="mock-asr", duration=1.0, low_confidence=False,
        audio=AudioInfo(format_name="ogg", codec="opus", duration=1, sample_rate=16000, channels=1, size_bytes=1),
        timings=TranscriptionTimings(preprocess_seconds=0, asr_seconds=0, total_seconds=0),
    )
    async def embed_many(values):
        return [[1.0, 0.0] for _ in values]
    qdrant = SimpleNamespace(ensure_collection=AsyncMock(), upsert_points=AsyncMock())
    analyzer = SimpleNamespace(analyze_transcription=AsyncMock(return_value=analysis))
    asr = SimpleNamespace(transcribe_file=AsyncMock(return_value=transcript))
    wa_client = SimpleNamespace(download_media=AsyncMock(), send_text_message=AsyncMock())
    evo_client = SimpleNamespace(download_voice_media=AsyncMock())
    instant = datetime(2026, 1, 1, tzinfo=timezone.utc)
    async with sessions() as session:
        ingestion = MemoryIngestionService(session, analysis_service=analyzer,
                                           embedding_service=SimpleNamespace(embed_many=embed_many),
                                           qdrant_repo=qdrant, settings=settings)
        wa = WhatsAppMessageService(session, wa_client=wa_client, transcription_service=asr,
                                    ingestion_service=ingestion, rag_service=object(), retrieval_service=object(),
                                    settings=settings)
        event = InboundWhatsAppEvent(external_message_id="wa-voice", phone_number_id="phone", wa_id="contact",
                                     message_type="voice", media_id="media", message_timestamp=instant)
        assert (await wa.process_event(event))["status"] == "ingested_voice"
        evo = EvolutionMessageService(session, evo_client=evo_client, transcription_service=asr,
                                      ingestion_service=ingestion, settings=settings)
        message = NormalizedEvolutionMessage(external_message_id="evo-voice", instance="instance",
                                             chat_id="1001@s.whatsapp.net", from_me=False,
                                             direction="inbound", message_type="voice", message_timestamp=instant,
                                             raw_message_key={"id": "evo-voice"})
        assert (await evo.process_message(message))["status"] == "ingested_voice"
        messages = (await session.execute(select(SourceMessage))).scalars().all()
        assert len(messages) == 2 and all(item.transcription_text == sentence for item in messages)
        assert qdrant.upsert_points.await_count == 2
        wa_client.send_text_message.assert_not_awaited()
        assert not list(tmp_path.iterdir())


async def test_evolution_concurrent_first_contact_and_legacy_scope_collision(sessions):
    phone = "1001@s.whatsapp.net"
    group = "1001@g.us"
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    later = datetime(2025, 1, 10, tzinfo=timezone.utc)
    account = "evo:synthetic-account"

    async def resolve(jid, at):
        async with sessions() as session:
            scope = await resolve_evolution_contact(
                session, phone_key=account, canonical_jid=jid, equivalent_jids=frozenset({jid}),
                default_tenant="synthetic-owner", inbound_at=at, display_name="Fixture",
            )
            await session.commit()
            return scope

    first, concurrent = await asyncio.gather(resolve(phone, start), resolve(phone, later))
    assert first == concurrent
    group_scope = await resolve(group, None)
    assert group_scope.user_id != first.user_id
    async with sessions() as session:
        contacts = {contact.wa_id: contact for contact in (await session.scalars(select(WhatsAppContact))).all()}
        assert len(contacts) == 2 and contacts[phone].last_inbound_at == later
        assert contacts[group].last_inbound_at is None
        for contact in contacts.values():
            contact.user_id = "wa:1001"
        await session.commit()
    with pytest.raises(EvolutionContactConflict, match="legacy_contact_scope_collision"):
        await resolve(phone, start)
