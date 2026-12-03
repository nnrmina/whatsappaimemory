"""Cover durable acceptance, redelivery, retry limits and replay fencing."""
import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from qdrant_client import AsyncQdrantClient
from sqlalchemy import select, text

from app.database.models.memory import SourceMessage, VectorOutbox
from app.database.models.whatsapp import WebhookEvent
from app.database.repositories.webhook_dispatch_repository import (
    claim_dispatch, finish_dispatch, reserve_due_dispatches,
)
from app.database.repositories.webhook_repository import WEBHOOK_MAX_ATTEMPTS, reserve_memory_delete
from app.schemas.evolution import NormalizedEvolutionMessage
from app.schemas.whatsapp import InboundWhatsAppEvent
from app.services import webhook_dispatch
from app.services.memory_ingestion_service import MemoryIngestionService
from app.services.memory_retrieval_service import MemoryRetrievalService
from app.workers import ingestion_worker
from tests.isolated.test_vector_recovery import adapters, request
from tests.isolated.test_webhook_postgres import sessions  # noqa: F401


def event(provider="whatsapp"):
    now = datetime.now(timezone.utc)
    if provider == "evolution":
        return NormalizedEvolutionMessage(
            external_message_id="job", instance="instance", chat_id="chat", from_me=False,
            direction="inbound", message_type="text", text="synthetic", message_timestamp=now,
            raw_message_key={},
        )
    return InboundWhatsAppEvent(
        external_message_id="job", phone_number_id="phone", wa_id="contact",
        message_type="text", text="synthetic", message_timestamp=now,
    )


async def make_due(sessions, event_id, *, expire=False):
    async with sessions() as session:
        if expire:
            await session.execute(text("""
                UPDATE webhook_events SET lease_expires_at=clock_timestamp()-interval '1 second'
                WHERE id=:id
            """), {"id": event_id})
        await session.execute(text("""
            UPDATE webhook_events SET dispatch_after=clock_timestamp()-interval '1 second',
                updated_at=clock_timestamp()-interval '1 minute' WHERE id=:id
        """), {"id": event_id})
        await session.commit()


@pytest.mark.parametrize("provider", ["whatsapp", "evolution"])
async def test_lost_publication_is_redispatched_once(sessions, monkeypatch, provider):
    monkeypatch.setattr(webhook_dispatch, "get_sessionmaker", lambda: sessions)
    monkeypatch.setattr(ingestion_worker, "get_sessionmaker", lambda: sessions)
    handler = AsyncMock(return_value={"status": "processed"})
    monkeypatch.setattr(ingestion_worker, "WhatsAppMessageService",
                        lambda session: SimpleNamespace(process_event=handler))
    monkeypatch.setattr(ingestion_worker, "EvolutionMessageService",
                        lambda session: SimpleNamespace(process_message=handler))
    incoming = event(provider)
    event_id = await webhook_dispatch.persist_inbound(incoming)
    assert event_id and await webhook_dispatch.persist_inbound(incoming) is None
    assert await ingestion_worker._reserve_webhook_dispatches() == []

    async def dispatch_reservation():
        async with sessions() as session:
            ids = await reserve_due_dispatches(session)
            await session.commit()
            return ids

    # First reservation never reaches the broker. A second sweep can publish it again.
    await make_due(sessions, event_id)
    assert await dispatch_reservation() == [event_id]
    assert await dispatch_reservation() == []
    await make_due(sessions, event_id)
    left, right = await asyncio.gather(dispatch_reservation(), dispatch_reservation())
    assert left + right == [event_id]

    first, second = await asyncio.gather(
        ingestion_worker._run_dispatch(event_id), ingestion_worker._run_dispatch(event_id),
    )
    assert {first[0], second[0]} == {"completed", "not_claimed"}
    handler.assert_awaited_once()
    async with sessions() as session:
        row = await session.get(WebhookEvent, event_id)
        assert row.status == "completed" and row.attempt_count == 1
        assert row.dispatch_payload is None
        assert row.dispatch_after is None


async def test_attempt_budget_is_shared_across_deliveries(sessions, monkeypatch):
    monkeypatch.setattr(webhook_dispatch, "get_sessionmaker", lambda: sessions)
    monkeypatch.setattr(ingestion_worker, "get_sessionmaker", lambda: sessions)
    handler = AsyncMock(side_effect=RuntimeError("synthetic payload must not enter error state"))
    monkeypatch.setattr(ingestion_worker, "WhatsAppMessageService",
                        lambda session: SimpleNamespace(process_event=handler))
    event_id = await webhook_dispatch.persist_inbound(event())
    for attempt in range(1, WEBHOOK_MAX_ATTEMPTS + 1):
        status, count, _ = await ingestion_worker._run_dispatch(event_id)
        assert count == attempt
        if attempt < WEBHOOK_MAX_ATTEMPTS:
            assert status == "failed"
            assert (await ingestion_worker._run_dispatch(event_id))[0] == "not_claimed"
            await make_due(sessions, event_id)
            assert await ingestion_worker._reserve_webhook_dispatches() == [event_id]
        else:
            assert status == "exhausted"

    assert (await ingestion_worker._run_dispatch(event_id))[0] == "not_claimed"
    assert await ingestion_worker._reserve_webhook_dispatches() == []
    assert handler.await_count == WEBHOOK_MAX_ATTEMPTS
    async with sessions() as session:
        row = await session.get(WebhookEvent, event_id)
        assert row.status == "exhausted" and row.error_code == "RuntimeError"
        assert row.dispatch_payload is None and row.processing_token is None


async def test_final_abandoned_lease_is_terminal(sessions, monkeypatch):
    monkeypatch.setattr(webhook_dispatch, "get_sessionmaker", lambda: sessions)
    monkeypatch.setattr(ingestion_worker, "get_sessionmaker", lambda: sessions)
    event_id = await webhook_dispatch.persist_inbound(event())
    claims = []
    for _ in range(WEBHOOK_MAX_ATTEMPTS):
        async with sessions() as session:
            claim, _, _ = await claim_dispatch(session, event_id)
            claims.append(claim)
            await session.commit()
        await make_due(sessions, event_id, expire=True)
    assert await ingestion_worker._reserve_webhook_dispatches() == []
    async with sessions() as session:
        assert await finish_dispatch(session, claims[-1], None) is None
        row = await session.get(WebhookEvent, event_id)
        assert row.status == "exhausted" and row.error_code == "lease_expired"
        assert row.dispatch_payload is None


async def test_reclaimed_ingestion_cannot_restore_deleted_source(sessions, monkeypatch):
    monkeypatch.setattr(webhook_dispatch, "get_sessionmaker", lambda: sessions)
    event_id = await webhook_dispatch.persist_inbound(event())
    client = AsyncQdrantClient(":memory:")
    try:
        deps = adapters(client)
        req = request("job")
        async with sessions() as session:
            first, _, _ = await claim_dispatch(session, event_id)
            await session.commit()
            ing = MemoryIngestionService(session, **deps)
            result = await ing.ingest("tenant", "user", req, webhook_claim=first)
            await MemoryRetrievalService(session, **deps).delete_message_memory(
                "tenant", "user", result.source_message_id,
            )
        await make_due(sessions, event_id, expire=True)
        async with sessions() as session:
            second, _, _ = await claim_dispatch(session, event_id)
            await session.commit()
            replay = await MemoryIngestionService(session, **deps).ingest(
                "tenant", "user", req, webhook_claim=second,
            )
            assert replay.deduplicated and replay.status == "deleted"
            assert replay.source_message_id == result.source_message_id
            assert await session.scalar(select(SourceMessage.id)) is None
    finally:
        await client.close()


async def test_webhook_delete_reservation_survives_only_a_commit(sessions, monkeypatch):
    monkeypatch.setattr(webhook_dispatch, "get_sessionmaker", lambda: sessions)
    event_id = await webhook_dispatch.persist_inbound(event())
    async with sessions() as session:
        first, _, _ = await claim_dispatch(session, event_id)
        await session.commit()
        assert await reserve_memory_delete(session, first)
        await session.rollback()
        assert await reserve_memory_delete(session, first)
        await session.commit()
    await make_due(sessions, event_id, expire=True)
    async with sessions() as session:
        second, _, _ = await claim_dispatch(session, event_id)
        assert not await reserve_memory_delete(session, second)


async def test_beat_recovers_jobs_after_redis_loses_queue(sessions, monkeypatch, tmp_path):
    """Run a real worker and Beat scheduler on a fresh Unix-socket Redis broker."""
    import os
    from pathlib import Path
    from time import perf_counter

    from celery.beat import Scheduler
    from celery.contrib.testing.worker import start_worker
    from redis.asyncio import Redis
    from redis.exceptions import ConnectionError as RedisConnectionError

    binary = os.environ.get("ISOLATED_TEST_REDIS_BINARY")
    if not binary:
        pytest.skip("ISOLATED_TEST_REDIS_BINARY is not set")
    if not Path(binary).is_absolute() or not os.access(binary, os.X_OK):
        pytest.fail("ISOLATED_TEST_REDIS_BINARY must be an absolute executable file")

    socket_path = tmp_path / "redis.sock"
    app = ingestion_worker.celery_app
    monkeypatch.setitem(app.conf, "broker_url", f"redis+socket://{socket_path}")
    monkeypatch.setitem(app.conf, "beat_schedule", {
        "recover-inbound-webhooks": app.conf.beat_schedule["recover-inbound-webhooks"],
    })
    monkeypatch.setattr(webhook_dispatch, "get_sessionmaker", lambda: sessions)
    monkeypatch.setattr(ingestion_worker, "get_sessionmaker", lambda: sessions)
    handler = AsyncMock(return_value={"status": "processed"})
    monkeypatch.setattr(ingestion_worker, "WhatsAppMessageService",
                        lambda session: SimpleNamespace(process_event=handler))
    monkeypatch.setattr(ingestion_worker, "EvolutionMessageService",
                        lambda session: SimpleNamespace(process_message=handler))

    loop = asyncio.get_running_loop()

    def run_in_test_loop(work):
        return asyncio.run_coroutine_threadsafe(work, loop).result(timeout=10)

    monkeypatch.setattr(ingestion_worker, "run_in_worker_loop", run_in_test_loop)
    redis = Redis(unix_socket_path=str(socket_path))

    async def start_redis():
        process = await asyncio.create_subprocess_exec(
            binary, "--port", "0", "--unixsocket", str(socket_path), "--unixsocketperm", "700",
            "--save", "", "--appendonly", "no", cwd=tmp_path,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            async with asyncio.timeout(8):
                while process.returncode is None:
                    try:
                        if await redis.ping():
                            return process
                    except RedisConnectionError:
                        pass
                    await asyncio.sleep(.05)
            pytest.fail(f"Private Redis exited with code {process.returncode}")
        except BaseException:
            await stop_redis(process)
            raise

    async def stop_redis(process):
        if process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=5)
            except TimeoutError:
                process.kill()
                await process.wait()
        await redis.connection_pool.disconnect()

    process = await start_redis()
    try:
        sent = await webhook_dispatch.persist_inbound(event())
        sent_at = perf_counter()
        assert await asyncio.to_thread(ingestion_worker.publish_inbound, sent)
        assert await redis.llen(app.conf.task_default_queue) == 1
        await stop_redis(process)
        during_outage = await webhook_dispatch.persist_inbound(event("evolution"))
        assert not await asyncio.to_thread(ingestion_worker.publish_inbound, during_outage)

        process = await start_redis()
        ready_at = perf_counter()
        assert await redis.llen(app.conf.task_default_queue) == 0
        worker = start_worker(app, perform_ping_check=False, pool="solo", shutdown_timeout=8)
        await asyncio.to_thread(worker.__enter__)
        scheduler = Scheduler(app=app)
        try:
            async with asyncio.timeout(60):
                while True:
                    delay = await asyncio.to_thread(scheduler.tick)
                    async with sessions() as session:
                        count = len((await session.scalars(select(WebhookEvent.id).where(
                            WebhookEvent.id.in_([sent, during_outage]),
                            WebhookEvent.status == "completed", WebhookEvent.dispatch_payload.is_(None),
                        ))).all())
                    if count == 2:
                        break
                    await asyncio.sleep(max(0.05, min(delay, 0.25)))
        finally:
            completed_at = perf_counter()
            await asyncio.to_thread(scheduler.close)
            await asyncio.to_thread(worker.__exit__, None, None, None)
        assert handler.await_count == 2
        print(f"PERF queued_ack_to_completion_ms={(completed_at - sent_at) * 1000:.2f} "
              f"broker_ready_to_completion_ms={(completed_at - ready_at) * 1000:.2f} jobs=2")
    finally:
        await stop_redis(process)
        await redis.aclose()


async def test_downgrade_preserves_queued_payload_and_checks_new_schema(sessions, monkeypatch):
    from sqlalchemy import inspect
    from sqlalchemy.exc import DBAPIError

    from tests.isolated.test_webhook_postgres import run_revision

    monkeypatch.setattr(webhook_dispatch, "get_sessionmaker", lambda: sessions)
    event_id = await webhook_dispatch.persist_inbound(event())
    async with sessions() as session:
        connection = await session.connection()

        def check_schema(sync_connection):
            schema = inspect(sync_connection)
            for model in (WebhookEvent, VectorOutbox):
                columns = {column["name"] for column in schema.get_columns(model.__tablename__)}
                assert columns == set(model.__table__.columns.keys())
            assert not schema.get_foreign_keys("vector_outbox")

        await connection.run_sync(check_schema)
        with pytest.raises(DBAPIError, match="Drain durable recovery work"):
            async with connection.begin_nested():
                await connection.run_sync(run_revision, "c02fa123d9ab_durable_recovery", "downgrade")
        assert (await session.get(WebhookEvent, event_id)).dispatch_payload["text"] == "synthetic"
