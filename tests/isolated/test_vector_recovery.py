"""Exercise vector recovery against a private Qdrant server and an isolated SQL schema."""
import asyncio
import math
import os
import secrets
import socket
import statistics
import uuid
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from qdrant_client import AsyncQdrantClient
from sqlalchemy import select

from app.core.config import Settings
from app.core.exceptions import MemoryNotFoundError
from app.database.models.memory import FactRecord, SourceMessage, VectorOutbox
from app.database.repositories.qdrant_repository import QdrantMemoryRepository
from app.schemas.analysis import AnalysisResult, AnalysisTimings, FactExtraction
from app.schemas.memory import MemoryIngestionRequest, SemanticSearchRequest
from app.services.memory_ingestion_service import MemoryIngestionService
from app.services.memory_retrieval_service import MemoryRetrievalService
from app.workers import ingestion_worker
from tests.isolated.test_webhook_postgres import sessions  # noqa: F401


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class LocalQdrant:
    """Own the process, its private storage and an ephemeral loopback endpoint."""

    def __init__(self, binary: Path, directory: Path) -> None:
        self.binary = binary
        self.directory = directory
        self.port, self.grpc_port = _port(), _port()
        while self.grpc_port == self.port:
            self.grpc_port = _port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.key = secrets.token_hex(24)
        self.process: asyncio.subprocess.Process | None = None

    async def start(self) -> None:
        env = {
            "PATH": os.defpath,
            "QDRANT__SERVICE__HOST": "127.0.0.1",
            "QDRANT__SERVICE__HTTP_PORT": str(self.port),
            "QDRANT__SERVICE__GRPC_PORT": str(self.grpc_port),
            "QDRANT__SERVICE__API_KEY": self.key,
            "QDRANT__SERVICE__MAX_WORKERS": "2",
            "QDRANT__STORAGE__PERFORMANCE__MAX_SEARCH_THREADS": "2",
            "QDRANT__TELEMETRY_DISABLED": "true",
            "QDRANT__LOG_LEVEL": "ERROR",
        }
        with (self.directory / "server.log").open("ab") as log:
            self.process = await asyncio.create_subprocess_exec(
                str(self.binary), cwd=self.directory, env=env, stdout=log, stderr=log,
            )
        async with httpx.AsyncClient(base_url=self.url, trust_env=False, timeout=0.3) as client:
            async with asyncio.timeout(15):
                while self.process.returncode is None:
                    try:
                        unauthenticated = await client.get("/collections")
                        authenticated = await client.get("/collections", headers={"api-key": self.key})
                        if unauthenticated.status_code in {401, 403} and authenticated.status_code == 200:
                            return
                    except httpx.TransportError:
                        pass
                    await asyncio.sleep(0.05)
        pytest.fail(f"Private Qdrant exited with code {self.process.returncode}; see its test log")

    async def stop(self) -> None:
        if self.process is not None and self.process.returncode is None:
            self.process.terminate()
            try:
                await asyncio.wait_for(self.process.wait(), timeout=8)
            except TimeoutError:
                self.process.kill()
                await self.process.wait()


@pytest_asyncio.fixture
async def qdrant_server(tmp_path):
    binary = os.environ.get("ISOLATED_TEST_QDRANT_BINARY")
    if not binary:
        pytest.skip("ISOLATED_TEST_QDRANT_BINARY is not set")
    path = Path(binary)
    if not path.is_absolute() or not path.is_file() or not os.access(path, os.X_OK):
        pytest.fail("ISOLATED_TEST_QDRANT_BINARY must be an absolute executable file")
    server = LocalQdrant(path, tmp_path)
    try:
        await server.start()
        yield server
    finally:
        await server.stop()


def request(external_id: str, day: int = 1, with_fact: bool = True) -> MemoryIngestionRequest:
    timestamp = datetime(2026, 1, day, tzinfo=timezone.utc)
    sentence = f"Kamera layihəsinin büdcəsi {day * 1000} manatdır"
    return MemoryIngestionRequest(
        external_message_id=external_id, conversation_id="chat", sender="test", text=sentence,
        message_timestamp=timestamp, language="az", analysis=AnalysisResult(
            sent_at=timestamp.date(), model="mock", think=False,
            summary=f"Summary {external_id}", language="az",
            facts=[FactExtraction(text=sentence, evidence=sentence, entity_name="Kamera layihəsi",
                                  entity_type="project")] if with_fact else [],
            timings=AnalysisTimings(llm_seconds=0, total_seconds=0, attempts=1),
        ),
    )


async def _embed_many(texts):
    return [[1.0, 0.0] for _ in texts]


def adapters(client):
    settings = Settings(
        _env_file=None, postgres_db="unused", postgres_user="unused", postgres_password="unused",
        embedding_dim=2, qdrant_collection=f"isolated_{uuid.uuid4().hex}",
    )
    repo = QdrantMemoryRepository(client=client, settings=settings)
    embedding = SimpleNamespace(
        model_name="stub", embed_many=_embed_many, embed_one=AsyncMock(return_value=[1.0, 0.0]),
    )
    return {"settings": settings, "qdrant_repo": repo, "embedding_service": embedding}


async def test_delete_and_reprocess_across_qdrant_server_restart(sessions, qdrant_server, monkeypatch):
    client = AsyncQdrantClient(
        url=qdrant_server.url, api_key=qdrant_server.key, timeout=1, check_compatibility=False,
        trust_env=False,
    )
    try:
        deps = adapters(client)
        collection = deps["settings"].qdrant_collection
        async with sessions() as session:
            ing = MemoryIngestionService(session, **deps)
            started = perf_counter()
            warmed = await ing.ingest("perf", "user", request("warmup", with_fact=False))
            cold_ms = (perf_counter() - started) * 1000
            assert warmed.outbox_synced == 2
            times = []
            for index in range(20):
                started = perf_counter()
                result = await ing.ingest("perf", "user", request(f"bench-{index}", with_fact=False))
                times.append((perf_counter() - started) * 1000)
                assert result.outbox_synced == 2
            p95 = sorted(times)[math.ceil(len(times) * .95) - 1]
            print(f"PERF ingest n={len(times)} p50_ms={statistics.median(times):.2f} "
                  f"p95_ms={p95:.2f} msg_per_s={len(times) * 1000 / sum(times):.2f} cold_ms={cold_ms:.2f}")

            original = await ing.ingest("tenant", "user", request("original", 1))
            newer = await ing.ingest("tenant", "user", request("newer", 2))
            other = await ing.ingest("tenant", "other-user", request("original", 1))
            old_points = (await session.scalars(select(VectorOutbox.point_id).where(
                VectorOutbox.source_message_id == newer.source_message_id,
            ))).all()
            assert len(old_points) == 3

        await qdrant_server.stop()
        async with sessions() as session:
            ing = MemoryIngestionService(session, **deps)
            retr = MemoryRetrievalService(session, **deps)
            reprocess = request("newer", 3, with_fact=False).model_copy(update={"reprocess": True})
            changed = await ing.ingest("tenant", "user", reprocess)
            assert changed.source_message_id == newer.source_message_id
            assert changed.outbox_pending == 5
            facts = (await session.scalars(select(FactRecord).where(
                FactRecord.tenant_id == "tenant", FactRecord.user_id == "user",
            ))).all()
            assert len(facts) == 1 and facts[0].source_message_id == original.source_message_id
            assert facts[0].is_current and facts[0].version == 1 and facts[0].valid_to is None
            source = await session.get(SourceMessage, newer.source_message_id)
            assert source.original_text == request("newer", 2).text
            assert source.message_timestamp.day == 2
            with pytest.raises(MemoryNotFoundError):
                await retr.delete_message_memory("tenant", "other-user", original.source_message_id)
            await session.rollback()
            deleted = await retr.delete_message_memory("tenant", "user", original.source_message_id)
            assert deleted.deleted_postgres and deleted.qdrant_delete_pending

        started = perf_counter()
        await qdrant_server.start()
        ready = perf_counter()
        async def private_qdrant_ready():
            await client.get_collections()
            return True

        monkeypatch.setattr(ingestion_worker, "check_qdrant", private_qdrant_ready)
        monkeypatch.setattr(ingestion_worker, "get_sessionmaker", lambda: sessions)
        monkeypatch.setattr(ingestion_worker, "MemoryIngestionService",
                            lambda session: MemoryIngestionService(session, **deps))
        async with sessions() as session:
            assert (await client.count(collection, exact=True)).count == 51
            retr = MemoryRetrievalService(session, **deps)
            search = await retr.search_semantic("tenant", "user", SemanticSearchRequest(query="budget"))
            assert search.hits == []
            assert await ingestion_worker._recover_vectors() == 6
            assert await ingestion_worker._recover_vectors() == 0
            assert (await client.count(collection, exact=True)).count == 47
            recovery_ms = (perf_counter() - ready) * 1000
            print(f"PERF qdrant_ready_to_verified_recovery_ms={recovery_ms:.2f} "
                  f"qdrant_restart_ms={(ready - started) * 1000:.2f} operations=6")
            assert not await client.retrieve(collection, [str(pid) for pid in old_points])
            search = await retr.search_semantic("tenant", "user", SemanticSearchRequest(query="budget"))
            assert {hit.source_message_id for hit in search.hits} == {str(newer.source_message_id)}
            other_search = await retr.search_semantic("tenant", "other-user", SemanticSearchRequest(query="budget"))
            assert {hit.source_message_id for hit in other_search.hits} == {str(other.source_message_id)}
            repeated = await retr.delete_message_memory("tenant", "user", original.source_message_id)
            assert not repeated.qdrant_delete_pending and repeated.deleted_qdrant_points == 3
    finally:
        await client.close()


async def test_reprocess_rollback_preserves_vectors_and_derived_rows(sessions):
    client = AsyncQdrantClient(":memory:")
    try:
        deps = adapters(client)
        async with sessions() as session:
            service = MemoryIngestionService(session, **deps)
            await service.ingest("tenant", "user", request("rollback"))
            collection = deps["settings"].qdrant_collection
            points_before, _ = await client.scroll(collection)
            persist = service._repo.persist_extraction

            async def fail_before_commit(**kwargs):
                await persist(**kwargs)
                raise RuntimeError("abort reprocess")

            service._repo.persist_extraction = fail_before_commit
            with pytest.raises(RuntimeError, match="abort reprocess"):
                await service.ingest("tenant", "user", request("rollback", with_fact=False).model_copy(
                    update={"reprocess": True},
                ))
            await session.rollback()
            points_after, _ = await client.scroll(collection)
            assert [point.id for point in points_after] == [point.id for point in points_before]
            assert await session.scalar(select(FactRecord.id))
            statuses = (await session.scalars(select(VectorOutbox.operation))).all()
            assert statuses == ["upsert"] * 3
    finally:
        await client.close()


async def test_delete_waits_for_inflight_upsert(sessions):
    client = AsyncQdrantClient(":memory:")
    release = asyncio.Event()
    started = asyncio.Event()
    try:
        deps = adapters(client)
        qdrant = deps["qdrant_repo"]
        upsert = qdrant.upsert_points

        async def gated_upsert(points):
            started.set()
            await release.wait()
            await upsert(points)

        qdrant.upsert_points = gated_upsert

        async def ingest():
            async with sessions() as session:
                return await MemoryIngestionService(session, **deps).ingest("tenant", "user", request("race"))

        async def delete(message_id):
            async with sessions() as session:
                return await MemoryRetrievalService(session, **deps).delete_message_memory(
                    "tenant", "user", message_id,
                )

        async with asyncio.TaskGroup() as group:
            ingestion = group.create_task(ingest())
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
                async with sessions() as session:
                    message_id = await session.scalar(select(SourceMessage.id).where(
                        SourceMessage.tenant_id == "tenant", SourceMessage.user_id == "user",
                    ))
                deletion = group.create_task(delete(message_id))
                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(asyncio.shield(deletion), timeout=.1)
            finally:
                release.set()

        assert ingestion.result().outbox_synced == 3
        assert deletion.result().deleted_qdrant_points == 3
        assert (await client.count(deps["settings"].qdrant_collection, exact=True)).count == 0
        async with sessions() as session:
            rows = (await session.scalars(select(VectorOutbox))).all()
            assert [(row.operation, row.status) for row in rows] == [("delete_message", "synced")]
    finally:
        await client.close()
