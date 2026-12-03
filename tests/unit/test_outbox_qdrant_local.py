"""Exercise idempotent retry against Qdrant's isolated in-memory implementation."""
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import PointStruct

from app.core.config import Settings
from app.core.exceptions import VectorStoreError
from app.database.models.memory import VectorOutbox
from app.database.repositories.qdrant_repository import QdrantMemoryRepository
from app.services.memory_ingestion_service import MemoryIngestionService


async def test_lost_qdrant_response_retries_same_point():
    settings = Settings(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None,
                        qdrant_collection="isolated_outbox_test", embedding_dim=2)
    client = AsyncQdrantClient(":memory:")
    try:
        repo = QdrantMemoryRepository(client=client, settings=settings)
        attempts = 0

        async def upsert_with_lost_response(points):
            nonlocal attempts
            attempts += 1
            await repo.upsert_points(points)
            if attempts == 1:
                raise VectorStoreError("simulated lost response")

        service = object.__new__(MemoryIngestionService)
        service._qdrant = SimpleNamespace(ensure_collection=repo.ensure_collection,
                                         upsert_points=upsert_with_lost_response)
        service._embed = SimpleNamespace(embed_many=AsyncMock(return_value=[[1.0, 0.0]]))
        item = VectorOutbox(point_id=uuid.uuid4(), operation="upsert", text_to_embed="example",
                            payload={"tenant_id": "test", "user_id": "test"}, status="pending", attempts=0)
        message = SimpleNamespace(processing_status="processing")
        assert await service._sync_outbox_items(message, [item]) == (0, 1)
        assert (await client.count("isolated_outbox_test", exact=True)).count == 1
        assert await service._sync_outbox_items(message, [item]) == (1, 0)
        assert (await client.count("isolated_outbox_test", exact=True)).count == 1
        assert item.status == "synced" and item.attempts == 2
    finally:
        await client.close()


async def test_delete_lost_response_retry_is_scoped_and_idempotent():
    settings = Settings(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None,
                        qdrant_collection="isolated_delete_test", embedding_dim=2)
    client = AsyncQdrantClient(":memory:")
    try:
        repo = QdrantMemoryRepository(client=client, settings=settings)
        await repo.ensure_collection()
        message_id, owner_id, other_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        await repo.upsert_points([
            PointStruct(id=str(owner_id), vector=[1.0, 0.0], payload={
                "tenant_id": "tenant", "user_id": "owner", "source_message_id": str(message_id),
            }),
            PointStruct(id=str(other_id), vector=[1.0, 0.0], payload={
                "tenant_id": "tenant", "user_id": "other", "source_message_id": str(message_id),
            }),
        ])
        attempts = 0

        async def delete_with_lost_response(tenant, user, source, ids):
            nonlocal attempts
            attempts += 1
            # Even a mismatched point ID must not delete another user's vector.
            await repo.delete_by_point_ids(tenant, user, source, [*ids, str(other_id)])
            if attempts == 1:
                raise VectorStoreError("simulated lost delete response")

        service = object.__new__(MemoryIngestionService)
        service._qdrant = SimpleNamespace(delete_by_point_ids=delete_with_lost_response)
        item = VectorOutbox(tenant_id="tenant", user_id="owner", source_message_id=message_id,
                            point_id=owner_id, operation="delete", text_to_embed="", payload={},
                            status="pending", attempts=0)
        assert await service._sync_outbox_items(None, [item]) == (0, 1)
        assert item.status == "failed"
        assert await service._sync_outbox_items(None, [item]) == (1, 0)
        assert item.status == "synced" and item.attempts == 2
        assert not await client.retrieve("isolated_delete_test", [str(owner_id)])
        assert len(await client.retrieve("isolated_delete_test", [str(other_id)])) == 1
    finally:
        await client.close()
