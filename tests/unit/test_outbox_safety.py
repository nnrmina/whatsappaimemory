"""Incomplete or unsupported outbox batches must never be marked synced."""
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.database.models.memory import VectorOutbox
from app.core.exceptions import VectorStoreError
from app.services.memory_ingestion_service import MemoryIngestionService


@pytest.mark.parametrize("operation,vectors", [("unknown", [[1.0]]), ("upsert", [])])
async def test_outbox_fails_closed(operation, vectors):
    service = object.__new__(MemoryIngestionService)
    service._qdrant = SimpleNamespace(ensure_collection=AsyncMock(), upsert_points=AsyncMock())
    service._embed = SimpleNamespace(embed_many=AsyncMock(return_value=vectors))
    item = VectorOutbox(point_id=uuid.uuid4(), operation=operation, text_to_embed="example",
                        payload={}, status="pending", attempts=0)
    message = SimpleNamespace(processing_status="processing")
    assert await service._sync_outbox_items(message, [item]) == (0, 1)
    assert item.status == "failed"
    assert message.processing_status == "partial_qdrant_pending"
    service._qdrant.upsert_points.assert_not_awaited()


async def test_outage_then_retry_preserves_point_identity():
    service = object.__new__(MemoryIngestionService)
    service._qdrant = SimpleNamespace(ensure_collection=AsyncMock(),
                                       upsert_points=AsyncMock(side_effect=[VectorStoreError("down"), None]))
    service._embed = SimpleNamespace(embed_many=AsyncMock(return_value=[[1.0, 0.0]]))
    point_id = uuid.uuid4()
    item = VectorOutbox(point_id=point_id, operation="upsert", text_to_embed="example",
                        payload={}, status="pending", attempts=0)
    message = SimpleNamespace(processing_status="processing")
    assert await service._sync_outbox_items(message, [item]) == (0, 1)
    assert item.status == "failed" and item.attempts == 1
    assert await service._sync_outbox_items(message, [item]) == (1, 0)
    assert item.status == "synced" and item.attempts == 2
    calls = service._qdrant.upsert_points.await_args_list
    assert [str(call.args[0][0].id) for call in calls] == [str(point_id), str(point_id)]


async def test_partial_retry_keeps_message_pending():
    service = object.__new__(MemoryIngestionService)
    msg_id = uuid.uuid4()
    item = VectorOutbox(source_message_id=msg_id, point_id=uuid.uuid4(), operation="upsert",
                        text_to_embed="example", payload={}, status="failed", attempts=1)
    message = SimpleNamespace(processing_status="partial_qdrant_pending")
    service._repo = SimpleNamespace(lock_scope=AsyncMock(), get_pending_outbox=AsyncMock(return_value=[item]),
                                    get_source_by_id=AsyncMock(return_value=message),
                                    has_pending_outbox=AsyncMock(return_value=True))
    service._session = SimpleNamespace(flush=AsyncMock(), commit=AsyncMock())
    service._qdrant = SimpleNamespace(ensure_collection=AsyncMock(), upsert_points=AsyncMock())
    service._embed = SimpleNamespace(embed_many=AsyncMock(return_value=[[1.0, 0.0]]))
    result = await service.retry_pending_outbox("tenant", "user", limit=1)
    assert result.synced == 1 and message.processing_status == "partial_qdrant_pending"
    service._repo.has_pending_outbox.assert_awaited_once_with("tenant", "user", msg_id)
