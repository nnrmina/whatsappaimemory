"""A rejected webhook lease must prevent any memory persistence."""
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.database.repositories.webhook_repository import LeaseLost, WebhookClaim
from app.schemas.memory import MemoryIngestionRequest
from app.services import memory_ingestion_service as module


async def test_lost_lease_stops_memory_write(monkeypatch):
    service = object.__new__(module.MemoryIngestionService)
    service._repo = SimpleNamespace(get_source_by_external_id=AsyncMock(return_value=None),
                                    persist_extraction=AsyncMock())
    service._analysis = SimpleNamespace(analyze=AsyncMock(return_value=object()))
    service._session = SimpleNamespace(commit=AsyncMock())
    lock = AsyncMock(side_effect=LeaseLost("lost"))
    monkeypatch.setattr(module, "lock_for_memory_write", lock)
    monkeypatch.setattr(module, "get_memory_source", AsyncMock(return_value=None))
    claim = WebhookClaim(uuid.uuid4(), uuid.uuid4(), 1)
    request = MemoryIngestionRequest(external_message_id="m", conversation_id="c", sender="s",
                                     text="example", message_timestamp=datetime.now(timezone.utc))
    with pytest.raises(LeaseLost):
        await service.ingest("tenant", "user", request, webhook_claim=claim)
    lock.assert_awaited_once_with(service._session, claim)
    service._repo.persist_extraction.assert_not_awaited()
    service._session.commit.assert_not_awaited()


@pytest.mark.parametrize("alternate, conflict", [
    ("1001@s.whatsapp.net", False), ("1002@s.whatsapp.net", True),
])
async def test_historical_fence_compares_verified_live_alias(monkeypatch, alternate, conflict):
    from app.core.config import Settings
    from app.database.repositories.webhook_repository import HistoricalWebhookConflict
    from app.schemas.historical_import import HistoryAccount
    from app.services.evolution_service import extract_evolution_messages

    phone = "1001@s.whatsapp.net"
    timestamp = datetime(2025, 1, 1, tzinfo=timezone.utc)
    payload, = extract_evolution_messages({
        "event": "messages.upsert", "instance": "synthetic",
        "data": {
            "key": {"id": "m", "remoteJid": "2001:2@lid", "fromMe": False, "remoteJidAlt": alternate},
            "messageTimestamp": int(timestamp.timestamp()), "message": {"conversation": "synthetic"},
        },
    })
    settings = Settings(
        _env_file=None, postgres_db="unused", postgres_user="unused", postgres_password="unused",
        evolution_instance_name="synthetic", evolution_allowed_chats=phone,
        evolution_history_account=HistoryAccount(
            owner_jid="9001@s.whatsapp.net", aliases={"2001@lid": phone}, conversations={phone},
        ),
    )
    service = object.__new__(module.MemoryIngestionService)
    service._s = settings
    class ReachedWrite(RuntimeError):
        pass

    persist = AsyncMock(side_effect=ReachedWrite)
    service._repo = SimpleNamespace(get_source_by_external_id=AsyncMock(return_value=None),
                                    persist_extraction=persist)
    service._analysis = SimpleNamespace(analyze=AsyncMock(return_value=object()))
    service._session = SimpleNamespace(commit=AsyncMock())
    monkeypatch.setattr(module, "lock_for_memory_write", AsyncMock(return_value=payload.model_dump(mode="json")))
    monkeypatch.setattr(module, "get_memory_source", AsyncMock(return_value=None))
    req = MemoryIngestionRequest(
        external_message_id="evo:synthetic:m", conversation_id=phone, sender=phone,
        text="synthetic", message_timestamp=timestamp, source_metadata={
            "historical_import": True, "direction": "inbound",
            "sender_jid": phone, "unresolved_sender_id": None,
        },
    )
    with pytest.raises(HistoricalWebhookConflict if conflict else ReachedWrite):
        await service.ingest("tenant", "user", req, webhook_claim=WebhookClaim(uuid.uuid4(), uuid.uuid4(), 1))
    assert persist.await_count == (0 if conflict else 1)
