"""Webhook acceptance depends on the durable commit; the broker carries only IDs."""
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException

from app.api.v1 import evolution, whatsapp
from app.schemas.evolution import NormalizedEvolutionMessage
from app.schemas.whatsapp import InboundWhatsAppEvent


@pytest.fixture(params=["whatsapp", "evolution"])
def inbound(request):
    now = datetime.now(timezone.utc)
    if request.param == "whatsapp":
        event = InboundWhatsAppEvent(external_message_id="m", phone_number_id="p", wa_id="w",
                                     message_type="text", text="text", message_timestamp=now)
        return whatsapp, whatsapp.enqueue_event, event
    msg = NormalizedEvolutionMessage(external_message_id="m", instance="i", chat_id="c",
                                     from_me=False, direction="inbound", message_type="text",
                                     text="text", message_timestamp=now, raw_message_key={})
    return evolution, evolution.enqueue_evolution_message, msg


async def test_broker_outage_accepts_committed_work(monkeypatch, inbound):
    module, enqueue, event = inbound
    event_id = uuid.uuid4()
    persist = AsyncMock(return_value=event_id)
    publish = Mock(return_value=False)
    monkeypatch.setattr(module, "persist_inbound", persist)
    monkeypatch.setattr(module, "publish_inbound", publish)
    assert await enqueue(event) == "postgresql"
    persist.assert_awaited_once_with(event)
    publish.assert_called_once_with(event_id)


async def test_database_outage_rejects_without_publishing(monkeypatch, inbound):
    module, enqueue, event = inbound
    monkeypatch.setattr(module, "persist_inbound", AsyncMock(side_effect=ConnectionError))
    publish = Mock()
    monkeypatch.setattr(module, "publish_inbound", publish)
    with pytest.raises(HTTPException) as error:
        await enqueue(event)
    assert error.value.status_code == 503
    publish.assert_not_called()
