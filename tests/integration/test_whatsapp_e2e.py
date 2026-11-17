"""Phase 6 E2E integration test using real PG, Qdrant, Whisper, Qwen3 14B & BGE-M3.

Meta Graph API HTTP calls are mocked via httpx.MockTransport because live Meta credentials
are not configured in the local environment.
"""
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sqlalchemy import text

from app.core.config import Settings
from app.database.postgres import get_engine, get_sessionmaker
from app.database.qdrant import get_qdrant
from app.schemas.whatsapp import InboundWhatsAppEvent
from app.services.whatsapp_message_service import WhatsAppMessageService
from app.services.whatsapp_service import WhatsAppCloudClient
from tests import audio_factory as af


def _ready() -> bool:
    try:
        r_qd = httpx.get("http://localhost:6333/collections", timeout=2.0)
        r_ol = httpx.get("http://localhost:11434/api/tags", timeout=2.0)
        if r_qd.status_code != 200 or r_ol.status_code != 200:
            return False
        names = {m.get("name", "") for m in r_ol.json().get("models", [])}
        return "qwen3:14b" in names and "bge-m3:latest" in names
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _ready(), reason="Local Qdrant or Ollama unavailable")


async def _cleanup(tenant_id: str) -> None:
    cfg = Settings(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None)
    await get_qdrant().delete(
        collection_name=cfg.qdrant_collection,
        points_selector=Filter(must=[FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id))]),
        wait=True,
    )
    async with get_sessionmaker()() as s:
        await s.execute(text("DELETE FROM webhook_events WHERE phone_number_id = :t"), {"t": tenant_id})
        await s.execute(text("DELETE FROM whatsapp_contacts WHERE tenant_id = :t"), {"t": tenant_id})
        await s.execute(text("DELETE FROM memory_audit_logs WHERE tenant_id = :t"), {"t": tenant_id})
        await s.execute(text("DELETE FROM source_messages WHERE tenant_id = :t"), {"t": tenant_id})
        await s.execute(text("DELETE FROM entities WHERE tenant_id = :t"), {"t": tenant_id})
        await s.commit()


async def test_whatsapp_text_voice_idempotency_rag_and_delete(tmp_path):
    get_engine.cache_clear()
    get_sessionmaker.cache_clear()
    get_qdrant.cache_clear()

    tenant = f"wa_e2e_{uuid.uuid4().hex[:8]}"
    wa_id = f"99450{uuid.uuid4().hex[:7]}"
    sent_replies: list[str] = []

    ogg_path = af.make_tone(tmp_path / "voice.ogg", seconds=2.0, codec="libopus")
    ogg_bytes = ogg_path.read_bytes()

    async def mock_graph(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/messages"):
            import json
            body = json.loads(request.content)
            sent_replies.append(body["text"]["body"])
            return httpx.Response(200, json={"messages": [{"id": "wamid.out"}]})
        if "/media_ogg_1" in url:
            return httpx.Response(200, json={"url": "https://cdn.mock/voice.ogg"})
        if "cdn.mock/voice.ogg" in url:
            return httpx.Response(200, content=ogg_bytes)
        return httpx.Response(404)

    transport = httpx.MockTransport(mock_graph)
    settings = Settings(
        postgres_db="whatsapp_memory",
        postgres_user="wam",
        postgres_password=Settings().postgres_password,
        whatsapp_tenant_id=tenant,
        whatsapp_phone_number_id=tenant,
        whatsapp_access_token="mock_token",
        ollama_think=False,  # fast mode for integration test; think=True tested in Phase 5
        storage_temp_dir=str(tmp_path / "temp"),
    )

    try:
        async with httpx.AsyncClient(transport=transport) as http_client:
            wa_client = WhatsAppCloudClient(settings, client=http_client)
            async with get_sessionmaker()() as session:
                svc = WhatsAppMessageService(session, wa_client=wa_client, settings=settings)

                # 1. Text ingest
                ev1 = InboundWhatsAppEvent(
                    external_message_id=f"wamid.1.{tenant}",
                    phone_number_id=tenant,
                    wa_id=wa_id,
                    sender_name="Murad",
                    message_type="text",
                    text="Delta Group ilə müqavilənin qiyməti 18 000 AZN təsdiqləndi.",
                    message_timestamp=datetime(2026, 11, 17, 10, 0, tzinfo=timezone.utc),
                )
                r1 = await svc.process_event(ev1)
                assert r1["status"] == "ingested_text"
                assert "✅ Yaddaşa yazıldı" in sent_replies[-1]

                # 2. Duplicate webhook idempotency
                r1_dup = await svc.process_event(ev1)
                assert r1_dup["status"] == "duplicate"

                # 3. Text question -> RAG answer with citation
                ev2 = InboundWhatsAppEvent(
                    external_message_id=f"wamid.2.{tenant}",
                    phone_number_id=tenant,
                    wa_id=wa_id,
                    sender_name="Murad",
                    message_type="text",
                    text="Delta Group müqaviləsinin qiyməti nə qədərdir?",
                    message_timestamp=datetime(2026, 11, 17, 10, 5, tzinfo=timezone.utc),
                )
                r2 = await svc.process_event(ev2)
                assert r2["status"] == "rag_answered"
                assert "18" in sent_replies[-1] and "📚 Mənbələr:" in sent_replies[-1]

                # 4. Voice pipeline (synthetic tone -> Whisper GPU -> no_speech safe message + VRAM unload)
                ev3 = InboundWhatsAppEvent(
                    external_message_id=f"wamid.3.{tenant}",
                    phone_number_id=tenant,
                    wa_id=wa_id,
                    sender_name="Murad",
                    message_type="voice",
                    media_id="media_ogg_1",
                    message_timestamp=datetime(2026, 11, 17, 10, 10, tzinfo=timezone.utc),
                )
                r3 = await svc.process_event(ev3)
                assert r3["status"] == "no_speech"
                assert "nitq aşkarlanmadı" in sent_replies[-1]

                # 5. Deletion request
                ev4 = InboundWhatsAppEvent(
                    external_message_id=f"wamid.4.{tenant}",
                    phone_number_id=tenant,
                    wa_id=wa_id,
                    sender_name="Murad",
                    message_type="text",
                    text="son mesajımı sil",
                    message_timestamp=datetime(2026, 11, 17, 10, 15, tzinfo=timezone.utc),
                )
                r4 = await svc.process_event(ev4)
                assert r4["status"] == "deleted_last_message"
                assert "silindi" in sent_replies[-1]
    finally:
        await _cleanup(tenant)
