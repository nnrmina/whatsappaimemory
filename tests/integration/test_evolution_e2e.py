"""Integration tests for Evolution API passive memory pipeline (PG, Qdrant, Whisper, Qwen3, BGE-M3)."""
import base64
import uuid
from datetime import datetime, timezone

import httpx
import pytest
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sqlalchemy import select, text

from app.core.config import Settings
from app.database.models.memory import SourceMessage
from app.database.postgres import get_engine, get_sessionmaker
from app.database.qdrant import get_qdrant
from app.schemas.evolution import NormalizedEvolutionMessage
from app.services.evolution_message_service import EvolutionMessageService
from app.services.evolution_service import EvolutionAPIClient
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


async def _cleanup(tenant_prefix: str, instance_name: str) -> None:
    cfg = Settings(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None)
    tenant_id = f"{tenant_prefix}:{instance_name}"
    await get_qdrant().delete(
        collection_name=cfg.qdrant_collection,
        points_selector=Filter(must=[FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id))]),
        wait=True,
    )
    async with get_sessionmaker()() as s:
        await s.execute(text("DELETE FROM webhook_events WHERE phone_number_id = :p"), {"p": f"evo:{instance_name}"})
        await s.execute(text("DELETE FROM whatsapp_contacts WHERE tenant_id = :t"), {"t": tenant_id})
        await s.execute(text("DELETE FROM memory_audit_logs WHERE tenant_id = :t"), {"t": tenant_id})
        await s.execute(text("DELETE FROM source_messages WHERE tenant_id = :t"), {"t": tenant_id})
        await s.execute(text("DELETE FROM entities WHERE tenant_id = :t"), {"t": tenant_id})
        await s.commit()


async def test_evolution_inbound_outbound_voice_dedup_and_passivity(tmp_path):
    get_engine.cache_clear()
    get_sessionmaker.cache_clear()
    get_qdrant.cache_clear()

    inst = f"inst_{uuid.uuid4().hex[:8]}"
    tenant_prefix = "evo_test"
    chat_id = "994501112233@s.whatsapp.net"
    ogg_b64 = base64.b64encode(
        af.make_tone(tmp_path / "v.ogg", seconds=2.0, codec="libopus").read_bytes()
    ).decode()

    evo_calls: list[str] = []

    async def mock_evo(request: httpx.Request) -> httpx.Response:
        evo_calls.append(f"{request.method} {request.url.path}")
        if request.url.path.endswith(f"/chat/getBase64FromMediaMessage/{inst}"):
            return httpx.Response(200, json={"base64": ogg_b64})
        return httpx.Response(404)

    settings = Settings(
        postgres_db="whatsapp_memory",
        postgres_user="wam",
        postgres_password=Settings().postgres_password,
        evolution_api_key="evo_key_test",
        evolution_tenant_id=tenant_prefix,
        evolution_instance_name=inst,
        evolution_allowed_chats=chat_id,
        evolution_require_allowed_chats=True,
        ollama_think=False,
        storage_temp_dir=str(tmp_path / "temp"),
    )

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock_evo)) as http_client:
            evo_client = EvolutionAPIClient(settings, client=http_client)
            async with get_sessionmaker()() as session:
                svc = EvolutionMessageService(session, evo_client=evo_client, settings=settings)

                # 1. Inbound text (even a question must NOT trigger any outbound reply!)
                m_in = NormalizedEvolutionMessage(
                    external_message_id="EVO_IN_1",
                    instance=inst,
                    chat_id=chat_id,
                    from_me=False,
                    direction="inbound",
                    sender_name="Nərgiz",
                    message_type="text",
                    text="Layihənin büdcəsi 18 000 AZN təsdiqləndi?",
                    message_timestamp=datetime(2026, 11, 18, 10, 0, tzinfo=timezone.utc),
                    raw_message_key={"id": "EVO_IN_1", "remoteJid": chat_id, "fromMe": False},
                )
                r1 = await svc.process_message(m_in)
                assert r1["status"] == "ingested_text" and r1["direction"] == "inbound"

                # 2. Duplicate protection
                r1_dup = await svc.process_message(m_in)
                assert r1_dup["status"] == "duplicate"

                # 3. Outbound text (fromMe=true)
                m_out = NormalizedEvolutionMessage(
                    external_message_id="EVO_OUT_1",
                    instance=inst,
                    chat_id=chat_id,
                    from_me=True,
                    direction="outbound",
                    message_type="text",
                    text="Bəli, Nərgiz, müqavilə 25 noyabra təsdiqləndi.",
                    message_timestamp=datetime(2026, 11, 18, 10, 5, tzinfo=timezone.utc),
                    raw_message_key={"id": "EVO_OUT_1", "remoteJid": chat_id, "fromMe": True},
                )
                r2 = await svc.process_message(m_out)
                assert r2["status"] == "ingested_text" and r2["direction"] == "outbound"

                # 4. Voice download via Evolution API -> Whisper GPU
                m_voice = NormalizedEvolutionMessage(
                    external_message_id="EVO_V_1",
                    instance=inst,
                    chat_id=chat_id,
                    from_me=False,
                    direction="inbound",
                    sender_name="Nərgiz",
                    message_type="voice",
                    message_timestamp=datetime(2026, 11, 18, 10, 10, tzinfo=timezone.utc),
                    raw_message_key={"id": "EVO_V_1", "remoteJid": chat_id, "fromMe": False},
                )
                r3 = await svc.process_message(m_voice)
                assert r3["status"] == "no_speech"

                # 5. Unauthorized chat rejected
                m_unauth = m_in.model_copy(
                    update={"external_message_id": "EVO_UNAUTH", "chat_id": "994709999999@s.whatsapp.net"}
                )
                r4 = await svc.process_message(m_unauth)
                assert r4["status"] == "unauthorized_chat"

                # Verify direction metadata preserved in PG & NO outbound send calls were ever made
                rows = (
                    await session.execute(
                        select(SourceMessage).where(SourceMessage.tenant_id == f"{tenant_prefix}:{inst}")
                    )
                ).scalars().all()
                dirs = {r.external_message_id: r.source_metadata.get("direction") for r in rows}
                assert dirs[f"evo:{inst}:EVO_IN_1"] == "inbound"
                assert dirs[f"evo:{inst}:EVO_OUT_1"] == "outbound"
                assert evo_calls == [f"POST /chat/getBase64FromMediaMessage/{inst}"]
    finally:
        await _cleanup(tenant_prefix, inst)
