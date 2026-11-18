"""Regression test: sequential Celery tasks in one worker process (no closed-loop errors)."""
import uuid
from datetime import datetime, timezone

import httpx
import pytest
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sqlalchemy import text

from app.core.config import Settings, get_settings
from app.database.postgres import get_engine, get_sessionmaker
from app.database.qdrant import get_qdrant
from app.schemas.evolution import NormalizedEvolutionMessage
from app.workers.ingestion_worker import _shutdown_worker_loop, process_evolution_event_task, run_in_worker_loop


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


def test_sequential_celery_tasks_same_worker_process(monkeypatch):
    # Ensure a clean worker loop & cached pools before and after this sync test
    _shutdown_worker_loop()
    get_engine.cache_clear()
    get_sessionmaker.cache_clear()
    get_qdrant.cache_clear()
    get_settings.cache_clear()

    inst = f"seq_{uuid.uuid4().hex[:8]}"
    chat_id = "994501112233@s.whatsapp.net"
    monkeypatch.setenv("EVOLUTION_TENANT_ID", "evo_seq")
    monkeypatch.setenv("EVOLUTION_ALLOWED_CHATS", chat_id)
    monkeypatch.setenv("EVOLUTION_REQUIRE_ALLOWED_CHATS", "true")
    monkeypatch.setenv("OLLAMA_THINK", "false")
    get_settings.cache_clear()

    def _msg(eid: str, from_me: bool, txt: str) -> dict:
        return NormalizedEvolutionMessage(
            external_message_id=eid,
            instance=inst,
            chat_id=chat_id,
            from_me=from_me,
            direction="outbound" if from_me else "inbound",
            sender_name=None if from_me else "Nərgiz",
            message_type="text",
            text=txt,
            message_timestamp=datetime(2026, 11, 18, 12, 0, tzinfo=timezone.utc),
            raw_message_key={"id": eid, "remoteJid": chat_id, "fromMe": from_me},
        ).model_dump(mode="json")

    try:
        # 1. Inbound
        r1 = process_evolution_event_task.apply(args=[_msg("SEQ_1", False, "Layihə büdcəsi 15 000 AZN-dir.")]).get()
        assert r1["status"] == "ingested_text" and r1["direction"] == "inbound"

        # 2. Outbound (previously failed with RuntimeError: Event loop is closed / Future attached to a different loop)
        r2 = process_evolution_event_task.apply(args=[_msg("SEQ_2", True, "Təsdiqləndi, 15 000 AZN qəbul edildi.")]).get()
        assert r2["status"] == "ingested_text" and r2["direction"] == "outbound"

        # 3. Duplicate inbound
        r3 = process_evolution_event_task.apply(args=[_msg("SEQ_1", False, "Layihə büdcəsi 15 000 AZN-dir.")]).get()
        assert r3["status"] == "duplicate"

        # 4. Second inbound
        r4 = process_evolution_event_task.apply(args=[_msg("SEQ_3", False, "Görüş sabah saat 11:00-dadır.")]).get()
        assert r4["status"] == "ingested_text" and r4["direction"] == "inbound"
    finally:
        async def _cleanup() -> None:
            tenant_id = f"evo_seq:{inst}"
            cfg = Settings(postgres_db="d", postgres_user="u", postgres_password="p", _env_file=None)
            await get_qdrant().delete(
                collection_name=cfg.qdrant_collection,
                points_selector=Filter(must=[FieldCondition(key="tenant_id", match=MatchValue(value=tenant_id))]),
                wait=True,
            )
            async with get_sessionmaker()() as s:
                await s.execute(text("DELETE FROM webhook_events WHERE phone_number_id = :p"), {"p": f"evo:{inst}"})
                await s.execute(text("DELETE FROM whatsapp_contacts WHERE tenant_id = :t"), {"t": tenant_id})
                await s.execute(text("DELETE FROM memory_audit_logs WHERE tenant_id = :t"), {"t": tenant_id})
                await s.execute(text("DELETE FROM source_messages WHERE tenant_id = :t"), {"t": tenant_id})
                await s.execute(text("DELETE FROM entities WHERE tenant_id = :t"), {"t": tenant_id})
                await s.commit()

        run_in_worker_loop(_cleanup())
        _shutdown_worker_loop()
        get_engine.cache_clear()
        get_sessionmaker.cache_clear()
        get_qdrant.cache_clear()
        get_settings.cache_clear()
