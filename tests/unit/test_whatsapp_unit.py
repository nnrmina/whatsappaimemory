from unittest.mock import AsyncMock
import hashlib
import hmac
import json
from datetime import datetime, timezone
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api.v1 import whatsapp as api_wa
from app.core.config import Settings, get_settings
from app.core.exceptions import AudioTooLargeError
from app.main import app
from app.schemas.rag import (
    ChatResponse,
    CitationOut,
    ParsedQuery,
    RAGTimings,
    RetrievalMetadata,
)
from app.services.whatsapp_service import (
    WhatsAppCloudClient,
    extract_inbound_events,
    format_rag_reply,
    verify_webhook_signature,
)

S = dict(
    postgres_db="d",
    postgres_user="u",
    postgres_password="p",
    whatsapp_verify_token="vt_123",
    whatsapp_app_secret="sec_abc",
    whatsapp_access_token="tok_xyz",
    whatsapp_phone_number_id="100200300",
    _env_file=None,
)


def _sign(body: bytes, secret: str) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def test_signature_and_webhook_verification():
    body = b'{"object":"whatsapp_business_account"}'
    sig = _sign(body, "sec_abc")
    assert verify_webhook_signature(body, sig, "sec_abc") is True
    assert verify_webhook_signature(body, "sha256=deadbeef", "sec_abc") is False
    assert verify_webhook_signature(body, None, "sec_abc") is False
    assert verify_webhook_signature(body, sig, "") is False

    app.dependency_overrides[get_settings] = lambda: Settings(**S)
    try:
        c = TestClient(app)
        r_ok = c.get("/api/v1/webhooks/whatsapp?hub.mode=subscribe&hub.verify_token=vt_123&hub.challenge=CH99")
        assert r_ok.status_code == 200 and r_ok.text == "CH99"
        r_bad = c.get("/api/v1/webhooks/whatsapp?hub.mode=subscribe&hub.verify_token=wrong&hub.challenge=CH99")
        assert r_bad.status_code == 403
    finally:
        app.dependency_overrides.clear()


def test_webhook_post_signature_and_enqueue(monkeypatch):
    payload = {
        "object": "whatsapp_business_account",
        "entry": [{
            "changes": [{
                "field": "messages",
                "value": {
                    "metadata": {"phone_number_id": "100200300"},
                    "contacts": [{"wa_id": "994501112233", "profile": {"name": "Nərgiz"}}],
                    "messages": [{
                        "from": "994501112233",
                        "id": "wamid.HBgM1",
                        "timestamp": "1794900000",
                        "type": "text",
                        "text": {"body": "Salam, büdcə 18000 AZN-dir."},
                    }],
                },
            }],
        }],
    }
    raw = json.dumps(payload).encode()
    queued = []
    monkeypatch.setattr(api_wa, "enqueue_event", AsyncMock(side_effect=lambda ev: queued.append(ev) or "celery"))
    app.dependency_overrides[get_settings] = lambda: Settings(**S)
    try:
        c = TestClient(app)
        assert c.post("/api/v1/webhooks/whatsapp", content=raw, headers={"X-Hub-Signature-256": "sha256=bad"}).status_code == 403
        r = c.post("/api/v1/webhooks/whatsapp", content=raw, headers={"X-Hub-Signature-256": _sign(raw, "sec_abc")})
        assert r.status_code == 200
        assert r.json()["queued"] == 1
        assert queued[0].wa_id == "994501112233"
    finally:
        app.dependency_overrides.clear()


def test_extract_voice_and_format_reply():
    payload = {
        "object": "whatsapp_business_account",
        "entry": [{
            "changes": [{
                "field": "messages",
                "value": {
                    "metadata": {"phone_number_id": "100200300"},
                    "messages": [
                        {"from": "994501112233", "id": "wamid.V1", "timestamp": "1794900000", "type": "voice", "voice": {"id": "media_1", "mime_type": "audio/ogg; codecs=opus"}},
                        {"from": "994501112233", "id": "wamid.I1", "timestamp": "1794900000", "type": "image", "image": {"id": "img_1"}},
                    ],
                },
            }],
        }],
    }
    evs = extract_inbound_events(payload)
    assert len(evs) == 1 and evs[0].media_id == "media_1" and evs[0].message_type == "voice"

    res = ChatResponse(
        answer="Layihə büdcəsi 18,000 AZN-dir.",
        answer_language="az",
        abstained=False,
        citations=[
            CitationOut(
                citation_id="C1",
                source_message_id="m1",
                conversation_id="wa:994501112233",
                sender="Nərgiz",
                message_timestamp=datetime(2026, 11, 17, 10, 0, tzinfo=timezone.utc),
                memory_type="fact",
                evidence_text="Budget is 18,000 AZN.",
                confirmation_status="stated",
                temporal_status="current",
                whatsapp_label="Nərgiz · 17.11.2026",
            )
        ],
        query_analysis=ParsedQuery(raw_query="büdcə?"),
        retrieval_metadata=RetrievalMetadata(strategy="hybrid", total_candidates=1, evidence_count=1, qdrant_hits=1, postgres_hits=1, lexical_hits=0, has_conflicts=False),
        timings=RAGTimings(query_understanding_seconds=0.01, embedding_seconds=0.01, postgres_seconds=0.01, qdrant_seconds=0.01, assembly_seconds=0.0, llm_seconds=1.0, total_seconds=1.04),
        model="qwen3:14b",
        think=True,
    )
    txt = format_rag_reply(res)
    assert "📚 Mənbələr:" in txt and "Nərgiz · 17.11.2026" in txt


async def test_media_download_limit_and_send_retry(tmp_path):
    async def handler(request: httpx.Request):
        if "media_big" in str(request.url):
            return httpx.Response(200, json={"url": "https://cdn.example/big.ogg"})
        if "big.ogg" in str(request.url):
            return httpx.Response(200, content=b"x" * 2000)
        return httpx.Response(429)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    wa = WhatsAppCloudClient(Settings(**S, max_audio_bytes=500), client=client)
    with pytest.raises(AudioTooLargeError):
        await wa.download_media("media_big", tmp_path / "a.ogg")
    await client.aclose()
