import json

from fastapi.testclient import TestClient

from app.api.v1 import evolution as api_evo
from app.core.config import Settings, get_settings
from app.main import app
from app.services.evolution_service import (
    extract_evolution_messages,
    is_chat_allowed,
    verify_evolution_secret,
)

S = dict(
    postgres_db="d",
    postgres_user="u",
    postgres_password="p",
    evolution_webhook_secret="evo_sec_999",
    evolution_allowed_chats="994501112233@s.whatsapp.net,994559998877",
    evolution_require_allowed_chats=True,
    _env_file=None,
)


def test_evolution_secret_and_allowlist():
    assert verify_evolution_secret("evo_sec_999", None, "evo_sec_999") is True
    assert verify_evolution_secret(None, "Bearer evo_sec_999", "evo_sec_999") is True
    assert verify_evolution_secret("wrong", None, "evo_sec_999") is False
    assert verify_evolution_secret(None, None, "evo_sec_999") is False
    assert verify_evolution_secret("x", None, "") is False

    allowed = ["994501112233@s.whatsapp.net", "994559998877"]
    assert is_chat_allowed("994501112233@s.whatsapp.net", allowed, True) is True
    assert is_chat_allowed("994559998877@s.whatsapp.net", allowed, True) is True
    assert is_chat_allowed("994701234567@s.whatsapp.net", allowed, True) is False
    assert is_chat_allowed("994701234567@s.whatsapp.net", [], True) is False


def test_extract_inbound_outbound_voice_and_unsupported():
    payload_in = {
        "event": "messages.upsert",
        "instance": "memory-test",
        "data": {
            "key": {"remoteJid": "994501112233@s.whatsapp.net", "fromMe": False, "id": "MSG_IN_1"},
            "pushName": "Nərgiz",
            "messageTimestamp": 1794900000,
            "message": {"conversation": "Sabah saat 3-də görüşək."},
        },
    }
    m_in = extract_evolution_messages(payload_in)
    assert len(m_in) == 1
    assert m_in[0].from_me is False and m_in[0].direction == "inbound" and m_in[0].message_type == "text"

    payload_out = {
        "event": "MESSAGES_UPSERT",
        "instance": "memory-test",
        "data": {
            "key": {"remoteJid": "994501112233@s.whatsapp.net", "fromMe": True, "id": "MSG_OUT_1"},
            "messageTimestamp": 1794900060,
            "message": {"extendedTextMessage": {"text": "Razıyam, saat 15:00-da görüşərik."}},
        },
    }
    m_out = extract_evolution_messages(payload_out)
    assert len(m_out) == 1 and m_out[0].from_me is True and m_out[0].direction == "outbound"

    payload_voice = {
        "event": "messages.upsert",
        "instance": "memory-test",
        "data": {
            "key": {"remoteJid": "994501112233@s.whatsapp.net", "fromMe": False, "id": "MSG_V_1"},
            "messageTimestamp": 1794900120,
            "message": {"audioMessage": {"mimetype": "audio/ogg; codecs=opus", "ptt": True}},
        },
    }
    m_v = extract_evolution_messages(payload_voice)
    assert len(m_v) == 1 and m_v[0].message_type == "voice"

    # Unsupported event & unsupported media type
    assert extract_evolution_messages({"event": "connection.update", "instance": "memory-test", "data": {}}) == []
    assert extract_evolution_messages({
        "event": "messages.upsert",
        "instance": "memory-test",
        "data": {"key": {"remoteJid": "994501112233@s.whatsapp.net", "fromMe": False, "id": "IMG1"}, "message": {"imageMessage": {}}},
    }) == []


def test_evolution_webhook_auth_allowlist_and_enqueue(monkeypatch):
    queued = []
    monkeypatch.setattr(api_evo, "enqueue_evolution_message", lambda msg, bg: queued.append(msg) or "celery")
    app.dependency_overrides[get_settings] = lambda: Settings(**S)
    try:
        c = TestClient(app)
        body_ok = json.dumps({
            "event": "messages.upsert",
            "instance": "memory-test",
            "data": [
                {
                    "key": {"remoteJid": "994501112233@s.whatsapp.net", "fromMe": False, "id": "M1"},
                    "messageTimestamp": 1794900000,
                    "message": {"conversation": "İcazəli söhbət mesajı"},
                },
                {
                    "key": {"remoteJid": "994700000000@s.whatsapp.net", "fromMe": False, "id": "M2"},
                    "messageTimestamp": 1794900010,
                    "message": {"conversation": "İcazəsiz söhbət"},
                },
            ],
        }).encode()

        # Invalid auth
        assert c.post("/api/v1/webhooks/evolution", content=body_ok, headers={"X-Evolution-Secret": "bad"}).status_code == 401
        assert c.post("/api/v1/webhooks/evolution", content=body_ok).status_code == 401

        # Valid auth -> queues M1, ignores unauthorized M2
        r = c.post("/api/v1/webhooks/evolution", content=body_ok, headers={"X-Evolution-Secret": "evo_sec_999"})
        assert r.status_code == 200
        data = r.json()
        assert data["queued"] == 1 and data["ignored_unauthorized"] == 1
        assert queued[0].external_message_id == "M1"
    finally:
        app.dependency_overrides.clear()
