from unittest.mock import AsyncMock
import json

import pytest
from fastapi.testclient import TestClient

from app.api.v1 import evolution as api_evo
from app.core.config import Settings, get_settings
from app.main import app
from app.schemas.historical_import import HistoryAccount
from app.services.evolution_identity import EvolutionIdentityRejected, resolve_evolution_route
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
    monkeypatch.setattr(api_evo, "enqueue_evolution_message", AsyncMock(side_effect=lambda msg: queued.append(msg) or "celery"))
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


def _event(*, instance="memory-test", chat="101@lid", **key):
    return {
        "event": "messages.upsert", "instance": instance,
        "data": {
            "key": {"id": "SYNTHETIC", "remoteJid": chat, "fromMe": False, **key},
            "messageTimestamp": "1735689600",
            "message": {"ephemeralMessage": {"message": {"viewOnceMessageV2": {
                "message": {"conversation": "Synthetic identity regression."},
            }}}},
        },
    }


def _route(payload):
    return resolve_evolution_route(extract_evolution_messages(payload)[0], ROUTING)


ROUTING = Settings(**{
    **S, "evolution_allowed_chats": "101,102,303-404@g.us",
    "evolution_history_account": HistoryAccount(
        owner_jid="999@s.whatsapp.net", conversations={"101@s.whatsapp.net"},
        aliases={"101@lid": "102@s.whatsapp.net"},
    ),
})


def test_verified_aliases_device_jids_and_namespace_collisions():
    phone = _route(_event(chat="102:7@s.whatsapp.net"))
    lid = _route(_event(chat="101:4@lid", remoteJidAlt="102:2@s.whatsapp.net"))
    assert phone == lid
    assert lid.conversation_id == lid.sender_jid == "102@s.whatsapp.net"
    assert lid.contact_jids == {"101@lid", "102@s.whatsapp.net"}
    phone_message, = extract_evolution_messages(_event(chat="102@s.whatsapp.net"))
    assert resolve_evolution_route(phone_message, ROUTING.model_copy(update={
        "evolution_allowed_chats": "101@lid",
    })) == lid
    assert not is_chat_allowed("101@lid", ["101"], True)
    assert not is_chat_allowed("101@g.us", ["101"], True)
    assert not is_chat_allowed("101@broadcast", [], False)
    with pytest.raises(EvolutionIdentityRejected, match="unresolved_conversation"):
        _route(_event(chat="777@lid", remoteJidAlt="102@s.whatsapp.net"))
    with pytest.raises(EvolutionIdentityRejected, match="conflicting_conversation_alias"):
        _route(_event(remoteJidAlt="101@s.whatsapp.net"))
    with pytest.raises(EvolutionIdentityRejected, match="unauthorized_instance"):
        _route(_event(instance="unexpected"))


def test_group_sender_hints_and_outgoing_owner():
    group = "303-404@g.us"
    known = _route(_event(chat=group, participant="101:8@lid", participantAlt="102@s.whatsapp.net"))
    assert (known.conversation_id, known.sender_jid) == (group, "102@s.whatsapp.net")
    unknown = _route(_event(chat=group, participant="777@lid", participantAlt="102@s.whatsapp.net"))
    assert unknown.sender_jid is None and unknown.unresolved_sender == "777@lid"
    assert unknown.conversation_id == group
    outbound = _route(_event(chat=group, fromMe=True))
    assert outbound.sender_jid == "999@s.whatsapp.net"
    with pytest.raises(EvolutionIdentityRejected, match="conflicting_sender_alias"):
        _route(_event(chat=group, participant="101@lid", participantAlt="101@s.whatsapp.net"))
    conflicting = _event(chat=group, participant="101@lid")
    conflicting["data"]["participant"] = "101@s.whatsapp.net"
    with pytest.raises(EvolutionIdentityRejected, match="conflicting_sender_alias"):
        _route(conflicting)


@pytest.mark.parametrize("bad", [
    {"key": []}, {"key": {"id": "m", "remoteJid": "101@lid", "fromMe": "false"}},
    {"key": {"id": "m", "remoteJid": "101@lid"}}, {"messageTimestamp": None},
    {"messageTimestamp": True}, {"messageTimestamp": 1.25}, {"messageTimestamp": 10**100},
    {"message": []},
])
def test_malformed_rows_do_not_break_valid_webhook_batch(bad):
    event = _event()
    valid = event["data"]
    event["data"] = [{**valid, **bad}, valid]
    message, = extract_evolution_messages(event)
    assert message.message_timestamp.isoformat() == "2025-01-01T00:00:00+00:00"
    assert message.raw_message_key == valid["key"]


def test_legacy_queued_payload_alternates_are_checked():
    message, = extract_evolution_messages(_event())
    legacy = message.model_copy(update={
        "raw_message_key": {**message.raw_message_key, "remoteJidAlt": "101@s.whatsapp.net"},
    })
    with pytest.raises(EvolutionIdentityRejected, match="conflicting_conversation_alias"):
        resolve_evolution_route(legacy, ROUTING)
