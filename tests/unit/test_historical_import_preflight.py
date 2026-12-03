"""Regression tests for fail-closed historical import previews."""
from app.services.historical_import_preflight import HistoryRecord, preview_history


def record(i, **overrides):
    data = dict(instance="test", message_id=str(i), chat_id="alice@s.whatsapp.net", from_me=False,
                timestamp=1700000000 + int(i), message={"conversation": "synthetic"})
    data.update(overrides)
    return HistoryRecord(**data)


def plan(records, *, chats=None, aliases=None, states=None):
    return preview_history(records, authorized_chats=chats or {("test", "alice@s.whatsapp.net")},
        verified_aliases=aliases or {}, existing_states=states or {})


def test_hundred_synthetic_records_and_original_chronology():
    records = [record(i, from_me=i % 2 == 0) for i in range(100)]
    states = {("test", str(i)): "never_seen" for i in range(100)}
    result = plan(records, states=states)
    assert result.counts == {"candidate": 100}
    assert {d.direction for d in result.decisions} == {"inbound", "outbound"}
    by_id = {d.message_id: d for d in result.decisions}
    assert int(by_id["0"].message_timestamp.timestamp()) == 1700000000


def test_conflicting_id_fails_closed_and_exact_duplicates_collapse():
    first = record(1)
    assert plan([first, first], states={("test", "1"): "never_seen"}).counts == {"candidate": 1}
    changed = record(1, message={"conversation": "different"})
    result = plan([first, changed], states={("test", "1"): "never_seen"})
    assert result.decisions[0].reason == "conflicting_provider_records"


def test_alias_requires_explicit_authorization_and_verified_mapping():
    item = record(1, chat_id="abc@lid")
    states = {("test", "1"): "never_seen"}
    assert plan([item], states=states).decisions[0].reason == "chat_not_authorized"
    chats = {("test", "abc@lid")}
    assert plan([item], chats=chats, states=states).decisions[0].reason == "unresolved_lid"
    result = plan([item], chats=chats, aliases={("test", "abc@lid"): "alice@s.whatsapp.net"}, states=states)
    assert result.decisions[0].conversation_id == "alice@s.whatsapp.net"


def test_missing_deletion_history_fails_closed_and_known_existing_is_duplicate():
    items = [record(i) for i in range(3)]
    states = {("test", "0"): "present", ("test", "1"): "deleted"}
    decisions = {d.message_id: d for d in plan(items, states=states).decisions}
    assert decisions["0"].action == "duplicate"
    assert decisions["1"].action == decisions["2"].action == "quarantine"


def test_group_sender_and_media_availability_are_not_invented():
    group = record(1, chat_id="group@g.us", participant=None, message={"audioMessage": {"url": "x"}})
    result = plan([group], chats={("test", "group@g.us")}, states={("test", "1"): "never_seen"})
    assert result.decisions[0].participant is None
    assert result.decisions[0].media_status == "missing_metadata"
