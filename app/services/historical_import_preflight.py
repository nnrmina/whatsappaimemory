"""Pure, fail-closed planning primitives for a future historical importer.

This module does not read Evolution or write to the memory store.  A caller must
supply all variants of each provider ID and authoritative ownership/deletion
state before using a plan for anything other than preview.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class HistoryRecord(BaseModel):
    """One raw provider record; content is retained in memory and never logged."""

    model_config = ConfigDict(extra="forbid")
    instance: str = Field(min_length=1)
    message_id: str = Field(min_length=1)
    chat_id: str = Field(min_length=1)
    from_me: bool
    timestamp: int = Field(gt=0)
    message: dict
    participant: str | None = None


class HistoryDecision(BaseModel):
    instance: str
    message_id: str
    action: Literal["candidate", "duplicate", "quarantine"]
    reason: str
    conversation_id: str | None = None
    direction: Literal["inbound", "outbound"] | None = None
    participant: str | None = None
    message_timestamp: datetime | None = None
    media_status: Literal["not_audio", "metadata_only", "missing_metadata"] | None = None


class HistoryPreview(BaseModel):
    decisions: list[HistoryDecision]
    counts: dict[str, int]


def preview_history(
    records: list[HistoryRecord],
    *,
    authorized_chats: set[tuple[str, str]],
    verified_aliases: dict[tuple[str, str], str],
    existing_states: dict[tuple[str, str], Literal["present", "deleted", "never_seen", "unknown"]],
) -> HistoryPreview:
    """Classify records without side effects, excluding ambiguous ID groups.

    Authorization is exact and applies to the original JID before aliasing.
    ``never_seen`` must come from an authoritative tombstone-aware lookup, not
    merely from an absent source row. The caller must load *all* variants of
    each message ID, including those outside a selected page.
    """
    groups: dict[tuple[str, str], list[HistoryRecord]] = defaultdict(list)
    for record in records:
        groups[(record.instance, record.message_id)].append(record)
    decisions = []
    for (instance, message_id), variants in sorted(groups.items()):
        first = variants[0]
        base = {"instance": instance, "message_id": message_id}
        # Compare complete semantic fields; no content is included in output.
        signatures = [(r.chat_id, r.from_me, r.timestamp, r.participant, r.message) for r in variants]
        if any(signature != signatures[0] for signature in signatures[1:]):
            decisions.append(HistoryDecision(**base, action="quarantine", reason="conflicting_provider_records"))
            continue
        if (instance, first.chat_id) not in authorized_chats:
            decisions.append(HistoryDecision(**base, action="quarantine", reason="chat_not_authorized"))
            continue
        if first.chat_id.endswith("@lid"):
            conversation = verified_aliases.get((instance, first.chat_id))
            if not conversation or not conversation.endswith("@s.whatsapp.net"):
                decisions.append(HistoryDecision(**base, action="quarantine", reason="unresolved_lid"))
                continue
        elif first.chat_id.endswith(("@s.whatsapp.net", "@g.us")):
            conversation = first.chat_id
        else:
            decisions.append(HistoryDecision(**base, action="quarantine", reason="unsupported_chat_id"))
            continue
        state = existing_states.get((instance, message_id), "unknown")
        if state == "present":
            decisions.append(HistoryDecision(**base, action="duplicate", reason="already_present"))
            continue
        if state != "never_seen":
            decisions.append(HistoryDecision(**base, action="quarantine", reason="deleted_or_unknown_history"))
            continue
        try:
            timestamp = datetime.fromtimestamp(first.timestamp, tz=timezone.utc)
        except (ValueError, OverflowError, OSError):
            decisions.append(HistoryDecision(**base, action="quarantine", reason="invalid_timestamp"))
            continue
        audio = first.message.get("audioMessage")
        media = "not_audio"
        if isinstance(audio, dict):
            media = "metadata_only" if all(audio.get(k) for k in ("mediaKey", "directPath", "url")) else "missing_metadata"
        decisions.append(HistoryDecision(**base, action="candidate", reason="requires_import_validation",
            conversation_id=conversation, direction="outbound" if first.from_me else "inbound",
            participant=first.participant, message_timestamp=timestamp, media_status=media))
    counts = dict(Counter(item.action for item in decisions))
    return HistoryPreview(decisions=decisions, counts=counts)
