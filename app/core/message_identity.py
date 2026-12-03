"""Conservative speaker attribution from provider metadata already stored with messages."""
from typing import Literal

Direction = Literal["inbound", "outbound", "unknown"]


def message_direction(conversation_id: str, metadata: dict) -> Direction:
    explicit = metadata.get("direction")
    from_me = metadata.get("from_me")
    by_flag = ("outbound" if from_me else "inbound") if isinstance(from_me, bool) else None
    if explicit in ("inbound", "outbound"):
        return explicit if by_flag is None or explicit == by_flag else "unknown"
    if by_flag is not None:
        return by_flag
    if metadata.get("wa_id") and conversation_id == f"wa:{metadata['wa_id']}":
        return "inbound"
    return "unknown"


def speaker_label(conversation_id: str, metadata: dict, contact_name: str | None = None) -> str:
    direction = message_direction(conversation_id, metadata)
    if direction == "outbound":
        return "Siz"
    if direction == "unknown":
        return "Göndərən təsdiqlənməyib"
    if conversation_id.endswith("@g.us"):
        if metadata.get("unresolved_sender_id"):
            return "Qrup üzvü (naməlum)"
        return metadata.get("sender_jid") or metadata.get("participant") or "Qrup üzvü (naməlum)"
    return contact_name or "Qarşı tərəf"
