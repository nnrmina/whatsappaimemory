"""Authorize Evolution routes using typed JIDs and operator-verified aliases."""
import re
from collections.abc import Mapping
from dataclasses import dataclass

from app.core.config import Settings
from app.schemas.evolution import NormalizedEvolutionMessage

_PERSON = re.compile(r"([0-9]+)(?::[0-9]+)?@(s\.whatsapp\.net|lid)")
_GROUP = re.compile(r"[0-9]+(?:-[0-9]+)?@g\.us")


class EvolutionIdentityRejected(ValueError):
    """A stable rejection reason that contains no provider identifiers."""


@dataclass(frozen=True)
class EvolutionRoute:
    conversation_id: str
    contact_jids: frozenset[str]
    sender_jid: str | None
    unresolved_sender: str | None


def normalize_jid(value: str) -> str | None:
    """Strip device routing suffixes from person JIDs without changing their namespace."""
    if len(value) > 64:
        return None
    match = _PERSON.fullmatch(value)
    if match:
        return f"{match[1]}@{match[2]}"
    return value if _GROUP.fullmatch(value) else None


def is_chat_allowed(chat_id: str, allowed_chats: list[str], require_allowlist: bool) -> bool:
    """A bare number authorizes only the phone-number namespace."""
    jid = normalize_jid(chat_id)
    if jid is None:
        return False
    if not allowed_chats:
        return not require_allowlist
    allowed = {entry.strip().lower() for entry in allowed_chats}
    if chat_id in allowed or jid in allowed:
        return True
    return jid.endswith("@s.whatsapp.net") and jid.split("@", 1)[0] in allowed


def resolve_person_jid(jid: str | None, aliases: Mapping[str, str]) -> str | None:
    """Resolve a phone JID or an explicitly mapped LID."""
    normalized = normalize_jid(jid) if jid else None
    if normalized and normalized.endswith("@s.whatsapp.net"):
        return normalized
    return aliases.get(normalized) if normalized else None


def resolve_evolution_route(msg: NormalizedEvolutionMessage, settings: Settings) -> EvolutionRoute:
    """Resolve only verified aliases for the configured instance and keep group senders separate."""
    if (msg.instance != settings.evolution_instance_name
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,59}", msg.instance)):
        raise EvolutionIdentityRejected("unauthorized_instance")
    if msg.from_me != (msg.direction == "outbound"):
        raise EvolutionIdentityRejected("conflicting_direction")
    raw_key = msg.raw_message_key
    if "fromMe" in raw_key and raw_key["fromMe"] is not msg.from_me:
        raise EvolutionIdentityRejected("conflicting_direction")
    if any(name in raw_key and raw_key[name] != value for name, value in (
        ("id", msg.external_message_id), ("remoteJid", msg.chat_id),
    )):
        raise EvolutionIdentityRejected("conflicting_message_key")

    account = settings.evolution_history_account
    aliases = account.aliases if account else {}

    def person(jid: str | None) -> str | None:
        return resolve_person_jid(jid, aliases)

    chat = normalize_jid(msg.chat_id)
    group = bool(chat and chat.endswith("@g.us"))
    conversation = chat if group else person(chat)
    if conversation is None:
        raise EvolutionIdentityRejected("unresolved_conversation")
    chat_alt = raw_key.get("remoteJidAlt", msg.chat_id_alt)
    if chat_alt is not None:
        alternate = normalize_jid(chat_alt) if isinstance(chat_alt, str) else None
        if alternate != chat and (group or person(alternate) != conversation):
            raise EvolutionIdentityRejected("conflicting_conversation_alias")

    allowed = settings.evolution_allowed_chat_list
    required = settings.evolution_require_allowed_chats
    contact_jids = frozenset({conversation, *(lid for lid, phone in aliases.items() if phone == conversation)})
    if not any(is_chat_allowed(jid, allowed, required) for jid in contact_jids | {msg.chat_id}):
        raise EvolutionIdentityRejected("unauthorized_chat")

    primary = msg.participant
    normalized_sender = normalize_jid(primary) if primary else None
    sender = person(normalized_sender)
    if primary and (normalized_sender is None or normalized_sender.endswith("@g.us")):
        raise EvolutionIdentityRejected("invalid_sender")
    participant_alt = raw_key.get("participantAlt", msg.participant_alt)
    for alternate_sender, is_item in ((participant_alt, False), (msg.item_participant, True)):
        if alternate_sender is None:
            continue
        alternate = normalize_jid(alternate_sender) if isinstance(alternate_sender, str) else None
        if alternate is None or alternate.endswith("@g.us"):
            raise EvolutionIdentityRejected("invalid_sender")
        if alternate != normalized_sender and (
            (sender is not None and person(alternate) != sender)
            or (is_item and primary and sender is None)
        ):
            raise EvolutionIdentityRejected("conflicting_sender_alias")

    expected_sender = (account.owner_jid if account else None) if msg.from_me else (
        None if group else conversation
    )
    if expected_sender and sender and expected_sender != sender:
        raise EvolutionIdentityRejected("conflicting_sender_identity")
    if expected_sender and person(participant_alt) not in (None, expected_sender):
        raise EvolutionIdentityRejected("conflicting_sender_identity")
    # A provider participant on an outgoing message cannot identify the account owner.
    resolved = expected_sender if msg.from_me else expected_sender or sender
    unresolved = primary or participant_alt
    return EvolutionRoute(conversation, contact_jids, resolved,
                          unresolved if not resolved and not msg.from_me else None)
