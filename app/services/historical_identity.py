"""Resolve historical owner, conversation and sender without inferring aliases."""
import re
from dataclasses import dataclass
from uuid import UUID

from app.core.config import Settings
from app.schemas.historical_import import HistoryAccount, ProviderKey
from app.services.evolution_identity import resolve_person_jid


class HistoryQuarantine(ValueError):
    """Provider data cannot be associated with an authorized source."""


@dataclass(frozen=True)
class HistoryIdentity:
    conversation_id: str
    sender_jid: str | None
    unresolved_sender: str | None


@dataclass(frozen=True)
class HistoricalIngestion:
    tenant_id: str
    user_id: str
    identity: HistoryIdentity
    fingerprint: str
    batch_id: UUID


class HistoryOwnership:
    """The import grant authorizes new rows in the existing dashboard scope."""

    def __init__(self, settings: Settings):
        account = settings.evolution_history_account
        tenant = settings.dashboard_tenant_id.strip()
        user = settings.dashboard_user_id.strip()
        instance = settings.evolution_instance_name
        if (account is None or not settings.dashboard_access_token or not tenant or not user
                or max(len(tenant), len(user)) > 64
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,59}", instance)):
            raise ValueError("history_ownership_not_configured")
        self.account: HistoryAccount = account
        self.tenant = tenant
        self.user = user
        self.instance = instance
        self.settings = settings

    def _person(self, jid: str) -> str | None:
        return resolve_person_jid(jid, self.account.aliases)

    def resolve(self, key: ProviderKey, participant: str | None) -> HistoryIdentity:
        """Grant access by exact raw JID and preserve unresolved participant IDs."""
        chat = key.remoteJid
        if chat not in self.account.conversations or chat not in self.settings.evolution_allowed_chat_list:
            raise HistoryQuarantine("conversation_not_granted")
        group = bool(re.fullmatch(r"[0-9]+(-[0-9]+)?@g\.us", chat))
        canonical = chat if group else self._person(chat)
        if canonical is None:
            raise HistoryQuarantine("unresolved_conversation_identity")
        if key.remoteJidAlt and key.remoteJidAlt != chat:
            if group or self._person(key.remoteJidAlt) != canonical:
                raise HistoryQuarantine("conflicting_conversation_alias")

        primary = key.participant or participant
        alternate = key.participantAlt
        known = self._person(primary) if primary else None
        if key.participant and participant and key.participant != participant:
            if known is None or self._person(participant) != known:
                raise HistoryQuarantine("conflicting_sender_identity")
        # An alternate provider value alone cannot establish a LID mapping.
        if alternate and primary and alternate != primary:
            if known is not None and self._person(alternate) != known:
                raise HistoryQuarantine("conflicting_sender_alias")
        direct_sender = self.account.owner_jid if key.fromMe else (None if group else canonical)
        if direct_sender and known and direct_sender != known:
            raise HistoryQuarantine("conflicting_sender_identity")
        return HistoryIdentity(
            conversation_id=canonical,
            sender_jid=direct_sender or known,
            unresolved_sender=primary if not direct_sender and not known else None,
        )
