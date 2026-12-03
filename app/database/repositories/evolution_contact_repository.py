"""Account-local contact resolution that preserves existing memory ownership."""
import hashlib
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models.whatsapp import WhatsAppContact


class EvolutionContactConflict(ValueError):
    """Existing contacts do not provide an unambiguous ownership scope."""


@dataclass(frozen=True)
class EvolutionContactScope:
    tenant_id: str
    user_id: str
    conversation_id: str


async def resolve_evolution_contact(
    session: AsyncSession, *, phone_key: str, canonical_jid: str, equivalent_jids: frozenset[str],
    default_tenant: str, inbound_at: datetime | None, display_name: str | None,
) -> EvolutionContactScope:
    """Reuse existing scopes and serialize concurrent first deliveries for this account."""
    contact_model = WhatsAppContact
    # The transaction ends before ASR/LLM work begins.
    await session.execute(select(func.pg_advisory_xact_lock(func.hashtextextended(phone_key, 0))))
    account_contacts = select(contact_model).where(contact_model.phone_number_id == phone_key)
    normalized_jid = func.regexp_replace(contact_model.wa_id, r":[0-9]+@", "@")
    contacts = (await session.scalars(account_contacts.where(normalized_jid.in_(equivalent_jids))
                                     .order_by(contact_model.created_at, contact_model.wa_id))).all()

    scopes = {(contact.tenant_id, contact.user_id) for contact in contacts}
    if len(scopes) > 1:
        raise EvolutionContactConflict("conflicting_contact_ownership")
    if contacts:
        selected = next((contact for contact in contacts if contact.wa_id == canonical_jid), contacts[0])
        tenant, user = selected.tenant_id, selected.user_id
        # The former numeric-only default could put different identifier namespaces in one scope.
        legacy_users = {f"wa:{jid.split('@', 1)[0].split(':', 1)[0]}" for jid in equivalent_jids}
        if user in legacy_users and await session.scalar(select(account_contacts.where(
            contact_model.tenant_id == tenant, contact_model.user_id == user,
            normalized_jid.not_in(equivalent_jids),
        ).exists())):
            raise EvolutionContactConflict("legacy_contact_scope_collision")
    else:
        user = f"wa:{canonical_jid}"
        if len(user) > 64:
            user = "wa:" + hashlib.sha256(canonical_jid.encode()).hexdigest()[:60]
        if len(default_tenant) > 64:
            raise EvolutionContactConflict("invalid_evolution_tenant_scope")
        if await session.scalar(select(account_contacts.where(
            contact_model.tenant_id == default_tenant, contact_model.user_id == user,
        ).exists())):
            raise EvolutionContactConflict("contact_scope_already_assigned")
        selected = contact_model(phone_number_id=phone_key, wa_id=canonical_jid,
                                 tenant_id=default_tenant, user_id=user)
        session.add(selected)

    if inbound_at is not None:
        if selected.last_inbound_at is None or inbound_at > selected.last_inbound_at:
            selected.last_inbound_at = inbound_at
        if display_name and not selected.display_name:
            selected.display_name = display_name[:256]
    await session.flush()
    return EvolutionContactScope(selected.tenant_id, selected.user_id, selected.wa_id)
