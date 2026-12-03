"""Durable inbound jobs and fenced dispatch recovery in PostgreSQL."""
import uuid
from collections.abc import Mapping
from typing import Any

from sqlalchemy import and_, case, func, literal_column, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models.whatsapp import WebhookEvent
from app.database.repositories.webhook_repository import WEBHOOK_MAX_ATTEMPTS, WebhookClaim

_DISPATCH_COOLDOWN = literal_column("interval '30 seconds'")
_MAX_ATTEMPTS = WEBHOOK_MAX_ATTEMPTS
_Event = WebhookEvent


async def store_inbound(
    session: AsyncSession, *, provider: str, external_message_id: str,
    phone_number_id: str, wa_id: str, message_type: str, payload: dict[str, Any],
) -> uuid.UUID | None:
    """Write the normalized payload once and reserve its initial dispatch window."""
    stmt = insert(_Event).values(
        provider=provider, external_message_id=external_message_id, phone_number_id=phone_number_id,
        wa_id=wa_id, message_type=message_type, dispatch_payload=payload,
        dispatch_after=func.clock_timestamp() + _DISPATCH_COOLDOWN, status="queued",
    )
    return await session.scalar(stmt.on_conflict_do_update(
        constraint="uq_webhook_external_msg_id",
        set_={"provider": stmt.excluded.provider, "dispatch_payload": stmt.excluded.dispatch_payload,
              "dispatch_after": stmt.excluded.dispatch_after, "wa_id": stmt.excluded.wa_id,
              "message_type": stmt.excluded.message_type},
        where=and_(
            or_(and_(_Event.provider.is_(None), _Event.wa_id == wa_id),
                and_(_Event.provider == "history", _Event.dispatch_payload.is_(None),
                     _Event.memory_source_id.is_(None),
                     provider == "evolution")),
            _Event.status.in_(("queued", "failed", "processing")),
            _Event.phone_number_id == phone_number_id,
            or_(_Event.status != "processing", _Event.lease_expires_at.is_not(None)),
            _Event.attempt_count < _MAX_ATTEMPTS,
        ),
    ).returning(_Event.id))


def _expired_lease():
    now = func.clock_timestamp()
    return and_(_Event.status == "processing", _Event.lease_expires_at <= now)


async def reserve_due_dispatches(session: AsyncSession, limit: int = 100) -> list[uuid.UUID]:
    """Reap final expired leases and reserve due publications without competing sweepers."""
    expired = select(_Event.id).where(
        _Event.dispatch_payload.is_not(None), _expired_lease(), _Event.attempt_count >= _MAX_ATTEMPTS,
    ).order_by(_Event.lease_expires_at).limit(limit).with_for_update(skip_locked=True)
    await session.execute(update(_Event).where(_Event.id.in_(expired)).values(
        status="exhausted", error_code="lease_expired", processing_token=None, lease_expires_at=None,
        dispatch_payload=None, dispatch_after=None, updated_at=func.clock_timestamp(),
    ))
    due = select(_Event.id).where(
        _Event.dispatch_payload.is_not(None), _Event.attempt_count < _MAX_ATTEMPTS,
        _Event.dispatch_after <= func.clock_timestamp(),
        or_(_Event.status.in_(("queued", "failed")), _expired_lease()),
    ).order_by(_Event.dispatch_after, _Event.id).limit(limit).with_for_update(skip_locked=True)
    reserved = await session.scalars(update(_Event).where(_Event.id.in_(due)).values(
        # updated_at anchors processing backoff; publication must not restart it.
        updated_at=_Event.updated_at,
        dispatch_after=func.clock_timestamp() + _DISPATCH_COOLDOWN,
    ).returning(_Event.id))
    return list(reserved)


async def claim_dispatch(
    session: AsyncSession, event_id: uuid.UUID,
) -> tuple[WebhookClaim, str, Mapping[str, Any]] | None:
    """Claim one delivery and count the attempt independently of the Celery message."""
    token = uuid.uuid4()
    now = func.clock_timestamp()
    row = (await session.execute(update(_Event).where(
        _Event.id == event_id, _Event.dispatch_payload.is_not(None),
        _Event.attempt_count < _MAX_ATTEMPTS,
        or_(_Event.status == "queued", _expired_lease(),
            and_(_Event.status == "failed", _Event.updated_at + _retry_interval() <= now)),
    ).values(
        status="processing", processing_token=token,
        lease_expires_at=now + literal_column("interval '300 seconds'"),
        attempt_count=_Event.attempt_count + 1, updated_at=now,
    ).returning(_Event.attempt_count, _Event.provider, _Event.dispatch_payload))).one_or_none()
    if row is None:
        return None
    return WebhookClaim(event_id, token, row.attempt_count), row.provider, row.dispatch_payload


def _retry_interval():
    return case(
        (_Event.attempt_count <= 1, literal_column("interval '10 seconds'")),
        (_Event.attempt_count == 2, literal_column("interval '20 seconds'")),
        else_=literal_column("interval '40 seconds'"),
    )


async def finish_dispatch(
    session: AsyncSession, claim: WebhookClaim, error_code: str | None, *, rejected: bool = False,
) -> str | None:
    """Finalize only the current attempt and scrub normalized data on terminal states."""
    now = func.clock_timestamp()
    status = "completed"
    if rejected:
        status = "rejected"
    elif error_code is not None:
        status = "exhausted" if claim.attempt >= _MAX_ATTEMPTS else "failed"
    payload = None if status != "failed" else _Event.dispatch_payload
    dispatch_after = now + _retry_interval() if status == "failed" else None
    return await session.scalar(update(_Event).where(
        _Event.id == claim.event_id, _Event.processing_token == claim.token,
        _Event.status == "processing", _Event.lease_expires_at > now,
    ).values(
        status=status, dispatch_payload=payload, dispatch_after=dispatch_after,
        error_code=error_code, processing_token=None, lease_expires_at=None, updated_at=now,
    ).returning(_Event.status))
