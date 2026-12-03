"""PostgreSQL webhook leases; the caller owns each transaction."""
import uuid
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


WEBHOOK_MAX_ATTEMPTS = 4


@dataclass(frozen=True)
class WebhookClaim:
    event_id: uuid.UUID
    token: uuid.UUID
    attempt: int


class LeaseLost(RuntimeError):
    """The processing attempt no longer owns the event."""


class HistoricalWebhookConflict(RuntimeError):
    """A staged live delivery differs from the historical source under the same key."""


class LeaseBusy(RuntimeError):
    """An event is leased; redelivery must be retried after lease expiry."""


async def reject_busy_event(session: AsyncSession, external_message_id: str) -> None:
    """Distinguish a completed duplicate from a potentially orphaned lease."""
    status = (await session.execute(text(
        "SELECT status FROM webhook_events WHERE external_message_id=:external_id"
    ), {"external_id": external_message_id})).scalar_one_or_none()
    if status == "processing":
        raise LeaseBusy("webhook event is currently processing")


async def claim_webhook(session: AsyncSession, *, external_message_id: str, phone_number_id: str,
                        wa_id: str, message_type: str, lease_seconds: int = 300,
                        provider: str | None = None) -> WebhookClaim | None:
    """Claim new, queued, failed or expired events atomically."""
    if not 30 <= lease_seconds <= 3600:
        raise ValueError("invalid lease duration")
    result = await session.execute(text("""
        INSERT INTO webhook_events (id, external_message_id, phone_number_id, wa_id, message_type,
                                    status, processing_token, lease_expires_at, attempt_count, provider)
        VALUES (:id, :external_id, :phone, :wa, :kind, 'processing', :token,
                clock_timestamp() + (:seconds * interval '1 second'), :attempt, :provider)
        ON CONFLICT (external_message_id) DO UPDATE SET
          status='processing', processing_token=EXCLUDED.processing_token,
          lease_expires_at=clock_timestamp() + (:seconds * interval '1 second'),
          attempt_count=webhook_events.attempt_count+EXCLUDED.attempt_count, error_code=NULL, updated_at=clock_timestamp()
        WHERE webhook_events.dispatch_payload IS NULL
          AND (CAST(:provider AS varchar) IS NULL OR (
            webhook_events.provider=:provider AND webhook_events.phone_number_id=:phone
            AND webhook_events.wa_id=:wa AND webhook_events.message_type=:kind
          )) AND
          (webhook_events.status IN ('queued','failed') OR
          (webhook_events.status='processing' AND
            (webhook_events.lease_expires_at <= clock_timestamp() OR
             (webhook_events.lease_expires_at IS NULL AND webhook_events.processing_token IS NULL
              AND webhook_events.updated_at < clock_timestamp() - interval '1 hour'))))
        RETURNING id, processing_token, attempt_count
    """), {"id": uuid.uuid4(), "external_id": external_message_id, "phone": phone_number_id,
           "wa": wa_id, "kind": message_type, "token": uuid.uuid4(), "seconds": lease_seconds, "provider": provider, "attempt": int(provider != "history")})
    row = result.one_or_none()
    return WebhookClaim(row.id, row.processing_token, row.attempt_count) if row else None


async def heartbeat_webhook(session: AsyncSession, claim: WebhookClaim, lease_seconds: int = 300) -> bool:
    """Renew only an unexpired lease using an independent short transaction."""
    if not 30 <= lease_seconds <= 3600:
        raise ValueError("invalid lease duration")
    result = await session.execute(text("""
        UPDATE webhook_events SET lease_expires_at=clock_timestamp()+(:seconds * interval '1 second'),
          updated_at=clock_timestamp()
        WHERE id=:id AND processing_token=:token AND status='processing'
          AND lease_expires_at > clock_timestamp() RETURNING id
    """), {"id": claim.event_id, "token": claim.token, "seconds": lease_seconds})
    return result.one_or_none() is not None


async def finish_webhook(session: AsyncSession, claim: WebhookClaim, status: str, error_code: str | None = None) -> bool:
    """Finalize only the current owner."""
    if status not in {"completed", "failed", "rejected"}:
        raise ValueError("invalid webhook status")
    result = await session.execute(text("""
        UPDATE webhook_events SET status=:status, error_code=:error, processing_token=NULL,
          lease_expires_at=NULL, updated_at=clock_timestamp(),
          dispatch_payload=CASE WHEN :terminal THEN NULL ELSE dispatch_payload END,
          dispatch_after=CASE WHEN :terminal THEN NULL ELSE dispatch_after END
        WHERE id=:id AND processing_token=:token AND status='processing'
          AND lease_expires_at > clock_timestamp() RETURNING id
    """), {"id": claim.event_id, "token": claim.token, "status": status, "error": error_code,
           "terminal": status != "failed"})
    return result.one_or_none() is not None


async def lock_for_memory_write(session: AsyncSession, claim: WebhookClaim) -> dict | None:
    """Lock and validate ownership in the same transaction as memory persistence."""
    result = await session.execute(text("""
        SELECT dispatch_payload FROM webhook_events WHERE id=:id AND processing_token=:token
          AND status='processing' AND lease_expires_at > clock_timestamp() FOR UPDATE
    """), {"id": claim.event_id, "token": claim.token})
    row = result.one_or_none()
    if row is None:
        raise LeaseLost("webhook lease is no longer valid")
    return row.dispatch_payload


async def reserve_reply(session: AsyncSession, claim: WebhookClaim) -> bool:
    """Reserve one outbound attempt; commit before sending to prevent repeats.

    A crash after commit may lose the reply, because the external API does not
    provide an idempotency key. An ambiguous send must not be retried blindly.
    """
    await lock_for_memory_write(session, claim)
    result = await session.execute(text("""
        UPDATE webhook_events SET reply_attempted=true
        WHERE id=:id AND reply_attempted=false RETURNING id
    """), {"id": claim.event_id})
    return result.one_or_none() is not None


async def reserve_memory_delete(session: AsyncSession, claim: WebhookClaim) -> bool:
    """Record one deletion in the same transaction as the memory change."""
    await lock_for_memory_write(session, claim)
    result = await session.execute(text("""
        UPDATE webhook_events SET memory_delete_applied=true
        WHERE id=:id AND memory_delete_applied=false RETURNING id
    """), {"id": claim.event_id})
    return result.one_or_none() is not None


async def get_memory_source(session: AsyncSession, claim: WebhookClaim) -> uuid.UUID | None:
    """Find the source previously committed by this webhook."""
    return await session.scalar(text("""
        SELECT memory_source_id FROM webhook_events WHERE id=:id AND processing_token=:token
    """), {"id": claim.event_id, "token": claim.token})


async def record_memory_source(session: AsyncSession, claim: WebhookClaim, source_id: uuid.UUID) -> None:
    """Record successful persistence while the event row is locked in the same transaction."""
    await session.execute(text("""
        UPDATE webhook_events SET memory_source_id=:source_id
        WHERE id=:id AND processing_token=:token
    """), {"id": claim.event_id, "token": claim.token, "source_id": source_id})
