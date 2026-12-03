"""Candidate atomic webhook claim mechanism.

PostgreSQL-only. Not integrated into production services.
"""

import uuid
from datetime import timedelta

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


async def claim_webhook(
    session: AsyncSession,
    *,
    external_message_id: str,
    phone_number_id: str,
    wa_id: str,
    message_type: str,
    lease_seconds: int = 300,
):
    """Atomically claim a new, failed, queued, or expired event."""

    if not 30 <= lease_seconds <= 3600:
        raise ValueError("lease_seconds must be between 30 and 3600")

    token = uuid.uuid4()
    event_id = uuid.uuid4()

    stmt = text("""
        INSERT INTO webhook_events (
            id,
            external_message_id,
            phone_number_id,
            wa_id,
            message_type,
            status,
            processing_token,
            lease_expires_at,
            attempt_count
        )
        VALUES (
            :event_id,
            :external_message_id,
            :phone_number_id,
            :wa_id,
            :message_type,
            'processing',
            :token,
            CURRENT_TIMESTAMP + (:lease_seconds * INTERVAL '1 second'),
            1
        )
        ON CONFLICT (external_message_id)
        DO UPDATE SET
            status = 'processing',
            processing_token = EXCLUDED.processing_token,
            lease_expires_at = EXCLUDED.lease_expires_at,
            attempt_count = webhook_events.attempt_count + 1,
            error_code = NULL,
            updated_at = CURRENT_TIMESTAMP
        WHERE
            webhook_events.status IN ('failed', 'queued')
            OR (
                webhook_events.status = 'processing'
                AND webhook_events.lease_expires_at IS NOT NULL
                AND webhook_events.lease_expires_at <= CURRENT_TIMESTAMP
            )
        RETURNING id, processing_token, attempt_count
    """)

    result = await session.execute(
        stmt,
        {
            "event_id": event_id,
            "external_message_id": external_message_id,
            "phone_number_id": phone_number_id,
            "wa_id": wa_id,
            "message_type": message_type,
            "token": token,
            "lease_seconds": lease_seconds,
        },
    )

    row = result.one_or_none()

    if row is None:
        return None

    return {
        "event_id": row.id,
        "processing_token": row.processing_token,
        "attempt_count": row.attempt_count,
    }


async def finish_webhook(
    session: AsyncSession,
    *,
    event_id: uuid.UUID,
    processing_token: uuid.UUID,
    status: str,
    error_code: str | None = None,
) -> bool:
    """Only the current unexpired lease holder can finalize."""

    if status not in ("completed", "failed"):
        raise ValueError("Invalid final status")

    result = await session.execute(
        text("""
            UPDATE webhook_events
            SET
                status = :status,
                error_code = :error_code,
                processing_token = NULL,
                lease_expires_at = NULL,
                updated_at = CURRENT_TIMESTAMP
            WHERE id = :event_id
              AND processing_token = :processing_token
              AND status = 'processing'
              AND lease_expires_at > CURRENT_TIMESTAMP
            RETURNING id
        """),
        {
            "event_id": event_id,
            "processing_token": processing_token,
            "status": status,
            "error_code": error_code,
        },
    )

    return result.one_or_none() is not None


async def heartbeat_webhook(
    session: AsyncSession,
    *,
    event_id: uuid.UUID,
    processing_token: uuid.UUID,
    lease_seconds: int = 300,
) -> bool:
    """Extend an active lease owned by the current worker.

    The caller must commit this update promptly in a
    separate short-lived transaction.

    A committed heartbeat does not authorize arbitrary
    memory writes; those require additional fencing.
    """

    if not 30 <= lease_seconds <= 3600:
        raise ValueError(
            "lease_seconds must be between 30 and 3600"
        )

    result = await session.execute(
        text("""
            UPDATE webhook_events
            SET
                lease_expires_at =
                    clock_timestamp()
                    + (:lease_seconds * INTERVAL '1 second'),
                updated_at = clock_timestamp()
            WHERE id = :event_id
              AND processing_token = :processing_token
              AND status = 'processing'
              AND lease_expires_at > clock_timestamp()
            RETURNING id
        """),
        {
            "event_id": event_id,
            "processing_token": processing_token,
            "lease_seconds": lease_seconds,
        },
    )

    return result.one_or_none() is not None
