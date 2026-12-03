"""Candidate PostgreSQL memory-write fencing.

IMPORTANT:
- The caller owns the transaction.
- The lock and memory writes MUST use the same AsyncSession
  and transaction.
- The caller MUST NOT commit between validation and writes.
- No external API, ASR, LLM, or Qdrant operations should run
  while holding this lock.
- This helper does not itself persist memory.
"""

import uuid

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


class MemoryWriteLeaseLost(Exception):
    """Worker no longer owns the webhook processing lease."""


async def lock_webhook_for_memory_write(
    session: AsyncSession,
    *,
    event_id: uuid.UUID,
    processing_token: uuid.UUID,
) -> None:
    """Lock webhook ownership before memory writes.

    PostgreSQL holds the row lock until the surrounding
    transaction commits or rolls back.

    A stale or expired lease raises MemoryWriteLeaseLost.

    Call this immediately before writing memory, and keep
    the same transaction open through the final commit.
    """

    result = await session.execute(
        text("""
            SELECT id
            FROM webhook_events
            WHERE id = :event_id
              AND processing_token = :processing_token
              AND status = 'processing'
              AND lease_expires_at > clock_timestamp()
            FOR UPDATE
        """),
        {
            "event_id": event_id,
            "processing_token": processing_token,
        },
    )

    if result.one_or_none() is None:
        raise MemoryWriteLeaseLost(
            "Webhook lease expired, was replaced, "
            "or is no longer processing"
        )


async def validate_memory_write_fence(
    session: AsyncSession,
    *,
    event_id: uuid.UUID,
    processing_token: uuid.UUID,
) -> bool:
    """Return whether the current transaction still owns the lease.

    This check is informational unless the caller has already
    acquired the row lock in the SAME transaction.

    Never use this standalone check as write authorization.
    """

    result = await session.execute(
        text("""
            SELECT EXISTS (
                SELECT 1
                FROM webhook_events
                WHERE id = :event_id
                  AND processing_token = :processing_token
                  AND status = 'processing'
                  AND lease_expires_at > clock_timestamp()
            )
        """),
        {
            "event_id": event_id,
            "processing_token": processing_token,
        },
    )

    return bool(result.scalar_one())
