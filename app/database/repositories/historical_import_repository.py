"""Batch checkpoints and provider-ID collision checks."""
from uuid import UUID

from sqlalchemy import and_, exists, func, or_, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased, load_only

from app.database.models.historical_import import HistoricalBatch, HistoricalItem
from app.database.models.memory import MemoryAuditLog, SourceMessage
from app.database.models.whatsapp import WebhookEvent, WhatsAppContact
from app.schemas.historical_import import HistoryItem


class HistoricalImportRepository:
    def __init__(self, session: AsyncSession, tenant: str, user: str):
        self.session = session
        self.scope = {"tenant_id": tenant, "user_id": user}

    async def lock_batch(self, batch_id: UUID) -> None:
        """Hold this lock in a separate transaction from batch checkpoints."""
        locked = await self.session.scalar(
            text("SELECT pg_try_advisory_xact_lock(hashtextextended(:key, 0))"),
            {"key": f"historical-import:{self.scope['tenant_id']}:{self.scope['user_id']}:{batch_id}"},
        )
        if not locked:
            raise RuntimeError("historical_batch_busy")

    async def batch(self, batch_id: UUID) -> HistoricalBatch | None:
        return await self.session.get(HistoricalBatch, {**self.scope, "batch_id": batch_id})

    async def start(self, batch_id: UUID, digest: str, count: int) -> None:
        await self.session.execute(insert(HistoricalBatch).values(
            **self.scope, batch_id=batch_id, approval_digest=digest, selected_count=count,
        ).on_conflict_do_nothing())
        batch = await self.batch(batch_id)
        if batch is None or batch.approval_digest != digest:
            raise ValueError("batch_selection_changed")
        await self.session.commit()

    async def items(self, batch_id: UUID) -> dict[str, HistoryItem]:
        rows = await self.session.scalars(select(HistoricalItem).filter_by(**self.scope, batch_id=batch_id)
                                         .order_by(HistoricalItem.updated_at, HistoricalItem.message_id))
        return {row.message_id: HistoryItem.model_validate(row.result) for row in rows}

    async def save(self, batch_id: UUID, result: HistoryItem) -> None:
        # Imported metadata is read from the source and disappears with the source.
        stored = result.model_dump(mode="json", exclude_none=True)
        if result.source_id is not None:
            for key in ("conversation_id", "message_timestamp", "direction", "sender_resolution"):
                stored.pop(key, None)
        stmt = insert(HistoricalItem).values(
            **self.scope, batch_id=batch_id, message_id=result.message_id, result=stored, attempts=1,
        )
        await self.session.execute(stmt.on_conflict_do_update(
            index_elements=["tenant_id", "user_id", "batch_id", "message_id"],
            set_={"result": stmt.excluded.result, "attempts": HistoricalItem.attempts + 1,
                  "updated_at": func.clock_timestamp()},
        ))
        await self.session.commit()

    async def source(self, external_id: str) -> SourceMessage | None:
        return await self.session.scalar(select(SourceMessage).filter_by(
            **self.scope, external_message_id=external_id,
        ).execution_options(populate_existing=True))

    async def event(self, external_id: str) -> WebhookEvent | None:
        """Read only lease and provider-key metadata. No webhook payload is loaded."""
        return await self.session.scalar(select(WebhookEvent).options(load_only(
            WebhookEvent.status, WebhookEvent.wa_id, WebhookEvent.phone_number_id,
            WebhookEvent.memory_source_id, WebhookEvent.provider,
        )).where(WebhookEvent.external_message_id == external_id)
            .execution_options(populate_existing=True))

    async def previously_used(self, external_id: str) -> bool:
        """Check the provider-global ID namespace without exposing another scope's rows.

        Legacy audit create entries survive deletion and reserve their provider ID.
        The same provider ID cannot be moved into the importing scope.
        """
        return bool(await self.session.scalar(select(
            exists().where(SourceMessage.external_message_id == external_id)
            | exists().where(
                MemoryAuditLog.target_type == "source_message",
                MemoryAuditLog.details["external_message_id"].astext == external_id,
            )
        )))

    async def deleted(self, external_id: str) -> bool:
        """Look up explicit tombstones and legacy create/delete audit pairs."""
        original = aliased(MemoryAuditLog)
        deleted = MemoryAuditLog
        return bool(await self.session.scalar(select(exists().where(
            original.target_type == "source_message",
            original.details["external_message_id"].astext == external_id,
            deleted.target_type == "source_message",
            deleted.action == "delete",
            deleted.target_id == original.target_id,
            deleted.tenant_id == original.tenant_id,
            deleted.user_id == original.user_id,
        ))))

    async def has_unidentified_deletions(self, phone_key: str, legacy_tenant: str) -> bool:
        """Fail closed if an old delete in this account's scopes has no recoverable ID."""
        deleted = MemoryAuditLog
        original = aliased(MemoryAuditLog)
        prior_id = exists().where(
            original.tenant_id == deleted.tenant_id, original.user_id == deleted.user_id,
            original.target_id == deleted.target_id, original.target_type == "source_message",
            original.details["external_message_id"].astext != "",
        )
        legacy_contact = exists().where(
            WhatsAppContact.phone_number_id == phone_key, WhatsAppContact.tenant_id == deleted.tenant_id,
            WhatsAppContact.user_id == deleted.user_id,
        )
        return bool(await self.session.scalar(select(exists().where(
            deleted.target_type == "source_message", deleted.action == "delete",
            or_(and_(deleted.tenant_id == self.scope["tenant_id"], deleted.user_id == self.scope["user_id"]),
                deleted.tenant_id == legacy_tenant, legacy_contact),
            ~prior_id,
        ))))
