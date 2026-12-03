"""WhatsApp identity mapping and webhook idempotency tables (Phase 6)."""
import uuid
from datetime import datetime

from sqlalchemy import DateTime, Index, Integer, String, UniqueConstraint, func, text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.database.postgres import Base


class WhatsAppContact(Base):
    """Authoritative mapping from Meta (phone_number_id, wa_id) to (tenant_id, user_id)."""

    __tablename__ = "whatsapp_contacts"
    __table_args__ = (
        UniqueConstraint("phone_number_id", "wa_id", name="uq_wa_phone_waid"),
        Index("ix_wa_contacts_tenant_user", "tenant_id", "user_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    phone_number_id: Mapped[str] = mapped_column(String(64), nullable=False)
    wa_id: Mapped[str] = mapped_column(String(64), nullable=False)
    tenant_id: Mapped[str] = mapped_column(String(64), nullable=False)
    user_id: Mapped[str] = mapped_column(String(64), nullable=False)
    display_name: Mapped[str | None] = mapped_column(String(256), nullable=True)
    last_inbound_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class WebhookEvent(Base):
    """Idempotency and processing state tracker keyed by WhatsApp message ID (`wamid`)."""

    __tablename__ = "webhook_events"
    __table_args__ = (
        UniqueConstraint("external_message_id", name="uq_webhook_external_msg_id"),
        Index("ix_webhook_events_status", "status"),
        Index("ix_webhook_events_lease_lookup", "status", "lease_expires_at"),
        Index("ix_webhook_dispatch_after", "dispatch_after",
              postgresql_where=text("dispatch_payload IS NOT NULL")),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    external_message_id: Mapped[str] = mapped_column(String(128), nullable=False)
    phone_number_id: Mapped[str] = mapped_column(String(64), nullable=False)
    wa_id: Mapped[str] = mapped_column(String(64), nullable=False)
    message_type: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued")
    processing_token: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    reply_attempted: Mapped[bool] = mapped_column(nullable=False, server_default=text("false"))
    provider: Mapped[str | None] = mapped_column(String(16))
    dispatch_payload: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True))
    dispatch_after: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    memory_source_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True))
    memory_delete_applied: Mapped[bool] = mapped_column(nullable=False, server_default=text("false"))
    error_code: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
