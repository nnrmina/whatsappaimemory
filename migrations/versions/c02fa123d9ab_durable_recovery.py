"""Persist vector deletion and webhook dispatch across process failures."""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision = "c02fa123d9ab"
down_revision = "b17c1eb91d4a"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint("vector_outbox_source_message_id_fkey", "vector_outbox", type_="foreignkey")
    op.add_column("vector_outbox", sa.Column("last_attempt_at", sa.DateTime(timezone=True)))
    op.create_index("ix_vector_outbox_recovery", "vector_outbox", ["status", "last_attempt_at"])
    op.add_column("webhook_events", sa.Column("provider", sa.String(16)))
    op.add_column("webhook_events", sa.Column("dispatch_payload", JSONB(none_as_null=True)))
    op.add_column("webhook_events", sa.Column("dispatch_after", sa.DateTime(timezone=True)))
    op.add_column("webhook_events", sa.Column("memory_source_id", UUID(as_uuid=True)))
    op.add_column("webhook_events", sa.Column("memory_delete_applied", sa.Boolean(), server_default=sa.false(), nullable=False))
    op.create_index("ix_webhook_dispatch_after", "webhook_events", ["dispatch_after"],
                    postgresql_where=sa.text("dispatch_payload IS NOT NULL"))


def downgrade() -> None:
    # Abort before dropping the only copy of work that could still be recovered.
    op.execute("""
        DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM webhook_events WHERE dispatch_payload IS NOT NULL)
               OR EXISTS (SELECT 1 FROM vector_outbox WHERE operation <> 'upsert' AND status <> 'synced') THEN
                RAISE EXCEPTION 'Drain durable recovery work before downgrade';
            END IF;
        END $$;
    """)
    op.execute("DELETE FROM vector_outbox WHERE operation <> 'upsert'")
    op.execute("""
        DELETE FROM vector_outbox ob WHERE NOT EXISTS (
            SELECT 1 FROM source_messages msg WHERE msg.id = ob.source_message_id
        )
    """)
    op.create_foreign_key("vector_outbox_source_message_id_fkey", "vector_outbox", "source_messages",
                          ["source_message_id"], ["id"], ondelete="CASCADE")
    op.drop_index("ix_vector_outbox_recovery", table_name="vector_outbox")
    op.drop_column("vector_outbox", "last_attempt_at")
    op.drop_index("ix_webhook_dispatch_after", table_name="webhook_events")
    for name in ("memory_source_id", "memory_delete_applied", "dispatch_after", "dispatch_payload", "provider"):
        op.drop_column("webhook_events", name)
