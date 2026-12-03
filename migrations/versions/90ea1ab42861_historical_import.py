"""Track bounded imports and index the legacy provider-ID safety lookup."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision = "90ea1ab42861"
down_revision = "c02fa123d9ab"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "historical_import_batches",
        sa.Column("tenant_id", sa.String(64), primary_key=True),
        sa.Column("user_id", sa.String(64), primary_key=True),
        sa.Column("batch_id", UUID(), primary_key=True),
        sa.Column("approval_digest", sa.String(64), nullable=False),
        sa.Column("selected_count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_table(
        "historical_import_items",
        sa.Column("tenant_id", sa.String(64), primary_key=True),
        sa.Column("user_id", sa.String(64), primary_key=True),
        sa.Column("batch_id", UUID(), primary_key=True),
        sa.Column("message_id", sa.String(100), primary_key=True),
        sa.Column("result", JSONB(), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(
            ["tenant_id", "user_id", "batch_id"],
            ["historical_import_batches.tenant_id", "historical_import_batches.user_id",
             "historical_import_batches.batch_id"], ondelete="CASCADE",
        ),
    )
    op.create_index("ix_memory_audit_provider_id", "memory_audit_logs",
                    [sa.text("(details ->> 'external_message_id')")])
    op.create_index("ix_source_external_id", "source_messages", ["external_message_id"])


def downgrade() -> None:
    op.drop_index("ix_source_external_id", table_name="source_messages")
    op.drop_index("ix_memory_audit_provider_id", table_name="memory_audit_logs")
    op.drop_table("historical_import_items")
    op.drop_table("historical_import_batches")
