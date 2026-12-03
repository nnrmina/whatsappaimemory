"""Add webhook ownership leases.

Revision ID: 81f03d4f5b62
Revises: 0e4a18f14f01
"""
from alembic import op
import sqlalchemy as sa

revision = "81f03d4f5b62"
down_revision = "0e4a18f14f01"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("webhook_events", sa.Column("processing_token", sa.UUID(), nullable=True))
    op.add_column("webhook_events", sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("webhook_events", sa.Column("attempt_count", sa.Integer(), nullable=False, server_default=sa.text("0")))
    op.create_index("ix_webhook_events_lease_lookup", "webhook_events", ["status", "lease_expires_at"])


def downgrade() -> None:
    op.drop_index("ix_webhook_events_lease_lookup", table_name="webhook_events")
    op.drop_column("webhook_events", "attempt_count")
    op.drop_column("webhook_events", "lease_expires_at")
    op.drop_column("webhook_events", "processing_token")
