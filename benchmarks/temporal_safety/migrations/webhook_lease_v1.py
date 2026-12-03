"""Candidate webhook processing lease migration."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID

revision = "webhook_lease_v1"
down_revision = "entity_facts_v1"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "webhook_events",
        sa.Column(
            "processing_token",
            UUID(as_uuid=True),
            nullable=True,
        ),
    )
    op.add_column(
        "webhook_events",
        sa.Column(
            "lease_expires_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )
    op.add_column(
        "webhook_events",
        sa.Column(
            "attempt_count",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
    )
    op.create_index(
        "ix_webhook_events_lease_lookup",
        "webhook_events",
        ["status", "lease_expires_at"],
    )


def downgrade():
    op.drop_index(
        "ix_webhook_events_lease_lookup",
        table_name="webhook_events",
    )
    op.drop_column("webhook_events", "attempt_count")
    op.drop_column("webhook_events", "lease_expires_at")
    op.drop_column("webhook_events", "processing_token")
