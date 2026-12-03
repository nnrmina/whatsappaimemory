"""Persist the outbound reply attempt marker.

Revision ID: b17c1eb91d4a
Revises: 81f03d4f5b62
"""
from alembic import op
import sqlalchemy as sa

revision = "b17c1eb91d4a"
down_revision = "81f03d4f5b62"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("webhook_events", sa.Column("reply_attempted", sa.Boolean(), nullable=False, server_default=sa.false()))
    # Existing events may already have sent a reply before a crash. Their
    # delivery state is unknowable, so avoid resending during recovery.
    op.execute("UPDATE webhook_events SET reply_attempted = true")


def downgrade() -> None:
    op.drop_column("webhook_events", "reply_attempted")
