"""Entity-aware temporal facts v1.

Candidate migration. Not part of the active Alembic revision chain.
"""

from alembic import op
import sqlalchemy as sa


revision = "entity_facts_v1"
down_revision = "38652143029b"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "facts",
        sa.Column(
            "subject_entity_id",
            sa.UUID(),
            nullable=True,
        ),
    )

    op.create_foreign_key(
        "fk_facts_subject_entity",
        "facts",
        "entities",
        ["subject_entity_id"],
        ["id"],
        ondelete="SET NULL",
    )

    op.create_index(
        "ix_facts_tenant_entity_pred_curr",
        "facts",
        [
            "tenant_id",
            "user_id",
            "subject_entity_id",
            "predicate",
            "is_current",
        ],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_facts_tenant_entity_pred_curr",
        table_name="facts",
    )

    op.drop_constraint(
        "fk_facts_subject_entity",
        "facts",
        type_="foreignkey",
    )

    op.drop_column(
        "facts",
        "subject_entity_id",
    )
