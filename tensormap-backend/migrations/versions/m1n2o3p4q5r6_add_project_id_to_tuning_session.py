"""add project_id to tuning_session

Revision ID: m1n2o3p4q5r6
Revises: l0m1n2o3p4q5
Create Date: 2026-12-30 09:05:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "m1n2o3p4q5r6"
down_revision: str | Sequence[str] | None = "l0m1n2o3p4q5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add project_id column, FK (ON DELETE CASCADE), and index to tuning_session, then backfill."""
    with op.batch_alter_table("tuning_session") as batch_op:
        batch_op.add_column(sa.Column("project_id", sa.UUID(), nullable=True))
        batch_op.create_index("ix_tuning_session_project_id", ["project_id"], unique=False)
        batch_op.create_foreign_key(
            "fk_tuning_session_project_id",
            "project",
            ["project_id"],
            ["id"],
            ondelete="CASCADE",
        )

    op.execute(
        sa.text(
            "UPDATE tuning_session "
            "SET project_id = ("
            "  SELECT model_basic.project_id FROM model_basic WHERE model_basic.id = tuning_session.model_id"
            ") "
            "WHERE project_id IS NULL"
        )
    )


def downgrade() -> None:
    """Remove project_id FK, index, and column from tuning_session."""
    with op.batch_alter_table("tuning_session") as batch_op:
        batch_op.drop_constraint("fk_tuning_session_project_id", type_="foreignkey")
        batch_op.drop_index("ix_tuning_session_project_id")
        batch_op.drop_column("project_id")
