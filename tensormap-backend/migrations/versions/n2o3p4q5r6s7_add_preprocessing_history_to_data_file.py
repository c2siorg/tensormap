"""add preprocessing_history to data_file

Revision ID: n2o3p4q5r6s7
Revises: l0m1n2o3p4q5
Create Date: 2026-12-20 00:00:00.000000

"""

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision = "n2o3p4q5r6s7"
down_revision = "l0m1n2o3p4q5"
branch_labels = None
depends_on = None


def upgrade():
    # Existing rows stay NULL: their preprocessing, if any, was never recorded.
    with op.batch_alter_table("data_file") as batch_op:
        batch_op.add_column(sa.Column("preprocessing_history", sa.JSON(), nullable=True))


def downgrade():
    with op.batch_alter_table("data_file") as batch_op:
        batch_op.drop_column("preprocessing_history")
