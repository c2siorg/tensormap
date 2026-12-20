"""add learning_rate to model_basic

Revision ID: m1n2o3p4q5r6
Revises: l0m1n2o3p4q5
Create Date: 2026-12-20 00:00:00.000000

"""

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision = "m1n2o3p4q5r6"
down_revision = "l0m1n2o3p4q5"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("model_basic") as batch_op:
        batch_op.add_column(sa.Column("learning_rate", sa.Float(), nullable=True))


def downgrade():
    with op.batch_alter_table("model_basic") as batch_op:
        batch_op.drop_column("learning_rate")
