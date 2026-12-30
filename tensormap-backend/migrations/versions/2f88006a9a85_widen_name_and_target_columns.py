"""widen name and target columns

Bring model_basic.model_name and model_configs up to the lengths the models declare, and drop
the length limit on target columns, which hold CSV headers of any length.

Revision ID: 2f88006a9a85
Revises: l0m1n2o3p4q5
Create Date: 2026-12-30 00:00:00.000000

"""

import sqlalchemy as sa
from alembic import op

revision = "2f88006a9a85"
down_revision = "l0m1n2o3p4q5"
branch_labels = None
depends_on = None

_OLD_TYPE = sa.String(length=50)


def upgrade():
    with op.batch_alter_table("model_basic") as batch_op:
        batch_op.alter_column(
            "model_name", existing_type=_OLD_TYPE, type_=sa.String(length=100), existing_nullable=False
        )
        batch_op.alter_column("target_field", existing_type=_OLD_TYPE, type_=sa.String(), existing_nullable=True)
    with op.batch_alter_table("model_configs") as batch_op:
        batch_op.alter_column(
            "parameter", existing_type=_OLD_TYPE, type_=sa.String(length=200), existing_nullable=False
        )
        batch_op.alter_column("value", existing_type=_OLD_TYPE, type_=sa.String(length=500), existing_nullable=False)
    with op.batch_alter_table("data_process") as batch_op:
        batch_op.alter_column("target", existing_type=_OLD_TYPE, type_=sa.String(), existing_nullable=False)


def downgrade():
    with op.batch_alter_table("data_process") as batch_op:
        batch_op.alter_column("target", existing_type=sa.String(), type_=_OLD_TYPE, existing_nullable=False)
    with op.batch_alter_table("model_configs") as batch_op:
        batch_op.alter_column("value", existing_type=sa.String(length=500), type_=_OLD_TYPE, existing_nullable=False)
        batch_op.alter_column(
            "parameter", existing_type=sa.String(length=200), type_=_OLD_TYPE, existing_nullable=False
        )
    with op.batch_alter_table("model_basic") as batch_op:
        batch_op.alter_column("target_field", existing_type=sa.String(), type_=_OLD_TYPE, existing_nullable=True)
        batch_op.alter_column(
            "model_name", existing_type=sa.String(length=100), type_=_OLD_TYPE, existing_nullable=False
        )
