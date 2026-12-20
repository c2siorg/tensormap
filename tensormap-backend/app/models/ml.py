import uuid as uuid_pkg
from datetime import datetime
from typing import TYPE_CHECKING, Optional

from sqlalchemy import JSON, Column, DateTime, ForeignKey, func
from sqlalchemy.dialects.postgresql import UUID as PgUUID
from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from app.models.project import Project


class ModelBasic(SQLModel, table=True):
    """Persisted ML model configuration (optimizer, loss, epochs, etc.)."""

    __tablename__ = "model_basic"

    id: int | None = Field(default=None, primary_key=True)
    model_name: str = Field(max_length=100, nullable=False, unique=True)  # Issue #3: increased from 50
    file_id: uuid_pkg.UUID | None = Field(
        default=None, sa_column=Column(PgUUID(as_uuid=True), ForeignKey("data_file.id"), index=True, nullable=True)
    )
    project_id: uuid_pkg.UUID | None = Field(
        sa_column=Column(PgUUID(as_uuid=True), ForeignKey("project.id", ondelete="CASCADE"), index=True, nullable=True)
    )
    model_type: int | None = Field(default=None, nullable=True)
    target_field: str | None = Field(default=None, max_length=50)
    training_split: float | None = Field(default=None, nullable=True)
    optimizer: str | None = Field(default=None, max_length=50, nullable=True)
    metric: str | None = Field(default=None, max_length=50, nullable=True)
    epochs: int | None = Field(default=None, nullable=True)
    batch_size: int | None = Field(default=None, nullable=True)
    # Saved learning rate. NULL means the optimizer's own default is used.
    learning_rate: float | None = Field(default=None, nullable=True)
    loss: str | None = Field(default=None, max_length=50, nullable=True)
    class_weight_mode: str | None = Field(default=None, max_length=50, nullable=True)
    # sa_column is required here because SQLModel infers nullable from the
    # Python type hint alone, which does not produce the correct DDL for JSON
    # columns.  Explicit Column(JSON, nullable=True) ensures the database
    # column is created with the right type and NULL constraint.
    graph_json: dict | None = Field(default=None, sa_column=Column(JSON, nullable=True))
    # graph_ir stores the validated IRGraph JSON (replaces model_configs KV table)
    graph_ir: dict | None = Field(default=None, sa_column=Column(JSON, nullable=True))
    created_on: datetime | None = Field(default=None, sa_column=Column(DateTime, server_default=func.now()))
    updated_on: datetime | None = Field(
        default=None, sa_column=Column(DateTime, server_default=func.now(), onupdate=func.now())
    )

    project: Optional["Project"] = Relationship(back_populates="models")
    file: Optional["DataFile"] = Relationship(back_populates="model_basic")
    configs: list["ModelConfigs"] = Relationship(
        back_populates="model",
        sa_relationship_kwargs={"cascade": "all,delete"},
    )


class ModelConfigs(SQLModel, table=True):
    """Flattened key-value pairs capturing the full model graph configuration."""

    __tablename__ = "model_configs"

    id: int | None = Field(default=None, primary_key=True)
    parameter: str = Field(max_length=200, nullable=False)  # Issue #3: flattened paths exceed 50 chars
    value: str = Field(max_length=500, nullable=False)  # Issue #3: values may be long
    model_id: int = Field(foreign_key="model_basic.id", index=True)
    created_on: datetime | None = Field(default=None, sa_column=Column(DateTime, server_default=func.now()))
    updated_on: datetime | None = Field(
        default=None, sa_column=Column(DateTime, server_default=func.now(), onupdate=func.now())
    )

    model: ModelBasic | None = Relationship(back_populates="configs")


# Resolve forward references
from app.models.data import DataFile  # noqa: E402

ModelBasic.model_rebuild()
