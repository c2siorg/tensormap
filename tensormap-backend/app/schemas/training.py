"""Request/response schemas for the training-job API."""

import uuid as uuid_pkg
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.shared.enums import Optimizer


class TrainingStartRequest(BaseModel):
    """Request body for starting a training run.

    Only ``model_name`` is required; hyperparameters default to whatever was
    saved on the model via the training-config endpoint, so existing callers
    keep working. Any field provided here overrides the stored value for this
    run (recorded in the job's ``hyperparams``).
    """

    model_name: str = Field(min_length=1)
    project_id: uuid_pkg.UUID | None = None
    optimizer: Optimizer | None = None
    lr: float | None = Field(default=None, gt=0)
    epochs: int | None = Field(default=None, gt=0)
    batch_size: int | None = Field(default=None, gt=0)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    early_stopping: bool | None = None
    early_stopping_patience: int | None = Field(default=None, ge=1)
    early_stopping_min_delta: float | None = Field(default=None, ge=0.0)
    early_stopping_restore_best_weights: bool | None = None
    early_stopping_monitor: str | None = None
    reduce_lr_on_plateau: bool | None = None
    reduce_lr_patience: int | None = Field(default=None, ge=1)
    reduce_lr_factor: float | None = Field(default=None, gt=0.0, lt=1.0)
    reduce_lr_min_lr: float | None = Field(default=None, ge=0.0)
    reduce_lr_monitor: str | None = None
    restore_best_weights: bool | None = None
    checkpoint_monitor: str | None = None
    checkpoint_mode: Literal["auto", "min", "max"] | None = None
    checkpoint_min_delta: float | None = Field(default=None, ge=0.0)


class TrainingJobResponse(BaseModel):
    """Full detail for a single training job."""

    job_id: str
    model_id: int
    status: str
    hyperparams: dict | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    error_message: str | None = None
    latest_metrics: dict | None = None
    reproducibility: dict | None = None


class JobReproducibilityResponse(BaseModel):
    """Reproducibility metadata for a single training job."""

    job_id: str
    has_snapshot: bool
    reproducibility: dict | None = None


class TrainingJobSummary(BaseModel):
    """Lightweight job descriptor for list views."""

    job_id: str
    model_id: int
    status: str
    started_at: datetime | None = None
    completed_at: datetime | None = None
