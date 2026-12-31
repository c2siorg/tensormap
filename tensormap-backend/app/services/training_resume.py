"""Resume an interrupted training job from its latest per-epoch checkpoint.

A job can only resume when its dataset fingerprint and effective training
configuration are unchanged since the first run, so the resumed epochs use the
same data and schedule as the original ones.
"""

import math
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, update
from sqlmodel import Session

from app.callbacks.resume_checkpoint import latest_checkpoint
from app.exceptions import AppException
from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob, TrainingStatus
from app.models.training_metric import TrainingMetric
from app.services.reproducibility import resolve_dataset_snapshot
from app.services.training_service import check_concurrency_limit, is_training_active
from app.shared.logging_config import get_logger

logger = get_logger(__name__)

RESUMABLE_STATUSES = (TrainingStatus.FAILED, TrainingStatus.CANCELLED)


def _snapshot_parts(job: TrainingJob) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the snapshot's dataset and training-config sections, validating their presence."""
    snapshot = job.reproducibility
    if not isinstance(snapshot, dict):
        raise AppException(
            409,
            "This job has no reproducibility snapshot, so TensorMap cannot verify that its dataset and "
            "training configuration are unchanged. Start a new training run instead.",
        )
    dataset = snapshot.get("dataset")
    config = snapshot.get("training_config")
    if not isinstance(dataset, dict) or not isinstance(config, dict):
        raise AppException(
            409,
            "This job has an incomplete reproducibility snapshot and cannot be resumed safely.",
        )
    return dataset, config


def _effective_config(job: TrainingJob, model: ModelBasic) -> dict[str, Any]:
    """Return the values the original run actually used, including job overrides."""
    hyperparams = job.hyperparams or {}
    return {
        "training_split": model.training_split,
        "target_field": model.target_field,
        "problem_type_id": model.model_type,
        "batch_size": hyperparams.get("batch_size") or model.batch_size,
        "optimizer": hyperparams.get("optimizer") or model.optimizer,
        "epochs": hyperparams.get("epochs") or model.epochs,
        "loss": model.loss,
        "metric": model.metric,
    }


def _validate_resume_against_snapshot(db: Session, job: TrainingJob, model: ModelBasic) -> int:
    """Verify the dataset and configuration are unchanged and return the original total epochs."""
    dataset, config = _snapshot_parts(job)

    if model.file_id is None:
        raise AppException(409, "The dataset used by this job is no longer attached to the model.")
    if str(dataset.get("file_id")) != str(model.file_id):
        raise AppException(409, "The model is now linked to a different dataset; this job cannot be resumed.")

    expected_fingerprint = dataset.get("fingerprint")
    current_dataset = resolve_dataset_snapshot(db, model.file_id)
    if not expected_fingerprint or current_dataset is None:
        raise AppException(409, "The dataset for this job is unavailable, so it cannot be resumed.")
    if current_dataset.get("fingerprint") != expected_fingerprint:
        raise AppException(
            409,
            "The dataset has changed since this job started. Resuming would train on different data; "
            "start a new training run instead.",
        )

    current_config = _effective_config(job, model)
    changed = sorted(field for field in current_config if config.get(field) != current_config[field])
    if changed:
        raise AppException(
            409,
            f"The training configuration changed since this job started ({', '.join(changed)}). "
            "Start a new training run instead.",
        )

    total_epochs = _parse_total_epochs(config.get("epochs"))
    if total_epochs is None:
        raise AppException(409, "The job snapshot does not record a usable epoch count.")
    return total_epochs


def prepare_resume(db: Session, job_id: str) -> dict[str, Any]:
    """Validate a resume request and atomically move the job back to PENDING.

    Metrics recorded after the checkpoint are removed because those epochs run again.
    The route uses the returned ``model_name`` to launch the worker. On any
    validation failure an ``AppException`` is raised and the job is untouched.
    """
    job = db.get(TrainingJob, job_id)
    if job is None:
        raise AppException(404, "Training job not found")
    if job.status not in RESUMABLE_STATUSES:
        raise AppException(
            409,
            f"Only failed or cancelled jobs can be resumed (this job is {job.status.value}).",
        )

    checkpoint = latest_checkpoint(job.id)
    if checkpoint is None:
        raise AppException(409, "This job has no checkpoint to resume from.")
    _checkpoint_path, completed_epoch = checkpoint

    model = db.get(ModelBasic, job.model_id)
    if model is None:
        raise AppException(404, "Model not found")

    total_epochs = _validate_resume_against_snapshot(db, job, model)
    if completed_epoch >= total_epochs:
        raise AppException(
            400,
            f"The latest checkpoint is already at epoch {completed_epoch} of {total_epochs}; nothing to resume.",
        )

    # A cancellation flips the DB status immediately, but the Keras loop exits at
    # the next epoch/batch boundary. Starting a second worker for the same job
    # before the first one has exited would let both write metrics and status.
    if is_training_active(job.id):
        raise AppException(
            409,
            "The previous training worker is still stopping. Wait a moment and resume again.",
        )

    check_concurrency_limit(db)

    result = db.execute(
        update(TrainingJob)
        .where(TrainingJob.id == job.id, TrainingJob.status.in_(RESUMABLE_STATUSES))
        .values(status=TrainingStatus.PENDING, completed_at=None, error_message=None)
    )
    if result.rowcount != 1:
        db.rollback()
        raise AppException(409, "The job changed state while resuming; try again.")
    db.execute(delete(TrainingMetric).where(TrainingMetric.job_id == job.id, TrainingMetric.epoch > completed_epoch))
    db.commit()
    db.refresh(job)

    logger.info(
        "Resuming training job %s for model '%s' from epoch %d of %d",
        job.id,
        model.model_name,
        completed_epoch,
        total_epochs,
    )
    return {
        "job_id": job.id,
        "model_name": model.model_name,
        "resumed_from_epoch": completed_epoch,
        "total_epochs": total_epochs,
        "status": job.status.value,
    }


def mark_resume_launch_failed(db: Session, job_id: str, error: str) -> None:
    """Return a job to FAILED if launching its resumed worker raised."""
    job = db.get(TrainingJob, job_id)
    if job is None or job.status != TrainingStatus.PENDING:
        return
    job.status = TrainingStatus.FAILED
    job.completed_at = datetime.now(UTC)
    job.error_message = error[:2000]
    db.add(job)
    db.commit()


def _parse_total_epochs(raw_epochs: Any) -> int | None:
    """Return a positive integer epoch count, or None if missing or invalid."""
    if isinstance(raw_epochs, bool) or (
        isinstance(raw_epochs, float) and (not math.isfinite(raw_epochs) or not raw_epochs.is_integer())
    ):
        return None
    try:
        total_epochs = int(raw_epochs)
    except (TypeError, ValueError):
        return None
    return total_epochs if total_epochs > 0 else None


def resume_state(job: TrainingJob) -> dict[str, Any]:
    """Return checkpoint metadata for the training-job read endpoint."""
    checkpoint = latest_checkpoint(job.id)
    checkpoint_epoch = checkpoint[1] if checkpoint else None
    resumable = job.status in RESUMABLE_STATUSES and checkpoint_epoch is not None

    if resumable and isinstance(job.reproducibility, dict):
        config = job.reproducibility.get("training_config")
        if isinstance(config, dict):
            total_epochs = _parse_total_epochs(config.get("epochs"))
            if total_epochs is not None and checkpoint_epoch >= total_epochs:
                resumable = False

    return {
        "checkpoint_epoch": checkpoint_epoch,
        "resumable": resumable,
    }
