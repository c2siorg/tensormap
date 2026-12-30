"""Business logic for persistent training jobs.

Replaces the old stateless fire-and-block training flow. A job is created
(PENDING) by the run endpoint, executed in a background thread (RUNNING), and
ends COMPLETED / FAILED / CANCELLED. Metrics are persisted per epoch by
``MetricsCallback`` and read back here for the API and Socket.IO catch-up.
"""

import asyncio
import contextlib
import csv
import io
import json
import os
import re
import uuid as uuid_pkg
from datetime import UTC, datetime

from sqlalchemy import delete as sa_delete
from sqlalchemy import update
from sqlalchemy import update as sa_update
from sqlmodel import Session, select

from app.database import engine
from app.exceptions import AppException
from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob, TrainingStatus
from app.models.training_metric import TrainingMetric
from app.models.tuning_session import TuningSession, TuningStatus
from app.shared.logging_config import get_logger

logger = get_logger(__name__)


def _parse_max_concurrent_jobs(raw: str | None, default: int = 3) -> int:
    """Safely parse MAX_CONCURRENT_TRAINING_JOBS with fallback and >= 1 clamping."""
    if raw is None:
        return default
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        logger.warning("Invalid MAX_CONCURRENT_TRAINING_JOBS=%r; falling back to %d", raw, default)
        return default


# Maximum number of jobs allowed to run concurrently. Counted across PENDING and
# RUNNING so a burst of quick requests can't all slip past before any flips to
# RUNNING (the spec's RUNNING-only check has that race).
MAX_CONCURRENT_TRAINING_JOBS = _parse_max_concurrent_jobs(os.getenv("MAX_CONCURRENT_TRAINING_JOBS"))

# Strong references to in-flight background tasks. Without this, asyncio may
# garbage-collect a fire-and-forget task mid-run (see asyncio.create_task docs).
_background_tasks: set[asyncio.Task] = set()

# Tasks keyed by job so a resume can wait until the previous worker has actually
# exited. A cancellation only flips the DB status; the Keras loop stops at the
# next epoch/batch boundary, and resuming before that would run two workers for
# the same job.
_active_job_tasks: dict[str, asyncio.Task] = {}


def _utcnow() -> datetime:
    return datetime.now(UTC)


def make_session() -> Session:
    """Create a new DB session bound to the app engine.

    Used as a session *factory* by background threads and Keras callbacks, which
    run outside the request lifecycle and must not share the request's session.
    """
    return Session(engine)


def create_training_job(
    model_id: int,
    project_id: uuid_pkg.UUID | None,
    hyperparams: dict | None,
    session: Session,
    reproducibility: dict | None = None,
) -> TrainingJob:
    """Persist a new job in the PENDING state and return it.

    Snapshot capture runs asynchronously in the background training thread
    (model_run) to keep the job creation request path fast and unblocked.
    """
    job = TrainingJob(
        model_id=model_id,
        project_id=project_id,
        hyperparams=hyperparams,
        status=TrainingStatus.PENDING,
        reproducibility=reproducibility,
    )
    session.add(job)
    session.commit()
    session.refresh(job)
    return job


def update_job_status(
    job_id: str,
    status: TrainingStatus,
    session: Session,
    error_message: str | None = None,
    *,
    allowed_statuses: tuple[TrainingStatus, ...] | None = None,
) -> bool:
    """Transition a job to ``status``, stamping timestamps and error as needed."""
    values = {"status": status}
    if status in (TrainingStatus.COMPLETED, TrainingStatus.FAILED, TrainingStatus.CANCELLED):
        values["completed_at"] = _utcnow()
    if status == TrainingStatus.RUNNING:
        job = session.get(TrainingJob, job_id)
        if job is not None and job.started_at is None:
            values["started_at"] = _utcnow()
    if error_message is not None:
        values["error_message"] = error_message[:2000]

    statement = update(TrainingJob).where(TrainingJob.id == job_id)
    if allowed_statuses is not None:
        statement = statement.where(TrainingJob.status.in_(allowed_statuses))
    result = session.execute(statement.values(**values))
    session.commit()
    if result.rowcount == 0:
        logger.warning(
            "update_job_status: transition %s -> %s for job %s did not apply",
            allowed_statuses,
            status,
            job_id,
        )
        return False
    if result.rowcount != 1:
        logger.warning("update_job_status: job %s matched %s rows", job_id, result.rowcount)
        return False
    return True


def get_job_metrics_grouped(job_id: str, session: Session) -> list[dict]:
    """Return the full metric history grouped into one dict per epoch.

    Shape: ``[{"epoch": 1, "loss": .., "accuracy": .., "val_loss": ..,
    "val_accuracy": ..}, ...]`` ordered by epoch ascending. Missing metrics for
    an epoch are omitted from that epoch's dict.
    """
    rows = session.exec(
        select(TrainingMetric).where(TrainingMetric.job_id == job_id).order_by(TrainingMetric.epoch)
    ).all()
    by_epoch: dict[int, dict] = {}
    for row in rows:
        by_epoch.setdefault(row.epoch, {"epoch": row.epoch})[row.metric_name] = row.metric_value
    return [by_epoch[e] for e in sorted(by_epoch)]


def get_latest_metrics(job_id: str, session: Session) -> dict:
    """Return the most recent epoch's metrics, or ``{}`` if none recorded yet."""
    grouped = get_job_metrics_grouped(job_id, session)
    return grouped[-1] if grouped else {}


def _sanitize_filename(name: str, fallback: str) -> str:
    """Return a filesystem- and header-safe base filename."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return cleaned or fallback


def export_job_metrics(job: TrainingJob, fmt: str, session: Session) -> tuple[str, str, str]:
    """Serialize a job's per-epoch metrics to CSV or JSON for download.

    Returns ``(content, media_type, filename)``.
    """
    metrics = get_job_metrics_grouped(job.id, session)
    model = session.get(ModelBasic, job.model_id) if job.model_id is not None else None
    model_name = model.model_name if model else None
    safe_name = _sanitize_filename(model_name or "", job.id)

    if fmt == "json":
        payload = {
            "job_id": job.id,
            "model_name": model_name,
            "status": job.status.value if hasattr(job.status, "value") else str(job.status),
            "metrics": metrics,
        }
        return json.dumps(payload, indent=2), "application/json", f"{safe_name}_metrics.json"

    # CSV: collect all metric keys in order of appearance, with "epoch" first.
    fieldnames: list[str] = ["epoch"]
    seen = {"epoch"}
    for row in metrics:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in metrics:
        writer.writerow(row)
    return buf.getvalue(), "text/csv", f"{safe_name}_metrics.csv"


def check_concurrency_limit(session: Session) -> None:
    """Raise HTTP 429 if the active-job limit is already reached."""
    active = session.exec(
        select(TrainingJob).where(TrainingJob.status.in_((TrainingStatus.PENDING, TrainingStatus.RUNNING)))
    ).all()
    if len(active) >= MAX_CONCURRENT_TRAINING_JOBS:
        raise AppException(
            429,
            f"Max concurrent training jobs reached ({MAX_CONCURRENT_TRAINING_JOBS}). Try again shortly.",
        )


def delete_training_job(job_id: str, session: Session) -> None:
    """Permanently delete a finished training job, its metrics, and its export artifacts.

    Active (PENDING/RUNNING or in-flight worker) jobs are rejected with HTTP 409.
    Export directory cleanup runs only after the DB commit succeeds.
    """
    job = session.get(TrainingJob, job_id)
    if job is None:
        raise AppException(404, "Training job not found")

    if job.status in (TrainingStatus.PENDING, TrainingStatus.RUNNING) or is_training_active(job_id):
        raise AppException(
            409,
            f"Cannot delete an active training job (status: {job.status.value}). Cancel it first.",
        )

    if job.tuning_session_id is not None:
        tuning_session = session.get(TuningSession, job.tuning_session_id)
        if tuning_session is not None and tuning_session.status in (TuningStatus.PENDING, TuningStatus.RUNNING):
            raise AppException(
                409,
                "Cannot delete a training run belonging to an active tuning session.",
            )

    finished_statuses = (TrainingStatus.COMPLETED, TrainingStatus.FAILED, TrainingStatus.CANCELLED)
    result = session.exec(
        sa_delete(TrainingJob).where(
            TrainingJob.id == job_id,
            TrainingJob.status.in_(finished_statuses),
        )
    )
    if result.rowcount == 0:
        session.rollback()
        raise AppException(409, "Cannot delete an active training job. Cancel it first.")

    session.exec(sa_update(TuningSession).where(TuningSession.best_job_id == job_id).values(best_job_id=None))
    session.exec(sa_delete(TrainingMetric).where(TrainingMetric.job_id == job_id))
    session.commit()

    from app.services.model_export import delete_exports_for_job_ids

    delete_exports_for_job_ids([job_id])


def orphan_recovery(session: Session | None = None) -> int:
    """Mark jobs left PENDING/RUNNING by a crash as FAILED.

    Called on startup: any job still 'active' in the DB cannot actually be
    running (the process that owned it is gone), so it is failed with a clear
    message. Returns the number of jobs recovered.
    """
    own_session = session is None
    session = session or make_session()
    try:
        orphans = session.exec(
            select(TrainingJob).where(TrainingJob.status.in_((TrainingStatus.PENDING, TrainingStatus.RUNNING)))
        ).all()
        for job in orphans:
            job.status = TrainingStatus.FAILED
            job.error_message = "Recovered orphaned job after restart"
            job.completed_at = _utcnow()
            session.add(job)
        if orphans:
            session.commit()
            logger.info("Orphan recovery: marked %d stale job(s) as failed", len(orphans))
        return len(orphans)
    finally:
        if own_session:
            session.close()


def _train_in_thread(
    model_name: str,
    job_id: str,
    loop: asyncio.AbstractEventLoop,
    resume: bool = False,
) -> None:
    """Run a training job in a worker thread with its own DB session.

    Owns the full lifecycle for the background run: status flips happen inside
    ``model_run`` via the callbacks; here we only guarantee the job is marked
    FAILED if training raises before/around the callbacks. ``resume`` continues
    a failed or cancelled job from its latest per-epoch checkpoint.
    """
    # Imported lazily to avoid importing TensorFlow at app startup.
    from app.callbacks.metrics_callback import schedule_room_emit
    from app.services.model_run import model_run
    from app.shared.training_events import training_event
    from app.socketio_instance import sio

    with make_session() as session:
        job = session.get(TrainingJob, job_id)
        if job is not None and job.status == TrainingStatus.CANCELLED:
            logger.info("Training job %s was cancelled before worker execution; skipping model_run", job_id)
            schedule_room_emit(
                sio,
                loop,
                job_id,
                training_event(
                    job_id,
                    "status",
                    status="cancelled",
                    phase=None,
                    epoch=None,
                    batch=None,
                    steps=None,
                ),
            )
            return

    with make_session() as session:
        try:
            model_run(model_name, session, loop=loop, job_id=job_id, resume=resume)
        except Exception as e:  # noqa: BLE001 - last-resort guard for the background thread
            logger.exception("Background training failed for job %s: %s", job_id, e)
            try:
                transitioned = update_job_status(
                    job_id,
                    TrainingStatus.FAILED,
                    session,
                    error_message=str(e),
                    allowed_statuses=(TrainingStatus.PENDING, TrainingStatus.RUNNING),
                )
            except Exception:  # noqa: BLE001
                logger.exception("Failed to mark job %s as failed", job_id)
            else:
                if transitioned:
                    with contextlib.suppress(Exception):
                        schedule_room_emit(
                            sio,
                            loop,
                            job_id,
                            training_event(
                                job_id,
                                "status",
                                status="failed",
                                phase=None,
                                epoch=None,
                                batch=None,
                                steps=None,
                                error=str(e),
                                error_message=str(e),
                            ),
                        )


def is_training_active(job_id: str) -> bool:
    """Return True while a worker task for ``job_id`` is still running in this process."""
    task = _active_job_tasks.get(job_id)
    return task is not None and not task.done()


def launch_training_job(
    model_name: str,
    job_id: str,
    loop: asyncio.AbstractEventLoop,
    resume: bool = False,
) -> None:
    """Schedule a training job to run in the background and return immediately.

    Uses ``asyncio.to_thread`` (training is blocking/CPU-bound) wrapped in a
    tracked task so the event loop keeps a strong reference until it finishes.
    """
    task = asyncio.create_task(asyncio.to_thread(_train_in_thread, model_name, job_id, loop, resume))
    _background_tasks.add(task)
    _active_job_tasks[job_id] = task

    def _forget(done: asyncio.Task) -> None:
        _background_tasks.discard(done)
        if _active_job_tasks.get(job_id) is done:
            _active_job_tasks.pop(job_id, None)

    task.add_done_callback(_forget)
