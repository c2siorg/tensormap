"""Tuning-session API: start, inspect, cancel, and apply-best hyperparameter tuning.

A tuning session creates multiple training-job trials with different
hyperparameter combinations.  Progress is streamed via Socket.IO to a
``tuning:{session_id}`` room.
"""

import asyncio
import csv
import io
import json
import re
import uuid as uuid_pkg
from datetime import UTC, datetime
from typing import Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse, Response
from sqlalchemy import update
from sqlmodel import Session, select

from app.database import get_db
from app.exceptions import AppException
from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob, TrainingStatus
from app.models.tuning_session import TuningSession, TuningStatus, TuningStrategy
from app.schemas.tuning import TuningStartRequest
from app.services.training_service import update_job_status
from app.services.tuning_service import (
    check_tuning_concurrency_limit,
    launch_tuning_session,
    resolve_trial_metric,
    tuning_service,
)
from app.shared.constants import SOCKETIO_DL_NAMESPACE, SOCKETIO_LISTENER
from app.shared.datetimes import isoformat_utc
from app.shared.logging_config import get_logger
from app.shared.training_events import training_event
from app.socketio_instance import sio

logger = get_logger(__name__)

router = APIRouter(prefix="/model", tags=["tuning"])


def _envelope(message: str, data) -> dict:
    """Standard success envelope used across the API."""
    return {"success": True, "message": message, "data": data}


@router.post("/tuning/{model_name}", status_code=202)
async def start_tuning(
    model_name: str,
    body: TuningStartRequest,
    project_id: uuid_pkg.UUID | None = Query(None, description="Optional project ID to scope model lookup."),
    db: Session = Depends(get_db),
) -> JSONResponse:
    """Create a tuning session and fire the background tuning loop.

    Returns 202 with the session ID, estimated duration, and trial count.
    """
    model_stmt = select(ModelBasic).where(ModelBasic.model_name == model_name)
    if project_id is not None:
        model_stmt = model_stmt.where(ModelBasic.project_id == project_id)
    model = db.exec(model_stmt).first()
    if model is None:
        raise AppException(404, "Model not found")
    if model.file_id is None or model.epochs is None or model.training_split is None:
        raise AppException(
            400,
            "Training configuration not set. Please configure training parameters first.",
        )

    # Reject early if we're already at the concurrency limit (raises 429).
    check_tuning_concurrency_limit(db)

    strategy = TuningStrategy(body.strategy)

    # Validate the whole search space so malformed/misconfigured inputs return
    # a clear 400 instead of silently failing or leaving the session stuck.
    tuning_service.validate_search_space(body.search_space, strategy)

    # Calculate trial count for grid search or take requested max_trials
    if strategy == TuningStrategy.GRID:
        combos = tuning_service.generate_grid_combinations(body.search_space)
        n_trials = len(combos)
    else:
        n_trials = body.max_trials

    # Create the tuning session.
    session_obj = TuningSession(
        model_id=model.id,
        strategy=strategy,
        search_space=body.search_space,
        max_trials=body.max_trials,
        metric=body.metric,
        direction=body.direction,
        early_stop_threshold=body.early_stop_threshold,
        total_trials=n_trials,
    )
    db.add(session_obj)
    db.commit()
    db.refresh(session_obj)

    # Estimate duration.
    estimated_seconds = tuning_service.estimate_session_duration(model.id, n_trials)

    logger.info(
        "Tuning session %s created for model '%s' (%s, %d trials)",
        session_obj.id,
        model_name,
        strategy.value,
        n_trials,
    )

    # Launch background tuning loop.
    loop = asyncio.get_running_loop()
    launch_tuning_session(session_obj.id, model_name, loop)

    return JSONResponse(
        status_code=202,
        content=_envelope(
            "Tuning session accepted",
            {
                "tuning_id": session_obj.id,
                "status": session_obj.status.value,
                "estimated_seconds": estimated_seconds,
                "n_trials": n_trials,
            },
        ),
    )


@router.get("/tuning")
def list_tuning_sessions(
    model_name: str = Query(...),
    project_id: uuid_pkg.UUID | None = Query(None, description="Optional project ID to scope model lookup."),
    db: Session = Depends(get_db),
) -> JSONResponse:
    """List all tuning sessions for a model, most recently created first."""
    model_stmt = select(ModelBasic).where(ModelBasic.model_name == model_name)
    if project_id is not None:
        model_stmt = model_stmt.where(ModelBasic.project_id == project_id)
    model = db.exec(model_stmt).first()
    if model is None:
        raise AppException(404, "Model not found")

    sessions = db.exec(
        select(TuningSession)
        .where(TuningSession.model_id == model.id)
        .order_by(TuningSession.created_at.desc(), TuningSession.id.desc())
    ).all()

    data = []
    for ts in sessions:
        best_hyperparams = None
        best_metric_value = None
        if ts.best_job_id:
            best_job = db.get(TrainingJob, ts.best_job_id)
            if best_job:
                best_hyperparams = best_job.hyperparams
                if best_job.status == TrainingStatus.COMPLETED:
                    best_metric_value = resolve_trial_metric(db, ts.best_job_id, ts.metric)

        data.append(
            {
                "tuning_id": ts.id,
                "model_id": ts.model_id,
                "strategy": ts.strategy.value,
                "metric": ts.metric,
                "direction": ts.direction,
                "best_job_id": ts.best_job_id,
                "best_hyperparams": best_hyperparams,
                "best_metric_value": best_metric_value,
                "status": ts.status.value,
                "total_trials": ts.total_trials,
                "completed_trials": ts.completed_trials,
                "early_stopped": ts.early_stopped,
                "created_at": isoformat_utc(ts.created_at),
                "completed_at": isoformat_utc(ts.completed_at),
            }
        )
    return JSONResponse(status_code=200, content=_envelope("Tuning sessions retrieved", data))


@router.get("/tuning/{tuning_id}")
def get_tuning_session(tuning_id: str, db: Session = Depends(get_db)) -> JSONResponse:
    """Return session status, all trial results, and best params."""
    ts = db.get(TuningSession, tuning_id)
    if ts is None:
        raise AppException(404, "Tuning session not found")

    # Gather trials (training_jobs linked to this session).
    trials = db.exec(
        select(TrainingJob).where(TrainingJob.tuning_session_id == tuning_id).order_by(TrainingJob.started_at)
    ).all()

    trial_data = []
    for job in trials:
        # Only expose metrics for completed trials using consistent fallback resolution.
        metric_val = resolve_trial_metric(db, job.id, ts.metric) if job.status == TrainingStatus.COMPLETED else None

        trial_data.append(
            {
                "job_id": job.id,
                "status": job.status.value,
                "hyperparams": job.hyperparams,
                "metric_value": metric_val,
                "started_at": isoformat_utc(job.started_at),
                "completed_at": isoformat_utc(job.completed_at),
            }
        )

    # Get best job hyperparams.
    best_hyperparams = None
    if ts.best_job_id:
        best_job = db.get(TrainingJob, ts.best_job_id)
        if best_job:
            best_hyperparams = best_job.hyperparams

    data = {
        "tuning_id": ts.id,
        "model_id": ts.model_id,
        "strategy": ts.strategy.value,
        "search_space": ts.search_space,
        "max_trials": ts.max_trials,
        "metric": ts.metric,
        "direction": ts.direction,
        "early_stop_threshold": ts.early_stop_threshold,
        "best_job_id": ts.best_job_id,
        "best_hyperparams": best_hyperparams,
        "status": ts.status.value,
        "total_trials": ts.total_trials,
        "completed_trials": ts.completed_trials,
        "early_stopped": ts.early_stopped,
        "created_at": isoformat_utc(ts.created_at),
        "completed_at": isoformat_utc(ts.completed_at),
        "trials": trial_data,
    }
    return JSONResponse(status_code=200, content=_envelope("Tuning session retrieved", data))


def _escape_csv_cell(value: object) -> object:
    """Neutralize formula-injection prefixes in CSV string cells/headers."""
    if isinstance(value, str) and value and value[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{value}"
    return value


@router.get("/tuning/{session_id}/export")
def export_tuning_trials(
    session_id: str,
    format: Literal["json", "csv"] = Query("json", description="Export format: json or csv"),
    db: Session = Depends(get_db),
) -> Response:
    """Download all trial results for a tuning session as JSON or CSV."""
    ts = db.get(TuningSession, session_id)
    if ts is None:
        raise AppException(404, "Tuning session not found")

    trials = db.exec(
        select(TrainingJob).where(TrainingJob.tuning_session_id == session_id).order_by(TrainingJob.started_at)
    ).all()

    trial_data = []
    for job in trials:
        metric_val = resolve_trial_metric(db, job.id, ts.metric) if job.status == TrainingStatus.COMPLETED else None
        duration_seconds = None
        if job.started_at and job.completed_at:
            duration_seconds = round((job.completed_at - job.started_at).total_seconds(), 3)
        trial_data.append(
            {
                "job_id": job.id,
                "status": job.status.value,
                "hyperparams": job.hyperparams or {},
                "metric_value": metric_val,
                "duration_seconds": duration_seconds,
                "started_at": isoformat_utc(job.started_at),
                "completed_at": isoformat_utc(job.completed_at),
            }
        )

    safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", session_id)
    if format == "json":
        payload = {
            "tuning_id": ts.id,
            "metric": ts.metric,
            "direction": ts.direction,
            "strategy": ts.strategy.value,
            "status": ts.status.value,
            "trials": trial_data,
        }
        return Response(
            content=json.dumps(payload, allow_nan=False),
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="tuning-{safe_id}.json"',
                "Access-Control-Expose-Headers": "Content-Disposition",
            },
        )

    hp_keys = sorted({k for row in trial_data for k in row["hyperparams"]})
    hp_headers = [_escape_csv_cell(f"hp_{k}") for k in hp_keys]
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["job_id", "status", "metric_value", "duration_seconds", "started_at", "completed_at", *hp_headers])
    for row in trial_data:
        writer.writerow(
            [
                _escape_csv_cell(row["job_id"]),
                _escape_csv_cell(row["status"]),
                "" if row["metric_value"] is None else row["metric_value"],
                "" if row["duration_seconds"] is None else row["duration_seconds"],
                row["started_at"] or "",
                row["completed_at"] or "",
                *(_escape_csv_cell(row["hyperparams"].get(k, "")) for k in hp_keys),
            ]
        )
    return Response(
        content=output.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="tuning-{safe_id}.csv"',
            "Access-Control-Expose-Headers": "Content-Disposition",
        },
    )


@router.delete("/tuning/{tuning_id}", status_code=204)
async def cancel_tuning(tuning_id: str, db: Session = Depends(get_db)) -> Response:
    """Cancel a tuning session.

    Sets the session status to CANCELLED and stamps completion timestamp.
    Running trials are also cancelled via the training cancellation mechanism
    with completed_at timestamps. Emits real-time Socket.IO cancellation events
    to the tuning session room and any active trial rooms.
    """
    ts = db.get(TuningSession, tuning_id)
    if ts is None:
        raise AppException(404, "Tuning session not found")

    # Atomically claim PENDING/RUNNING -> CANCELLED so concurrent DELETE
    # requests cannot both emit a terminal cancellation event.
    res = db.exec(
        update(TuningSession)
        .where(
            TuningSession.id == tuning_id,
            TuningSession.status.in_((TuningStatus.PENDING, TuningStatus.RUNNING)),
        )
        .values(status=TuningStatus.CANCELLED, completed_at=datetime.now(UTC))
    )
    db.commit()
    db.expire_all()

    if res.rowcount == 1:
        logger.info("Cancellation requested for tuning session %s", tuning_id)

        # Also cancel any currently running trial jobs.
        running_jobs = db.exec(
            select(TrainingJob).where(
                TrainingJob.tuning_session_id == tuning_id,
                TrainingJob.status.in_((TrainingStatus.PENDING, TrainingStatus.RUNNING)),
            )
        ).all()
        for job in running_jobs:
            transitioned = update_job_status(
                job.id,
                TrainingStatus.CANCELLED,
                db,
                error_message="Tuning session cancelled by user",
                allowed_statuses=(TrainingStatus.PENDING, TrainingStatus.RUNNING),
            )
            if not transitioned:
                continue
            try:
                await sio.emit(
                    SOCKETIO_LISTENER,
                    training_event(job.id, "status", status="cancelled"),
                    room=job.id,
                    namespace=SOCKETIO_DL_NAMESPACE,
                )
            except Exception:
                logger.warning("Failed to emit cancellation event to room for job %s", job.id)

        best_metric = resolve_trial_metric(db, ts.best_job_id, ts.metric) if ts.best_job_id else None

        try:
            await sio.emit(
                "tuning_progress",
                {
                    "type": "tuning_complete",
                    "status": "cancelled",
                    "best_job_id": ts.best_job_id,
                    "best_metric": best_metric,
                },
                room=f"tuning:{tuning_id}",
                namespace=SOCKETIO_DL_NAMESPACE,
            )
        except Exception:
            logger.warning("Failed to emit tuning cancellation event for session %s", tuning_id)

    return Response(status_code=204)


@router.post("/tuning/{tuning_id}/apply-best", status_code=200)
def apply_best_params(tuning_id: str, db: Session = Depends(get_db)) -> JSONResponse:
    """Copy the best trial's hyperparams to the model's training config.

    Uses the tuning service's ``apply_best_params`` which operates with its own
    session for atomicity.
    """
    ts = db.get(TuningSession, tuning_id)
    if ts is None:
        raise AppException(404, "Tuning session not found")
    if ts.status != TuningStatus.COMPLETED:
        raise AppException(400, "Tuning session is not completed yet")

    applied = tuning_service.apply_best_params(tuning_id)
    return JSONResponse(
        status_code=200,
        content=_envelope("Best hyperparams applied to model", {"applied_hyperparams": applied}),
    )
