"""Training-job API: start, inspect, list, and cancel persistent training runs.

Supersedes the old stateless ``POST /model/run``. A run now returns immediately
(202) with a job id; progress and outcome are persisted and streamed via
Socket.IO rooms.

Note: TensorMap has no auth/user model, so jobs are scoped to a project rather
than an owner. ``get_job_or_404`` therefore returns 404 (not 403) for unknown
jobs; there is no per-user authorization to enforce.
"""

import asyncio
import csv
import io
import json
import math
from typing import Literal

from fastapi import APIRouter, Depends, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response
from sqlmodel import Session, select

from app.database import get_db, get_session
from app.exceptions import AppException
from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob, TrainingStatus
from app.schemas.training import (
    JobReproducibilityResponse,
    LRFinderData,
    LRFinderRequest,
    LRFinderResponse,
    TrainingStartRequest,
)
from app.services.dataset_quality import analyze_dataset_quality
from app.services.lr_finder import find_optimal_learning_rate
from app.services.training_preflight import model_dataset_shape_error
from app.services.training_resume import mark_resume_launch_failed, prepare_resume, resume_state
from app.services.training_service import (
    check_concurrency_limit,
    create_training_job,
    export_job_metrics,
    get_job_metrics_grouped,
    get_latest_metrics,
    launch_training_job,
    reserve_ephemeral_slot,
    update_job_status,
)
from app.shared.datetimes import isoformat_utc
from app.shared.logging_config import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/model", tags=["training"])


def get_job_or_404(job_id: str, db: Session = Depends(get_db)) -> TrainingJob:
    """Fetch a training job or raise 404. Injected into job-scoped endpoints."""
    job = db.get(TrainingJob, job_id)
    if job is None:
        raise AppException(404, "Training job not found")
    return job


def _envelope(message: str, data) -> dict:
    """Standard success envelope used across the API."""
    return {"success": True, "message": message, "data": data}


@router.post("/run", status_code=202)
async def start_training(request: TrainingStartRequest, db: Session = Depends(get_db)) -> JSONResponse:
    """Create a training job (PENDING), fire it in the background, return 202.

    Hyperparameters default to the model's saved training config; any provided
    in the request override them for this run.
    """
    model = db.exec(select(ModelBasic).where(ModelBasic.model_name == request.model_name)).first()
    if model is None or (request.project_id is not None and model.project_id != request.project_id):
        raise AppException(404, "Model not found")
    effective_epochs = request.epochs or model.epochs
    if model.file_id is None or effective_epochs is None or model.training_split is None:
        raise AppException(
            400,
            "Training configuration not set. Please configure training parameters first.",
        )

    from app.shared.enums import validate_metric_for_problem_type

    metric_err = validate_metric_for_problem_type(model.metric, model.model_type)
    if metric_err is not None:
        raise AppException(400, metric_err)

    # Reject early if we're already at the concurrency limit (raises 429).
    check_concurrency_limit(db)

    quality_body, quality_status = await run_in_threadpool(
        analyze_dataset_quality,
        db,
        file_id=model.file_id,
        target_field=model.target_field,
        problem_type_id=model.model_type,
        training_split=model.training_split,
    )
    quality_report = quality_body.get("data")
    if quality_status != 200 or not quality_body.get("success"):
        raise AppException(quality_status, quality_body.get("message", "Could not analyze dataset quality."))
    if quality_report and not quality_report.get("can_train", True):
        blocking_messages = [issue["message"] for issue in quality_report.get("issues", []) if issue.get("blocking")]
        message = "; ".join(blocking_messages) or "Resolve the blocking dataset quality issues before training."
        raise AppException(400, f"Dataset quality checks prevent training: {message}")

    shape_error = model_dataset_shape_error(model, quality_report, db)
    if shape_error:
        raise AppException(400, shape_error)

    hyperparams = {
        "optimizer": request.optimizer or model.optimizer,
        "lr": request.lr,
        "epochs": request.epochs or model.epochs,
        "batch_size": request.batch_size or model.batch_size,
    }
    if request.early_stopping:
        hyperparams["early_stopping"] = True
        if request.early_stopping_patience is not None:
            hyperparams["early_stopping_patience"] = request.early_stopping_patience
        if request.early_stopping_min_delta is not None:
            hyperparams["early_stopping_min_delta"] = request.early_stopping_min_delta
        if request.early_stopping_restore_best_weights is not None:
            hyperparams["early_stopping_restore_best_weights"] = request.early_stopping_restore_best_weights
        if request.early_stopping_monitor is not None:
            hyperparams["early_stopping_monitor"] = request.early_stopping_monitor
    if request.reduce_lr_on_plateau:
        hyperparams["reduce_lr_on_plateau"] = True
        if request.reduce_lr_patience is not None:
            hyperparams["reduce_lr_patience"] = request.reduce_lr_patience
        if request.reduce_lr_factor is not None:
            hyperparams["reduce_lr_factor"] = request.reduce_lr_factor
        if request.reduce_lr_min_lr is not None:
            hyperparams["reduce_lr_min_lr"] = request.reduce_lr_min_lr
        if request.reduce_lr_monitor is not None:
            hyperparams["reduce_lr_monitor"] = request.reduce_lr_monitor
    if request.restore_best_weights is not None:
        hyperparams["restore_best_weights"] = request.restore_best_weights
    if request.checkpoint_monitor is not None:
        hyperparams["checkpoint_monitor"] = request.checkpoint_monitor
    if request.checkpoint_mode is not None:
        hyperparams["checkpoint_mode"] = request.checkpoint_mode
    if request.checkpoint_min_delta is not None:
        hyperparams["checkpoint_min_delta"] = request.checkpoint_min_delta
    job = create_training_job(
        model_id=model.id,
        project_id=model.project_id,
        hyperparams=hyperparams,
        session=db,
        enforce_limit=True,
    )

    logger.info("Training job %s created for model '%s'", job.id, request.model_name)
    loop = asyncio.get_running_loop()
    launch_training_job(request.model_name, job.id, loop)

    return JSONResponse(
        status_code=202,
        content=_envelope("Training job accepted", {"job_id": job.id, "status": job.status.value}),
    )


@router.get("/training-jobs")
def list_training_jobs(
    model_name: str = Query(...),
    status: TrainingStatus | None = Query(None),
    db: Session = Depends(get_db),
) -> JSONResponse:
    """List jobs for a model with optional status filtering, most recently started first."""
    model = db.exec(select(ModelBasic).where(ModelBasic.model_name == model_name)).first()
    if model is None:
        raise AppException(404, "Model not found")

    stmt = select(TrainingJob).where(TrainingJob.model_id == model.id)
    if status is not None:
        stmt = stmt.where(TrainingJob.status == status)
    jobs = db.exec(stmt.order_by(TrainingJob.started_at.desc(), TrainingJob.id.desc())).all()
    data = [
        {
            "job_id": j.id,
            "model_id": j.model_id,
            "status": j.status.value,
            "started_at": isoformat_utc(j.started_at),
            "completed_at": isoformat_utc(j.completed_at),
            "hyperparams": j.hyperparams or {},
            **resume_state(j),
        }
        for j in jobs
    ]
    return JSONResponse(status_code=200, content=_envelope("Training jobs retrieved", data))


@router.get("/training-job/{job_id}")
def get_training_job(job: TrainingJob = Depends(get_job_or_404), db: Session = Depends(get_db)) -> JSONResponse:
    """Return a job's status, hyperparameters, and latest metrics."""
    data = {
        "job_id": job.id,
        "model_id": job.model_id,
        "status": job.status.value,
        "hyperparams": job.hyperparams,
        "started_at": isoformat_utc(job.started_at),
        "completed_at": isoformat_utc(job.completed_at),
        "error_message": job.error_message,
        "latest_metrics": get_latest_metrics(job.id, db),
        "reproducibility": job.reproducibility,
        **resume_state(job),
        "best_checkpoint": (job.analysis_cache or {}).get("best_checkpoint"),
    }
    return JSONResponse(status_code=200, content=_envelope("Training job retrieved", data))


@router.get("/training-job/{job_id}/reproducibility")
def get_job_reproducibility(job: TrainingJob = Depends(get_job_or_404)) -> JSONResponse:
    """Return reproducibility snapshot metadata for a training job."""
    resp = JobReproducibilityResponse(
        job_id=job.id,
        has_snapshot=job.reproducibility is not None,
        reproducibility=job.reproducibility,
    )
    return JSONResponse(status_code=200, content=_envelope("Reproducibility metadata retrieved", resp.model_dump()))


@router.get("/training-job/{job_id}/metrics")
def get_job_metrics(job: TrainingJob = Depends(get_job_or_404), db: Session = Depends(get_db)) -> JSONResponse:
    """Return the full per-epoch metric history for charts."""
    metrics = get_job_metrics_grouped(job.id, db)
    return JSONResponse(status_code=200, content=_envelope("Metrics retrieved", metrics))


@router.get("/training-job/{job_id}/metrics/export")
def export_job_metrics_endpoint(
    format: Literal["csv", "json"] = Query("csv", description="Export format: 'csv' or 'json'"),
    job: TrainingJob = Depends(get_job_or_404),
    db: Session = Depends(get_db),
) -> Response:
    """Download a training job's per-epoch metric history as CSV or JSON."""
    content, media_type, filename = export_job_metrics(job, format, db)
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.delete("/training-job/{job_id}", status_code=204)
async def cancel_training_job(job: TrainingJob = Depends(get_job_or_404), db: Session = Depends(get_db)) -> Response:
    """Request cancellation of a job.

    Only sets status=CANCELLED; the running training loop stops itself at the
    next epoch boundary via ``CancellationCheckCallback``. Cancelling an
    already-finished job is a no-op (still 204).
    """
    if job.status in (TrainingStatus.PENDING, TrainingStatus.RUNNING):
        transitioned = update_job_status(
            job.id,
            TrainingStatus.CANCELLED,
            db,
            allowed_statuses=(TrainingStatus.PENDING, TrainingStatus.RUNNING),
        )
        if not transitioned:
            return Response(status_code=204)
        logger.info("Cancellation requested for job %s", job.id)
        from app.shared.constants import SOCKETIO_DL_NAMESPACE, SOCKETIO_LISTENER
        from app.shared.training_events import training_event
        from app.socketio_instance import sio

        try:
            await sio.emit(
                SOCKETIO_LISTENER,
                training_event(job.id, "status", status="cancelled"),
                room=job.id,
                namespace=SOCKETIO_DL_NAMESPACE,
            )
        except Exception:
            logger.warning("Failed to emit cancellation event to room for job %s", job.id)
    return Response(status_code=204)


@router.post("/training-job/{job_id}/resume", status_code=202)
async def resume_training_job(job_id: str) -> JSONResponse:
    """Continue a failed or cancelled job from its latest per-epoch checkpoint.

    The dataset fingerprint and effective training configuration must still match
    the job's reproducibility snapshot; otherwise resuming would silently train on
    different data. The job moves back to PENDING before the worker is launched.
    """

    def _prepare_resume_in_thread() -> dict:
        with get_session() as worker_db:
            return prepare_resume(worker_db, job_id)

    def _mark_resume_launch_failed_in_thread(reason: str) -> None:
        with get_session() as worker_db:
            mark_resume_launch_failed(worker_db, job_id, reason)

    prepared = await run_in_threadpool(_prepare_resume_in_thread)
    loop = asyncio.get_running_loop()
    try:
        launch_training_job(prepared["model_name"], prepared["job_id"], loop, resume=True)
    except Exception as exc:  # noqa: BLE001 - surface a failed launch as a 500
        logger.exception("Failed to launch resumed training job %s", job_id)
        await run_in_threadpool(_mark_resume_launch_failed_in_thread, str(exc))
        raise AppException(500, "Could not start the resumed training job") from exc

    return JSONResponse(
        status_code=202,
        content=_envelope(
            "Training job resumed",
            {
                "job_id": prepared["job_id"],
                "status": prepared["status"],
                "resumed_from_epoch": prepared["resumed_from_epoch"],
                "total_epochs": prepared["total_epochs"],
            },
        ),
    )


def _build_compare_jobs_data(job_ids: str, db: Session) -> list[dict]:
    """Validate job_ids and return ordered per-job metric histories for comparison."""
    from app.models.training_metric import TrainingMetric

    # Parse, deduplicate (preserving order), and validate job_ids
    job_id_list = list(dict.fromkeys(jid.strip() for jid in job_ids.split(",") if jid.strip()))
    if not job_id_list:
        raise AppException(400, "No job IDs provided")
    if len(job_id_list) > 5:
        raise AppException(400, "Maximum 5 jobs allowed for comparison")

    # Verify all jobs exist
    jobs = db.exec(select(TrainingJob).where(TrainingJob.id.in_(job_id_list))).all()
    found_job_ids = {j.id for j in jobs}
    missing = sorted(set(job_id_list) - found_job_ids)
    if missing:
        raise AppException(404, f"Training jobs not found: {', '.join(missing)}")

    # Create a map for quick lookup and preserve the requested order
    jobs_map = {j.id: j for j in jobs}
    ordered_jobs = [jobs_map[jid] for jid in job_id_list]

    # Fetch metrics for all jobs in a single query and group by job_id and epoch
    all_metrics_rows = db.exec(
        select(TrainingMetric).where(TrainingMetric.job_id.in_(job_id_list)).order_by(TrainingMetric.epoch)
    ).all()
    metrics_by_job: dict[str, dict[int, dict]] = {}
    for row in all_metrics_rows:
        job_metrics = metrics_by_job.setdefault(row.job_id, {})
        epoch_entry = job_metrics.setdefault(row.epoch, {"epoch": row.epoch})
        val = row.metric_value
        if val is not None and (math.isnan(val) or math.isinf(val)):
            val = None
        epoch_entry[row.metric_name] = val

    result_jobs = []
    for job in ordered_jobs:
        job_metrics = metrics_by_job.get(job.id, {})
        metrics_list = [job_metrics[e] for e in sorted(job_metrics.keys())]

        result_jobs.append(
            {
                "job_id": job.id,
                "hyperparams": job.hyperparams,
                "status": job.status.value,
                "started_at": isoformat_utc(job.started_at),
                "completed_at": isoformat_utc(job.completed_at),
                "metrics": metrics_list,
            }
        )

    return result_jobs


@router.get("/compare")
def compare_jobs(
    job_ids: str = Query(..., description="Comma-separated list of training job UUIDs"),
    metric: str = Query("val_loss", description="Metric to compare"),
    db: Session = Depends(get_db),
) -> JSONResponse:
    """Aggregates metrics for multiple jobs for overlay chart comparison.

    Returns training metrics for up to 5 jobs, enabling multi-run comparison charts.

    Args:
        job_ids: Comma-separated list of training_job UUIDs (max 5)
        metric: Metric to compare (default: val_loss)

    Returns:
        {
            "success": true,
            "message": "Comparison data retrieved",
            "data": {
                "jobs": [
                    {
                        "job_id": "abc",
                        "hyperparams": {"optimizer": "adam", "lr": 0.001, ...},
                        "metrics": [
                            {"epoch": 1, "val_loss": 0.5, "val_accuracy": 0.8, ...},
                            ...
                        ]
                    },
                    ...
                ]
            }
        }
    """
    result_jobs = _build_compare_jobs_data(job_ids, db)
    return JSONResponse(
        status_code=200,
        content=_envelope("Comparison data retrieved", {"jobs": result_jobs, "metric": metric}),
    )


@router.get("/compare/export")
def export_compare_jobs(
    job_ids: str = Query(..., description="Comma-separated list of training job UUIDs"),
    metric: str = Query("val_loss", description="Metric to compare"),
    format: Literal["json", "csv"] = Query("json", description="Export format: json or csv"),
    db: Session = Depends(get_db),
) -> Response:
    """Download multi-run comparison metrics as JSON or CSV."""
    result_jobs = _build_compare_jobs_data(job_ids, db)

    if format == "json":
        payload = {"metric": metric, "jobs": result_jobs}
        return Response(
            content=json.dumps(payload, allow_nan=False),
            media_type="application/json",
            headers={
                "Content-Disposition": 'attachment; filename="training-comparison.json"',
                "Access-Control-Expose-Headers": "Content-Disposition",
            },
        )

    metric_names = sorted({key for job in result_jobs for entry in job["metrics"] for key in entry if key != "epoch"})
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["epoch", "job_id", "status", *metric_names])
    for job in result_jobs:
        for entry in job["metrics"]:
            writer.writerow(
                [
                    entry["epoch"],
                    job["job_id"],
                    job["status"],
                    *(entry.get(name, "") for name in metric_names),
                ]
            )
    return Response(
        content=output.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="training-comparison.csv"',
            "Access-Control-Expose-Headers": "Content-Disposition",
        },
    )


LR_FINDER_TIMEOUT_SECONDS = 120.0


def _run_lr_finder_with_slot(request: LRFinderRequest, db: Session) -> dict:
    with reserve_ephemeral_slot(db):
        return find_optimal_learning_rate(
            model_name=request.model_name,
            db=db,
            start_lr=request.start_lr,
            end_lr=request.end_lr,
            num_batches=request.num_batches,
            batch_size=request.batch_size,
            timeout_seconds=LR_FINDER_TIMEOUT_SECONDS,
        )


@router.post("/lr-find", response_model=LRFinderResponse)
async def run_learning_rate_finder(
    request: LRFinderRequest,
    db: Session = Depends(get_db),
) -> JSONResponse:
    """Run an automated learning rate range test profiler to discover the optimal learning rate."""
    results = await run_in_threadpool(_run_lr_finder_with_slot, request, db)

    validated = LRFinderData(**results).model_dump()
    return JSONResponse(
        status_code=200,
        content=_envelope("Learning rate range test completed successfully", validated),
    )
