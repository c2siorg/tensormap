"""Learning curve and generalization gap diagnostics from persisted TrainingMetric rows."""

import math
from collections import defaultdict
from typing import Any

from sqlmodel import Session, select

from app.models.training_job import TrainingJob
from app.models.training_metric import TrainingMetric


def _finite_or_none(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def compute_learning_curve_diagnostics(job_id: str, db: Session) -> dict[str, Any]:
    """Compute per-epoch learning curves, generalization gap, best epoch, and diagnosis."""
    job = db.get(TrainingJob, job_id)
    if job is None:
        raise LookupError(f"Training job not found: {job_id}")

    rows = db.exec(
        select(TrainingMetric).where(TrainingMetric.job_id == job_id).order_by(TrainingMetric.epoch, TrainingMetric.id)
    ).all()
    if not rows:
        raise ValueError(f"No training metrics recorded for job {job_id}")

    by_epoch: dict[int, dict[str, float | None]] = defaultdict(dict)
    for row in rows:
        by_epoch[row.epoch][row.metric_name] = _finite_or_none(row.metric_value)

    series: list[dict[str, Any]] = []
    for epoch in sorted(by_epoch):
        metrics = by_epoch[epoch]
        train_loss = metrics.get("loss")
        val_loss = metrics.get("val_loss")
        gap = round(val_loss - train_loss, 6) if train_loss is not None and val_loss is not None else None
        extra = {k: v for k, v in metrics.items() if k not in {"loss", "val_loss"}}
        series.append(
            {
                "epoch": epoch,
                "loss": train_loss,
                "val_loss": val_loss,
                "generalization_gap": gap,
                "metrics": extra,
            }
        )

    val_points = [(pt["epoch"], pt["val_loss"]) for pt in series if pt["val_loss"] is not None]
    train_points = [(pt["epoch"], pt["loss"]) for pt in series if pt["loss"] is not None]

    best_epoch: int | None = None
    best_val_loss: float | None = None
    best_train_loss: float | None = None
    if val_points:
        best_epoch, best_val_loss = min(val_points, key=lambda item: item[1])
    if train_points:
        best_train_epoch, best_train_loss = min(train_points, key=lambda item: item[1])
        if best_epoch is None:
            best_epoch = best_train_epoch

    loss_reduction_pct: float | None = None
    if len(train_points) >= 2 and train_points[0][1] > 0:
        loss_reduction_pct = round((train_points[0][1] - train_points[-1][1]) / train_points[0][1] * 100.0, 2)

    diagnosis = _classify_curve(series, train_points, val_points, best_epoch, best_val_loss)

    return {
        "job_id": job_id,
        "status": job.status.value,
        "epochs_recorded": len(series),
        "best_epoch": best_epoch,
        "best_train_loss": best_train_loss,
        "best_val_loss": best_val_loss,
        "loss_reduction_pct": loss_reduction_pct,
        "final_generalization_gap": series[-1]["generalization_gap"],
        "diagnosis": diagnosis,
        "series": series,
    }


def _classify_curve(
    series: list[dict[str, Any]],
    train_points: list[tuple[int, float]],
    val_points: list[tuple[int, float]],
    best_epoch: int | None,
    best_val_loss: float | None,
) -> str:
    if len(series) < 2:
        return "insufficient_data"
    if len(train_points) >= 2 and train_points[-1][1] > train_points[0][1] * 1.25:
        return "diverging"
    if not val_points:
        return "training_only"
    final_gap = series[-1]["generalization_gap"]
    final_val = val_points[-1][1]
    if best_epoch is not None and best_epoch < series[-1]["epoch"] and best_val_loss is not None:
        val_rebound = best_val_loss > 0 and (final_val - best_val_loss) / best_val_loss > 0.1
        if val_rebound or (final_gap is not None and final_gap > 0.1):
            return "overfitting"
    return "converged"
