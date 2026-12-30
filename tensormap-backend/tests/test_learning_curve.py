"""Tests for learning curve and generalization gap diagnostics endpoint."""

from uuid import uuid4

from fastapi.testclient import TestClient
from sqlmodel import Session

from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob, TrainingStatus
from app.models.training_metric import TrainingMetric


def _seed_job_with_metrics(db_session: Session, epoch_metrics: list[tuple[int, dict[str, float]]]) -> str:
    model = ModelBasic(model_name=f"lc_model_{uuid4().hex[:6]}", graph_ir={})
    db_session.add(model)
    db_session.commit()
    db_session.refresh(model)

    job_id = str(uuid4())
    db_session.add(TrainingJob(id=job_id, model_id=model.id, status=TrainingStatus.COMPLETED, hyperparams={}))
    for epoch, metrics in epoch_metrics:
        for name, value in metrics.items():
            db_session.add(TrainingMetric(job_id=job_id, epoch=epoch, metric_name=name, metric_value=value))
    db_session.commit()
    return job_id


def test_learning_curve_detects_overfitting(client: TestClient, db_session: Session):
    job_id = _seed_job_with_metrics(
        db_session,
        [
            (1, {"loss": 1.0, "val_loss": 1.05, "accuracy": 0.5}),
            (2, {"loss": 0.5, "val_loss": 0.55, "accuracy": 0.75}),
            (3, {"loss": 0.2, "val_loss": 0.75, "accuracy": 0.92}),
        ],
    )

    resp = client.get(f"/api/v1/model/analysis/{job_id}/learning-curve")
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["epochs_recorded"] == 3
    assert data["best_epoch"] == 2
    assert data["best_val_loss"] == 0.55
    assert data["loss_reduction_pct"] == 80.0
    assert data["final_generalization_gap"] == 0.55
    assert data["diagnosis"] == "overfitting"


def test_learning_curve_converged_and_error_cases(client: TestClient, db_session: Session):
    job_id = _seed_job_with_metrics(
        db_session,
        [
            (1, {"loss": 0.8, "val_loss": 0.85}),
            (2, {"loss": 0.4, "val_loss": 0.42}),
        ],
    )
    resp = client.get(f"/api/v1/model/analysis/{job_id}/learning-curve")
    assert resp.status_code == 200
    assert resp.json()["data"]["diagnosis"] == "converged"

    # 404 for missing job
    assert client.get(f"/api/v1/model/analysis/{uuid4()}/learning-curve").status_code == 404

    # 400 for job without recorded metrics
    empty_job_id = _seed_job_with_metrics(db_session, [])
    assert client.get(f"/api/v1/model/analysis/{empty_job_id}/learning-curve").status_code == 400
