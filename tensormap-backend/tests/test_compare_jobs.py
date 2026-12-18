"""Tests for GET /api/v1/model/compare."""

from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine
from sqlmodel.pool import StaticPool

from app.database import get_db
from app.main import app
from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob, TrainingStatus
from app.models.training_metric import TrainingMetric
from app.shared.enums import ProblemType


def _setup_client():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)

    with Session(engine) as session:
        model = ModelBasic(model_name="cmp_model", model_type=ProblemType.CLASSIFICATION)
        session.add(model)
        session.commit()
        session.refresh(model)

        j1 = TrainingJob(id="job-1", model_id=model.id, status=TrainingStatus.COMPLETED, hyperparams={"lr": 0.01})
        j2 = TrainingJob(id="job-2", model_id=model.id, status=TrainingStatus.COMPLETED, hyperparams={"lr": 0.001})
        session.add_all([j1, j2])
        session.commit()

        session.add_all(
            [
                TrainingMetric(job_id="job-1", epoch=2, metric_name="val_loss", metric_value=0.3),
                TrainingMetric(job_id="job-1", epoch=1, metric_name="val_loss", metric_value=0.5),
                TrainingMetric(job_id="job-2", epoch=1, metric_name="val_loss", metric_value=float("inf")),
            ]
        )
        session.commit()

    def override_get_db():
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    return TestClient(app)


def test_compare_jobs_preserves_order_and_groups_metrics():
    """GET /api/v1/model/compare batches metrics, preserves order, and sanitizes NaN."""
    client = _setup_client()
    try:
        resp = client.get("/api/v1/model/compare?job_ids=job-2,job-1&metric=val_loss")
        assert resp.status_code == 200
        jobs = resp.json()["data"]["jobs"]
        assert [j["job_id"] for j in jobs] == ["job-2", "job-1"]
        assert jobs[0]["metrics"] == [{"epoch": 1, "val_loss": None}]
        assert jobs[1]["metrics"] == [
            {"epoch": 1, "val_loss": 0.5},
            {"epoch": 2, "val_loss": 0.3},
        ]
    finally:
        app.dependency_overrides.clear()


def test_compare_jobs_missing_ids_sorted_404():
    """GET /api/v1/model/compare returns deterministic sorted missing IDs in 404."""
    client = _setup_client()
    try:
        resp = client.get("/api/v1/model/compare?job_ids=job-z,job-a")
        assert resp.status_code == 404
        assert resp.json()["message"] == "Training jobs not found: job-a, job-z"
    finally:
        app.dependency_overrides.clear()
