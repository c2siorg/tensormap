"""Tests for training job metrics export (CSV and JSON)."""

import csv
import io
import json

from fastapi.testclient import TestClient
from sqlmodel import Session

from app.main import app
from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob, TrainingStatus
from app.models.training_metric import TrainingMetric


def _seed_job_with_metrics(
    db: Session,
    *,
    job_id: str = "job-export-1",
    model_name: str = "my_classifier/v1",
    with_metrics: bool = True,
) -> TrainingJob:
    model = ModelBasic(model_name=model_name, model_type=1)
    db.add(model)
    db.flush()

    job = TrainingJob(
        id=job_id,
        model_id=model.id,
        status=TrainingStatus.COMPLETED,
        total_epochs=2,
        current_epoch=2 if with_metrics else 0,
    )
    db.add(job)

    if with_metrics:
        rows = [
            TrainingMetric(job_id=job_id, epoch=1, metric_name="loss", metric_value=0.85),
            TrainingMetric(job_id=job_id, epoch=1, metric_name="accuracy", metric_value=0.60),
            TrainingMetric(job_id=job_id, epoch=2, metric_name="loss", metric_value=0.42),
            TrainingMetric(job_id=job_id, epoch=2, metric_name="accuracy", metric_value=0.88),
            TrainingMetric(job_id=job_id, epoch=2, metric_name="val_loss", metric_value=0.50),
        ]
        db.add_all(rows)

    db.commit()
    return job


def test_export_metrics_csv_success(db_session: Session):
    _seed_job_with_metrics(db_session, job_id="job-csv-1", model_name="iris model!")
    client = TestClient(app)

    resp = client.get("/api/v1/model/training-job/job-csv-1/metrics/export?format=csv")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/csv")
    assert 'attachment; filename="iris_model_metrics.csv"' in resp.headers["content-disposition"]

    reader = list(csv.DictReader(io.StringIO(resp.text)))
    assert len(reader) == 2
    assert reader[0]["epoch"] == "1"
    assert float(reader[0]["loss"]) == 0.85
    assert float(reader[0]["accuracy"]) == 0.60
    assert reader[0]["val_loss"] == ""
    assert reader[1]["epoch"] == "2"
    assert float(reader[1]["val_loss"]) == 0.50


def test_export_metrics_json_success(db_session: Session):
    _seed_job_with_metrics(db_session, job_id="job-json-1", model_name="mnist_cnn")
    client = TestClient(app)

    resp = client.get("/api/v1/model/training-job/job-json-1/metrics/export?format=json")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/json")
    assert 'attachment; filename="mnist_cnn_metrics.json"' in resp.headers["content-disposition"]

    body = json.loads(resp.text)
    assert body["job_id"] == "job-json-1"
    assert body["model_name"] == "mnist_cnn"
    assert body["status"] == "completed"
    assert len(body["metrics"]) == 2
    assert body["metrics"][0] == {"epoch": 1, "loss": 0.85, "accuracy": 0.6}


def test_export_metrics_empty_job(db_session: Session):
    _seed_job_with_metrics(db_session, job_id="job-empty-1", model_name="empty_model", with_metrics=False)
    client = TestClient(app)

    resp_csv = client.get("/api/v1/model/training-job/job-empty-1/metrics/export")
    assert resp_csv.status_code == 200
    assert resp_csv.text.strip() == "epoch"

    resp_json = client.get("/api/v1/model/training-job/job-empty-1/metrics/export?format=json")
    assert resp_json.status_code == 200
    assert json.loads(resp_json.text)["metrics"] == []


def test_export_metrics_404_for_unknown_job(db_session: Session):
    client = TestClient(app)
    resp = client.get("/api/v1/model/training-job/nonexistent-job/metrics/export")
    assert resp.status_code == 404


def test_export_metrics_422_for_invalid_format(db_session: Session):
    _seed_job_with_metrics(db_session, job_id="job-bad-fmt", model_name="m1", with_metrics=False)
    client = TestClient(app)
    resp = client.get("/api/v1/model/training-job/job-bad-fmt/metrics/export?format=xml")
    assert resp.status_code == 422
