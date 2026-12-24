"""Tests for the training-job CRUD API and service helpers.

Background training is patched out in HTTP tests so we deterministically test
the request/persistence behaviour without spinning up a real Keras run.
"""

import asyncio
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
from sqlmodel import Session, select

from app.models.data import DataFile
from app.models.ml import ModelBasic
from app.models.project import Project
from app.models.training_job import TrainingJob, TrainingStatus
from app.models.training_metric import TrainingMetric
from app.services.training_service import orphan_recovery

BASE = "/api/v1/model"


def _seed_model(
    session: Session,
    name: str = "m1",
    *,
    columns: list[str] | None = None,
    graph_ir: dict | None = None,
) -> ModelBasic:
    """Create a fully-configured model (with project + dataset) ready to train."""
    project = Project(name="proj")
    session.add(project)
    session.commit()
    session.refresh(project)

    data_file = DataFile(
        file_name="d.csv",
        file_type="csv",
        disk_name="d.csv",
        project_id=project.id,
        columns=columns,
    )
    session.add(data_file)
    session.commit()
    session.refresh(data_file)

    model = ModelBasic(
        model_name=name,
        file_id=data_file.id,
        project_id=project.id,
        model_type=1,
        target_field="label",
        training_split=80,
        optimizer="adam",
        metric="accuracy",
        epochs=1,
        batch_size=32,
        loss="sparse_categorical_crossentropy",
        graph_ir=graph_ir,
    )
    session.add(model)
    session.commit()
    session.refresh(model)
    return model


def _seed_job(
    session: Session, model_id: int, status: TrainingStatus, started_at: datetime | None = None
) -> TrainingJob:
    job = TrainingJob(model_id=model_id, status=status, started_at=started_at)
    session.add(job)
    session.commit()
    session.refresh(job)
    return job


@pytest.fixture(autouse=True)
def _no_background_training(monkeypatch):
    """Stop the run endpoint from launching real training in every HTTP test."""
    launcher = Mock()
    monkeypatch.setattr("app.routers.training.launch_training_job", launcher)
    monkeypatch.setattr(
        "app.routers.training.analyze_dataset_quality",
        Mock(
            return_value=(
                {"success": True, "message": "ok", "data": {"can_train": True, "issues": []}},
                200,
            )
        ),
    )
    return launcher


def test_start_training_returns_202(client, db_session):
    _seed_model(db_session, "m1")
    resp = client.post(f"{BASE}/run", json={"model_name": "m1"})
    assert resp.status_code == 202
    body = resp.json()
    assert body["data"]["job_id"]
    assert body["data"]["status"] == "pending"


def test_job_created_with_pending_status(client, db_session):
    _seed_model(db_session, "m1")
    resp = client.post(f"{BASE}/run", json={"model_name": "m1"})
    job_id = resp.json()["data"]["job_id"]

    job = db_session.get(TrainingJob, job_id)
    assert job is not None
    assert job.status == TrainingStatus.PENDING
    assert job.hyperparams["optimizer"] == "adam"
    assert job.hyperparams["epochs"] == 1


def test_start_training_launches_background(client, db_session, _no_background_training):
    _seed_model(db_session, "m1")
    resp = client.post(f"{BASE}/run", json={"model_name": "m1"})
    job_id = resp.json()["data"]["job_id"]
    _no_background_training.assert_called_once()
    # model_name and job_id are forwarded to the launcher.
    args = _no_background_training.call_args.args
    assert args[0] == "m1"
    assert args[1] == job_id


def test_start_training_runs_quality_analysis_in_threadpool(client, db_session, monkeypatch):
    _seed_model(db_session, "threaded-quality")
    event_loop_thread = None
    analysis_thread = None

    async def tracked_threadpool(func, *args, **kwargs):
        nonlocal event_loop_thread
        event_loop_thread = threading.get_ident()
        return await asyncio.to_thread(func, *args, **kwargs)

    def analyze(*args, **kwargs):
        nonlocal analysis_thread
        analysis_thread = threading.get_ident()
        return {"success": True, "message": "ok", "data": {"can_train": True, "issues": []}}, 200

    monkeypatch.setattr("app.routers.training.run_in_threadpool", tracked_threadpool)
    monkeypatch.setattr("app.routers.training.analyze_dataset_quality", analyze)

    response = client.post(f"{BASE}/run", json={"model_name": "threaded-quality"})

    assert response.status_code == 202
    assert event_loop_thread is not None
    assert analysis_thread is not None
    assert analysis_thread != event_loop_thread


def test_blocking_quality_report_prevents_training_job_creation(
    client, db_session, monkeypatch, _no_background_training
):
    _seed_model(db_session, "blocked-quality")
    monkeypatch.setattr(
        "app.routers.training.analyze_dataset_quality",
        Mock(
            return_value=(
                {
                    "success": True,
                    "message": "ok",
                    "data": {
                        "can_train": False,
                        "issues": [{"blocking": True, "message": "single-class target"}],
                    },
                },
                200,
            )
        ),
    )

    response = client.post(f"{BASE}/run", json={"model_name": "blocked-quality"})

    assert response.status_code == 400
    assert "single-class target" in response.json()["message"]
    _no_background_training.assert_not_called()
    assert db_session.exec(select(TrainingJob)).all() == []


def _input_graph(features: int) -> dict:
    return {
        "version": "1.0",
        "nodes": [
            {"id": "n0", "node_params": {"layer_type": "input", "shape": features}},
            {"id": "n1", "node_params": {"layer_type": "dense", "units": 3, "activation": "softmax"}},
        ],
        "edges": [{"id": "e0", "source_id": "n0", "target_id": "n1"}],
    }


@pytest.fixture
def current_csv(tmp_path, monkeypatch, _no_background_training):
    from app.services.dataset_quality import analyze_dataset_quality

    monkeypatch.setattr("app.routers.training.analyze_dataset_quality", analyze_dataset_quality)
    settings = Mock(upload_folder=str(tmp_path), max_content_length=1024)
    monkeypatch.setattr("app.services.dataset_quality.get_settings", lambda: settings)
    (tmp_path / "d.csv").write_text("a,b,c,d,e,label\n" + "1,2,3,4,5,0\n2,3,4,5,6,1\n" * 10)


def test_start_training_rejects_feature_count_mismatch(client, db_session, _no_background_training, current_csv):
    _seed_model(
        db_session,
        "shape-mismatch",
        columns=["a", "b", "c", "d", "label"],  # Stale metadata suggests the model fits.
        graph_ir=_input_graph(4),
    )

    response = client.post(f"{BASE}/run", json={"model_name": "shape-mismatch"})

    assert response.status_code == 400
    message = response.json()["message"]
    assert "expects 4 input features" in message
    assert "5 feature columns" in message
    assert "label" in message
    _no_background_training.assert_not_called()
    assert db_session.exec(select(TrainingJob)).all() == []


def test_start_training_accepts_matching_feature_count(client, db_session, current_csv):
    _seed_model(
        db_session,
        "shape-match",
        columns=["a", "b", "c", "d", "label"],
        graph_ir=_input_graph(5),
    )

    response = client.post(f"{BASE}/run", json={"model_name": "shape-match"})

    assert response.status_code == 202


def test_start_training_unknown_model_404(client, db_session):
    resp = client.post(f"{BASE}/run", json={"model_name": "does-not-exist"})
    assert resp.status_code == 404


def test_start_training_unconfigured_model_400(client, db_session):
    # Model exists but has no file_id/epochs configured yet.
    model = ModelBasic(model_name="bare", optimizer="adam")
    db_session.add(model)
    db_session.commit()
    resp = client.post(f"{BASE}/run", json={"model_name": "bare"})
    assert resp.status_code == 400


def test_get_job_status(client, db_session):
    model = _seed_model(db_session, "m1")
    job = _seed_job(db_session, model.id, TrainingStatus.RUNNING)
    resp = client.get(f"{BASE}/training-job/{job.id}")
    assert resp.status_code == 200
    assert resp.json()["data"]["status"] == "running"


def test_cancel_job(client, db_session):
    model = _seed_model(db_session, "m1")
    job = _seed_job(db_session, model.id, TrainingStatus.RUNNING)
    resp = client.delete(f"{BASE}/training-job/{job.id}")
    assert resp.status_code == 204
    db_session.refresh(job)
    assert job.status == TrainingStatus.CANCELLED


def test_get_job_404(client, db_session):
    # No auth/owner model exists, so unauthorized-access is expressed as 404.
    resp = client.get(f"{BASE}/training-job/missing-id")
    assert resp.status_code == 404
    # Errors follow the same {success, message, data} envelope as the rest of the API.
    assert resp.json()["success"] is False


def test_orphan_recovery_marks_running_as_failed(db_session):
    model = _seed_model(db_session, "m1")
    _seed_job(db_session, model.id, TrainingStatus.RUNNING)
    _seed_job(db_session, model.id, TrainingStatus.PENDING)

    recovered = orphan_recovery(db_session)
    assert recovered == 2

    jobs = db_session.exec(select(TrainingJob)).all()
    assert all(j.status == TrainingStatus.FAILED for j in jobs)
    assert all("orphan" in (j.error_message or "").lower() for j in jobs)


def test_metrics_endpoint_empty(client, db_session):
    model = _seed_model(db_session, "m1")
    job = _seed_job(db_session, model.id, TrainingStatus.RUNNING)
    resp = client.get(f"{BASE}/training-job/{job.id}/metrics")
    assert resp.status_code == 200
    assert resp.json()["data"] == []


def test_metrics_endpoint_after_insert(client, db_session):
    model = _seed_model(db_session, "m1")
    job = _seed_job(db_session, model.id, TrainingStatus.RUNNING)
    for epoch in (1, 2, 3):
        db_session.add(TrainingMetric(job_id=job.id, epoch=epoch, metric_name="loss", metric_value=1.0 / epoch))
        db_session.add(TrainingMetric(job_id=job.id, epoch=epoch, metric_name="accuracy", metric_value=epoch / 10))
    db_session.commit()

    resp = client.get(f"{BASE}/training-job/{job.id}/metrics")
    data = resp.json()["data"]
    assert len(data) == 3
    assert data[0] == {"epoch": 1, "loss": 1.0, "accuracy": 0.1}
    assert [row["epoch"] for row in data] == [1, 2, 3]


def test_concurrency_limit(client, db_session, monkeypatch):
    model = _seed_model(db_session, "m1")
    # Saturate with 3 active jobs (the default MAX_CONCURRENT_TRAINING_JOBS).
    for _ in range(3):
        _seed_job(db_session, model.id, TrainingStatus.RUNNING)
    resp = client.post(f"{BASE}/run", json={"model_name": "m1"})
    assert resp.status_code == 429
    assert resp.json()["success"] is False


def test_list_jobs_for_model(client, db_session):
    model = _seed_model(db_session, "m1")
    now = datetime.now(UTC)
    _seed_job(db_session, model.id, TrainingStatus.COMPLETED, started_at=now - timedelta(minutes=5))
    _seed_job(db_session, model.id, TrainingStatus.COMPLETED, started_at=now - timedelta(minutes=1))
    _seed_job(db_session, model.id, TrainingStatus.COMPLETED, started_at=now - timedelta(minutes=3))

    resp = client.get(f"{BASE}/training-jobs", params={"model_name": "m1"})
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert len(data) == 3
    starts = [row["started_at"] for row in data]
    assert starts == sorted(starts, reverse=True)  # most recent first
    assert all("resumable" in row and "checkpoint_epoch" in row for row in data)
    assert all(row["hyperparams"] == {} for row in data)


def test_list_jobs_serializes_started_at_with_utc_offset(client, db_session):
    """Naive ISO strings parse as local time in browsers; the API must emit the offset."""
    model = _seed_model(db_session, "m1")
    _seed_job(db_session, model.id, TrainingStatus.COMPLETED, started_at=datetime(2026, 12, 15, 9, 13, 19))

    resp = client.get(f"{BASE}/training-jobs", params={"model_name": "m1"})
    assert resp.status_code == 200
    started = resp.json()["data"][0]["started_at"]
    assert started.endswith("+00:00")


def test_list_jobs_reports_resume_state(client, db_session, monkeypatch):
    model = _seed_model(db_session, "m1")
    job = _seed_job(db_session, model.id, TrainingStatus.CANCELLED)
    monkeypatch.setattr(
        "app.services.training_resume.latest_checkpoint",
        lambda job_id: (Path("/tmp/checkpoint.keras"), 4),
    )

    resp = client.get(f"{BASE}/training-jobs", params={"model_name": "m1"})

    row = resp.json()["data"][0]
    assert row["job_id"] == job.id
    assert row["resumable"] is True
    assert row["checkpoint_epoch"] == 4


def test_list_jobs_status_filter(client, db_session):
    model = _seed_model(db_session, "m_status")
    completed = _seed_job(db_session, model.id, TrainingStatus.COMPLETED)
    failed = _seed_job(db_session, model.id, TrainingStatus.FAILED)
    _seed_job(db_session, model.id, TrainingStatus.CANCELLED)

    resp_completed = client.get(
        f"{BASE}/training-jobs",
        params={"model_name": "m_status", "status": TrainingStatus.COMPLETED.value},
    )
    assert resp_completed.status_code == 200
    assert [row["job_id"] for row in resp_completed.json()["data"]] == [completed.id]

    resp_failed = client.get(
        f"{BASE}/training-jobs",
        params={"model_name": "m_status", "status": TrainingStatus.FAILED.value},
    )
    assert resp_failed.status_code == 200
    assert [row["job_id"] for row in resp_failed.json()["data"]] == [failed.id]

    resp_invalid = client.get(
        f"{BASE}/training-jobs",
        params={"model_name": "m_status", "status": "not_a_status"},
    )
    assert resp_invalid.status_code == 422


def test_start_training_missing_training_split_400(client, db_session):
    model = _seed_model(db_session, "missing_split_model")
    model.training_split = None
    db_session.add(model)
    db_session.commit()

    resp = client.post(f"{BASE}/run", json={"model_name": "missing_split_model"})
    assert resp.status_code == 400
    assert "Training configuration not set" in resp.json()["message"]


def test_start_training_with_hyperparameter_overrides_stored_in_job(client, db_session):
    _seed_model(db_session, "override_model")
    resp = client.post(
        f"{BASE}/run",
        json={
            "model_name": "override_model",
            "epochs": 25,
            "batch_size": 64,
            "optimizer": "sgd",
            "lr": 0.005,
        },
    )
    assert resp.status_code == 202
    job_id = resp.json()["data"]["job_id"]

    job = db_session.get(TrainingJob, job_id)
    assert job is not None
    assert job.hyperparams == {
        "optimizer": "sgd",
        "lr": 0.005,
        "epochs": 25,
        "batch_size": 64,
    }


def test_parse_max_concurrent_jobs_handles_invalid_and_non_positive():
    from app.services.training_service import _parse_max_concurrent_jobs

    assert _parse_max_concurrent_jobs(None) == 3
    assert _parse_max_concurrent_jobs("5") == 5
    assert _parse_max_concurrent_jobs("0") == 1
    assert _parse_max_concurrent_jobs("-2") == 1
    assert _parse_max_concurrent_jobs("invalid") == 3


def test_list_jobs_pagination_and_bounds(client, db_session):
    model = _seed_model(db_session, "paged_m")
    now = datetime.now(UTC)
    jobs = [
        _seed_job(db_session, model.id, TrainingStatus.COMPLETED, started_at=now - timedelta(minutes=i))
        for i in range(5)
    ]

    resp = client.get(f"{BASE}/training-jobs", params={"model_name": "paged_m", "offset": 1, "limit": 2})
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert [row["job_id"] for row in data] == [jobs[1].id, jobs[2].id]

    assert client.get(f"{BASE}/training-jobs", params={"model_name": "paged_m", "offset": -1}).status_code == 422
    assert client.get(f"{BASE}/training-jobs", params={"model_name": "paged_m", "limit": 0}).status_code == 422
    assert client.get(f"{BASE}/training-jobs", params={"model_name": "paged_m", "limit": 101}).status_code == 422


def test_list_jobs_project_id_filtering(client, db_session):
    project_a = Project(name="proj-a")
    project_b = Project(name="proj-b")
    db_session.add(project_a)
    db_session.add(project_b)
    db_session.commit()
    db_session.refresh(project_a)
    db_session.refresh(project_b)

    model = _seed_model(db_session, "proj_m")
    model.project_id = project_a.id
    db_session.add(model)
    db_session.commit()
    job = _seed_job(db_session, model.id, TrainingStatus.COMPLETED)

    resp_ok = client.get(f"{BASE}/training-jobs", params={"model_name": "proj_m", "project_id": str(project_a.id)})
    assert resp_ok.status_code == 200
    assert [row["job_id"] for row in resp_ok.json()["data"]] == [job.id]

    resp_wrong = client.get(f"{BASE}/training-jobs", params={"model_name": "proj_m", "project_id": str(project_b.id)})
    assert resp_wrong.status_code == 404
