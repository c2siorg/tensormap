"""Tests for project summary service and GET /api/v1/project/{project_id}/summary."""

import uuid
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine
from sqlmodel.pool import StaticPool

from app.database import get_db
from app.main import app
from app.models.data import DataFile
from app.models.ml import ModelBasic
from app.models.project import Project
from app.models.training_job import TrainingJob, TrainingStatus
from app.services.project import get_project_summary_service
from app.shared.enums import ProblemType


@pytest.fixture()
def db_engine():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)
    return engine


def test_project_summary_404_when_missing(db_engine):
    """Returns 404 when the requested project ID does not exist."""
    with Session(db_engine) as session:
        body, status = get_project_summary_service(session, uuid.uuid4())
    assert status == 404
    assert body["success"] is False


def test_project_summary_empty_project(db_engine):
    """A new project returns zero counts and null latest_training_job."""
    with Session(db_engine) as session:
        project = Project(name="Empty Proj", description="No artifacts yet")
        session.add(project)
        session.commit()
        session.refresh(project)

        body, status = get_project_summary_service(session, project.id)

    assert status == 200
    data = body["data"]
    assert data["name"] == "Empty Proj"
    assert data["file_count"] == 0
    assert data["model_count"] == 0
    assert data["total_training_jobs"] == 0
    assert data["latest_training_job"] is None
    assert all(count == 0 for count in data["training_jobs_by_status"].values())


def test_project_summary_aggregates_and_isolates_projects(db_engine):
    """Counts files, models, and jobs strictly for the requested project."""
    with Session(db_engine) as session:
        proj_a = Project(name="Project A")
        proj_b = Project(name="Project B")
        session.add_all([proj_a, proj_b])
        session.commit()
        session.refresh(proj_a)
        session.refresh(proj_b)

        session.add_all(
            [
                DataFile(file_name="a1.csv", disk_name="a1.csv", file_type="csv", project_id=proj_a.id),
                DataFile(file_name="a2.csv", disk_name="a2.csv", file_type="csv", project_id=proj_a.id),
                DataFile(file_name="b1.csv", disk_name="b1.csv", file_type="csv", project_id=proj_b.id),
            ]
        )
        model_a = ModelBasic(model_name="model_a", project_id=proj_a.id, model_type=ProblemType.CLASSIFICATION)
        model_b = ModelBasic(model_name="model_b", project_id=proj_b.id, model_type=ProblemType.REGRESSION)
        session.add_all([model_a, model_b])
        session.commit()
        session.refresh(model_a)
        session.refresh(model_b)

        session.add_all(
            [
                TrainingJob(
                    id="job-a-old",
                    model_id=model_a.id,
                    status=TrainingStatus.COMPLETED,
                    started_at=datetime(2026, 12, 1, 10, 0, tzinfo=UTC),
                    completed_at=datetime(2026, 12, 1, 10, 5, tzinfo=UTC),
                ),
                TrainingJob(
                    id="job-a-new",
                    model_id=model_a.id,
                    status=TrainingStatus.FAILED,
                    started_at=datetime(2026, 12, 2, 12, 0, tzinfo=UTC),
                ),
                TrainingJob(
                    id="job-b-only",
                    model_id=model_b.id,
                    status=TrainingStatus.COMPLETED,
                    started_at=datetime(2026, 12, 3, 12, 0, tzinfo=UTC),
                ),
            ]
        )
        session.commit()

        proj_a_id = proj_a.id

    def override_get_db():
        with Session(db_engine) as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    try:
        client = TestClient(app)
        resp = client.get(f"/api/v1/project/{proj_a_id}/summary")
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["file_count"] == 2
        assert data["model_count"] == 1
        assert data["total_training_jobs"] == 2
        assert data["training_jobs_by_status"]["completed"] == 1
        assert data["training_jobs_by_status"]["failed"] == 1
        assert data["training_jobs_by_status"]["running"] == 0
        assert data["latest_training_job"]["job_id"] == "job-a-new"
        assert data["latest_training_job"]["model_name"] == "model_a"
        assert data["latest_training_job"]["status"] == "failed"
    finally:
        app.dependency_overrides.clear()


def test_project_summary_ignores_null_started_at_ahead_of_newer_job(db_engine):
    """A job that failed while PENDING (started_at=None) does not mask a newer started job."""
    with Session(db_engine) as session:
        project = Project(name="Null Started Project")
        session.add(project)
        session.commit()
        session.refresh(project)

        model = ModelBasic(model_name="null_start_model", project_id=project.id, model_type=ProblemType.CLASSIFICATION)
        session.add(model)
        session.commit()
        session.refresh(model)

        session.add_all(
            [
                TrainingJob(
                    id="job-pending-failed",
                    model_id=model.id,
                    status=TrainingStatus.FAILED,
                    started_at=None,
                    completed_at=datetime(2026, 12, 1, 9, 0, tzinfo=UTC),
                ),
                TrainingJob(
                    id="job-newer-completed",
                    model_id=model.id,
                    status=TrainingStatus.COMPLETED,
                    started_at=datetime(2026, 12, 2, 12, 0, tzinfo=UTC),
                    completed_at=datetime(2026, 12, 2, 12, 5, tzinfo=UTC),
                ),
                TrainingJob(
                    id="job-both-null",
                    model_id=model.id,
                    status=TrainingStatus.CANCELLED,
                    started_at=None,
                    completed_at=None,
                ),
            ]
        )
        session.commit()

        body, status = get_project_summary_service(session, project.id)

    assert status == 200
    latest = body["data"]["latest_training_job"]
    assert latest["job_id"] == "job-newer-completed"
    assert latest["started_at"].endswith("+00:00")
    assert latest["completed_at"].endswith("+00:00")
