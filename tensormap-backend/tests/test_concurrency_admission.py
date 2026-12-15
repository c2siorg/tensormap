"""Concurrency regression tests for training and tuning admission locks."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlmodel import Session, SQLModel, create_engine, select

from app.exceptions import AppException
from app.models.ml import ModelBasic
from app.models.project import Project
from app.models.training_job import TrainingJob, TrainingStatus
from app.models.tuning_session import TuningSession, TuningStatus, TuningStrategy
from app.services import training_service, tuning_service


def _seed_project_and_model(engine) -> tuple[str, int]:
    with Session(engine) as session:
        project = Project(name="concurrency_proj")
        session.add(project)
        session.commit()
        session.refresh(project)

        model = ModelBasic(model_name="concurrency_model", project_id=project.id)
        session.add(model)
        session.commit()
        session.refresh(model)
        return project.id, model.id


def test_concurrent_create_training_job_enforce_limit_allows_only_max(tmp_path, monkeypatch):
    """Concurrent create_training_job(enforce_limit=True) calls cannot exceed MAX_CONCURRENT_TRAINING_JOBS."""
    db_path = tmp_path / "train_concurrency.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine)
    project_id, model_id = _seed_project_and_model(engine)

    monkeypatch.setattr(training_service, "MAX_CONCURRENT_TRAINING_JOBS", 1)
    barrier = threading.Barrier(2)

    def attempt():
        with Session(engine) as session:
            barrier.wait(timeout=5)
            return training_service.create_training_job(
                model_id=model_id,
                project_id=project_id,
                hyperparams={"epochs": 1},
                session=session,
                enforce_limit=True,
            ).id

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(attempt) for _ in range(2)]
            successes = []
            errors = []
            for fut in futures:
                try:
                    successes.append(fut.result())
                except AppException as exc:
                    errors.append(exc)

        assert len(successes) == 1
        assert len(errors) == 1
        assert errors[0].status_code == 429

        with Session(engine) as session:
            active = session.exec(
                select(TrainingJob).where(TrainingJob.status.in_((TrainingStatus.PENDING, TrainingStatus.RUNNING)))
            ).all()
            assert len(active) == 1
    finally:
        engine.dispose()


def test_concurrent_admit_tuning_session_allows_only_max(tmp_path, monkeypatch):
    """Concurrent admit_tuning_session calls cannot exceed MAX_CONCURRENT_TUNING_SESSIONS."""
    db_path = tmp_path / "tuning_concurrency.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine)
    _, model_id = _seed_project_and_model(engine)

    monkeypatch.setattr(tuning_service, "MAX_CONCURRENT_TUNING_SESSIONS", 1)
    barrier = threading.Barrier(2)

    def attempt():
        with Session(engine) as session:
            barrier.wait(timeout=5)
            return tuning_service.admit_tuning_session(
                session,
                model_id=model_id,
                strategy=TuningStrategy.RANDOM,
                search_space={"lr": [0.001, 0.01]},
                max_trials=2,
                metric="val_loss",
                direction="min",
                early_stop_threshold=None,
                total_trials=2,
            ).id

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(attempt) for _ in range(2)]
            successes = []
            errors = []
            for fut in futures:
                try:
                    successes.append(fut.result())
                except AppException as exc:
                    errors.append(exc)

        assert len(successes) == 1
        assert len(errors) == 1
        assert errors[0].status_code == 429

        with Session(engine) as session:
            active = session.exec(
                select(TuningSession).where(TuningSession.status.in_((TuningStatus.PENDING, TuningStatus.RUNNING)))
            ).all()
            assert len(active) == 1
    finally:
        engine.dispose()


def test_create_training_job_without_enforce_limit_allows_tuning_trials(tmp_path, monkeypatch):
    """Default enforce_limit=False preserves existing behavior for internal callers like tuning trials."""
    db_path = tmp_path / "trial_jobs.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine)
    project_id, model_id = _seed_project_and_model(engine)

    monkeypatch.setattr(training_service, "MAX_CONCURRENT_TRAINING_JOBS", 1)
    try:
        with Session(engine) as session:
            j1 = training_service.create_training_job(
                model_id=model_id, project_id=project_id, hyperparams={}, session=session
            )
            j2 = training_service.create_training_job(
                model_id=model_id, project_id=project_id, hyperparams={}, session=session
            )
            assert j1.id != j2.id
            with pytest.raises(AppException) as exc_info:
                training_service.create_training_job(
                    model_id=model_id,
                    project_id=project_id,
                    hyperparams={},
                    session=session,
                    enforce_limit=True,
                )
            assert exc_info.value.status_code == 429
    finally:
        engine.dispose()
