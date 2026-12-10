"""Analysis must evaluate a job on the data it was trained with.

The model row can be reconfigured after a job finishes (dataset, target, split,
problem type) and preprocessing rewrites the dataset file in place. Analysis
rebuilds a job's test set from the reproducibility snapshot recorded when
training started and refuses to recompute when the dataset file has changed.
"""

from datetime import UTC, datetime
from unittest.mock import MagicMock, patch
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from sqlmodel import Session

from app.config import get_settings
from app.models.data import DataFile
from app.models.ml import ModelBasic
from app.models.project import Project
from app.models.training_job import TrainingJob, TrainingStatus
from app.services.interpretability import DatasetChangedError, InterpretabilityService
from app.services.reproducibility import capture_reproducibility_snapshot
from app.shared.enums import ProblemType


@pytest.fixture
def upload_dir(tmp_path, monkeypatch):
    folder = tmp_path / "uploads"
    folder.mkdir()
    monkeypatch.setattr(get_settings(), "upload_folder", str(folder))
    return folder


def _frame(rows: int = 50) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row_id": np.arange(rows, dtype=float),
            "x": np.linspace(0.0, 1.0, rows),
            "label": ["cat", "dog"] * (rows // 2),
        }
    )


def _add_csv(session: Session, upload_dir, project: Project, name: str, frame: pd.DataFrame) -> DataFile:
    disk_name = f"{uuid4().hex}_{name}"
    frame.to_csv(upload_dir / disk_name, index=False)
    data_file = DataFile(file_name=name, file_type="csv", disk_name=disk_name, project_id=project.id)
    session.add(data_file)
    session.commit()
    session.refresh(data_file)
    return data_file


@pytest.fixture
def trained_setup(db_session: Session, upload_dir):
    """A completed classification job whose snapshot was captured at training time."""
    project = Project(name="snapshot_proj")
    db_session.add(project)
    db_session.commit()
    db_session.refresh(project)

    data_file = _add_csv(db_session, upload_dir, project, "train.csv", _frame())
    model = ModelBasic(
        model_name=f"snapshot_model_{uuid4().hex[:8]}",
        file_id=data_file.id,
        project_id=project.id,
        model_type=ProblemType.CLASSIFICATION,
        target_field="label",
        training_split=80,
        batch_size=16,
    )
    db_session.add(model)
    db_session.commit()
    db_session.refresh(model)

    job = TrainingJob(
        id=str(uuid4()),
        model_id=model.id,
        status=TrainingStatus.COMPLETED,
        hyperparams={},
        started_at=datetime.now(UTC),
        completed_at=datetime.now(UTC),
        reproducibility=capture_reproducibility_snapshot(session=db_session, model=model, hyperparams={}),
    )
    db_session.add(job)
    db_session.commit()
    return {"project": project, "data_file": data_file, "model": model, "job": job}


def _expected_test_row_ids(frame: pd.DataFrame, training_split: float) -> list[float]:
    shuffled = frame.dropna().sample(frac=1, random_state=42).reset_index(drop=True)
    split_index = int(len(shuffled) * training_split / 100)
    return shuffled["row_id"].iloc[split_index:].tolist()


def test_split_uses_training_split_recorded_at_training_time(trained_setup, db_session):
    """Lowering the model's split after training must not move training rows into the test set."""
    model = trained_setup["model"]
    model.training_split = 60
    db_session.add(model)
    db_session.commit()

    X_test, _, _, feature_names, _ = InterpretabilityService()._load_split_dataset(trained_setup["job"].id, db_session)

    row_ids = X_test[:, feature_names.index("row_id")].tolist()
    assert row_ids == _expected_test_row_ids(_frame(), 80)
    assert len(row_ids) == 10


def test_reconfigured_dataset_and_target_do_not_change_old_job_analysis(trained_setup, db_session, upload_dir):
    """Pointing the model at another dataset and target keeps old jobs on their own data."""
    other = pd.DataFrame({"a": np.arange(30, dtype=float), "price": np.arange(30, dtype=float) * 2})
    other_file = _add_csv(db_session, upload_dir, trained_setup["project"], "other.csv", other)

    model = trained_setup["model"]
    model.file_id = other_file.id
    model.target_field = "price"
    model.model_type = ProblemType.REGRESSION
    db_session.add(model)
    db_session.commit()

    service = InterpretabilityService()
    job_id = trained_setup["job"].id
    _, y_test, class_names, feature_names, _ = service._load_split_dataset(job_id, db_session)

    assert class_names == ["cat", "dog"]
    assert feature_names == ["row_id", "x"]
    assert len(y_test) == 10
    assert service.get_analysis_type(job_id, db_session) == "classification"


def test_preprocessed_dataset_raises_dataset_changed(trained_setup, db_session, upload_dir):
    """Rewriting the dataset after training (as preprocessing does) blocks recomputation."""
    data_file = trained_setup["data_file"]
    changed = _frame()
    changed["x"] = changed["x"] * 10
    changed.to_csv(upload_dir / data_file.disk_name, index=False)

    with pytest.raises(DatasetChangedError, match="changed since this job was trained"):
        InterpretabilityService()._load_split_dataset(trained_setup["job"].id, db_session)


def test_deleted_dataset_raises_dataset_changed(trained_setup, db_session):
    """A snapshot pointing at a dataset that no longer exists is reported as such."""
    service = InterpretabilityService()
    job = trained_setup["job"]
    inputs = service._training_inputs(job, trained_setup["model"])
    inputs["file_id"] = uuid4()

    with pytest.raises(DatasetChangedError, match="has been deleted"):
        service._verify_dataset_unchanged(job, inputs, db_session)


def test_legacy_job_without_snapshot_uses_model_row(trained_setup, db_session, upload_dir):
    """Jobs created before snapshots existed keep the previous behaviour."""
    job = trained_setup["job"]
    job.reproducibility = None
    db_session.add(job)
    db_session.commit()

    # Without a recorded fingerprint there is nothing to compare, so no error.
    changed = _frame()
    changed["x"] = changed["x"] + 1
    changed.to_csv(upload_dir / trained_setup["data_file"].disk_name, index=False)

    X_test, _, _, _, _ = InterpretabilityService()._load_split_dataset(job.id, db_session)
    assert len(X_test) == 10


def test_verify_job_dataset_unchanged_passes_for_untouched_dataset(trained_setup, db_session):
    InterpretabilityService().verify_job_dataset_unchanged(trained_setup["job"].id, db_session)


def test_confusion_matrix_endpoint_returns_409_after_dataset_change(trained_setup, db_session, upload_dir, client):
    data_file = trained_setup["data_file"]
    changed = _frame()
    changed["x"] = changed["x"] - 5
    changed.to_csv(upload_dir / data_file.disk_name, index=False)

    with patch("tensorflow.keras.models.load_model", return_value=MagicMock()):
        response = client.get(f"/api/v1/model/analysis/{trained_setup['job'].id}/confusion-matrix")

    assert response.status_code == 409
    assert "changed since this job was trained" in response.json()["detail"]


def test_cached_analysis_still_served_after_dataset_change(trained_setup, db_session, upload_dir, client):
    """Results computed while the data matched stay available."""
    job = trained_setup["job"]
    job.analysis_cache = {"confusion_matrix": {"confusion_matrix": [[5, 0], [0, 5]], "class_names": ["cat", "dog"]}}
    db_session.add(job)
    db_session.commit()

    changed = _frame()
    changed["x"] = changed["x"] * 3
    changed.to_csv(upload_dir / trained_setup["data_file"].disk_name, index=False)

    response = client.get(f"/api/v1/model/analysis/{job.id}/confusion-matrix")

    assert response.status_code == 200
    assert response.json()["cached"] is True


def test_feature_importance_endpoint_returns_409_after_dataset_change(trained_setup, db_session, upload_dir, client):
    changed = _frame()
    changed["x"] = changed["x"] * 2
    changed.to_csv(upload_dir / trained_setup["data_file"].disk_name, index=False)

    response = client.get(f"/api/v1/model/analysis/{trained_setup['job'].id}/feature-importance")

    assert response.status_code == 409
    # No background computation was started for data that does not match.
    db_session.refresh(trained_setup["job"])
    assert "feature_importance_status" not in (trained_setup["job"].analysis_cache or {})
