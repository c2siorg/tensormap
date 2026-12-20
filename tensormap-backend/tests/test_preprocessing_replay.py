"""Tests for recording dataset preprocessing and replaying it on new data."""

import json
import uuid
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from app.models.data import DataFile
from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob, TrainingStatus
from app.schemas.data_process import TransformationItem
from app.services.data_process import _TRANSFORMATION_REGISTRY, preprocess_data, revert_data_process_service
from app.services.preprocessing_pipeline import (
    PreprocessingReplayError,
    capture_step,
    new_history_entry,
    replay_history,
)
from app.shared.enums import ProblemType


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "num": [1.0, 4.0, np.nan, 10.0, 2.5, 100.0, 3.0],
            "pos": [0.0, 1.0, 4.0, 9.0, 16.0, 25.0, 36.0],
            "color": ["red", "blue", "red", None, "green", "blue", "red"],
            "label": ["a", "b", "a", "b", "a", "b", "a"],
        }
    )


def _capture(df: pd.DataFrame, transformation: str, feature: str, params: dict | None = None):
    handler = _TRANSFORMATION_REGISTRY[transformation]
    return capture_step(df, transformation, feature, params, handler)


CASES = [
    ("Min-Max Normalization", "num", None),
    ("Z-score Standardization", "num", None),
    ("Log Transform", "pos", None),
    ("Square Root Transform", "pos", None),
    ("Clip Outliers", "num", {"method": "iqr", "factor": 1.0}),
    ("Clip Outliers", "num", {"method": "zscore", "threshold": 1.0}),
    ("Clip Outliers", "num", {"method": "percentile", "lower_percentile": 10, "upper_percentile": 90}),
    ("Drop Missing Rows", "num", None),
    ("Fill Missing Values", "num", {"strategy": "mean"}),
    ("Fill Missing Values", "num", {"strategy": "median"}),
    ("Fill Missing Values", "color", {"strategy": "auto"}),
    ("Fill Missing Values", "num", {"strategy": "constant", "fill_value": -1}),
    ("Categorical to Numerical", "label", None),
    ("One Hot Encoding", "color", None),
    ("Drop Column", "color", None),
]


@pytest.mark.parametrize(("transformation", "feature", "params"), CASES)
def test_replay_on_training_data_matches_the_transformation(transformation, feature, params):
    expected, step = _capture(_frame(), transformation, feature, params)

    replayed, applied, _ = replay_history(_frame(), [new_history_entry([step])])

    assert applied == [f"{transformation} ({feature})"]
    pd.testing.assert_frame_equal(
        replayed.reset_index(drop=True), expected.reset_index(drop=True), check_dtype=False, check_exact=False
    )
    json.dumps(step, allow_nan=False)  # stored in a JSON column


def test_replay_uses_values_fitted_on_training_data():
    _, scale = _capture(pd.DataFrame({"x": [0.0, 50.0, 100.0]}), "Min-Max Normalization", "x")
    _, fill = _capture(pd.DataFrame({"y": [2.0, 4.0, np.nan]}), "Fill Missing Values", "y", {"strategy": "mean"})
    new_rows = pd.DataFrame({"x": [25.0, 200.0], "y": [np.nan, 10.0]})

    replayed, _, _ = replay_history(new_rows, [new_history_entry([scale, fill])])

    assert replayed["x"].tolist() == [0.25, 2.0]
    assert replayed["y"].tolist() == [3.0, 10.0]


def test_replay_keeps_index_and_skips_missing_columns():
    _, drop_rows = _capture(_frame(), "Drop Missing Rows", "num")
    _, encode_target = _capture(_frame(), "Categorical to Numerical", "label")
    new_rows = pd.DataFrame({"num": [1.0, np.nan, 3.0]}, index=[10, 11, 12])

    replayed, applied, warnings = replay_history(new_rows, [new_history_entry([drop_rows, encode_target])])

    assert replayed.index.tolist() == [10, 12]
    assert applied == ["Drop Missing Rows (num)"]
    assert "Categorical to Numerical (label)" in warnings[0]


def test_one_hot_replay_encodes_unseen_categories_as_zeros():
    _, step = _capture(_frame(), "One Hot Encoding", "color")

    replayed, _, warnings = replay_history(pd.DataFrame({"color": ["red", "purple"]}), [new_history_entry([step])])

    assert list(replayed.columns) == ["color_blue", "color_green", "color_red"]
    assert replayed.iloc[0].tolist() == [0, 0, 1]
    assert replayed.iloc[1].tolist() == [0, 0, 0]
    assert "1 row(s) with unseen categories" in warnings[0]


def test_categorical_replay_rejects_unseen_values():
    _, step = _capture(_frame(), "Categorical to Numerical", "label")

    with pytest.raises(PreprocessingReplayError, match="'c'"):
        replay_history(pd.DataFrame({"label": ["a", "c"]}), [new_history_entry([step])])


def test_unknown_transformation_is_not_replayed():
    step = {"transformation": "Something New", "feature": "num", "params": {}, "fitted": None}

    with pytest.raises(PreprocessingReplayError, match="cannot be replayed"):
        replay_history(_frame(), [new_history_entry([step])])


# ---------------------------------------------------------------------------
# preprocess_data / revert record the history on the dataset
# ---------------------------------------------------------------------------


def _csv_file(db_session: Session, tmp_path: Path, history: list | None) -> DataFile:
    disk_name = f"{uuid.uuid4().hex}.csv"
    _frame().to_csv(tmp_path / disk_name, index=False)
    data_file = DataFile(file_name="d.csv", file_type="csv", disk_name=disk_name, preprocessing_history=history)
    db_session.add(data_file)
    db_session.commit()
    db_session.refresh(data_file)
    return data_file


def _preprocess(db_session, data_file, tmp_path, *items):
    with patch("app.services.data_process.get_settings") as settings:
        settings.return_value.upload_folder = str(tmp_path)
        return preprocess_data(db_session, data_file.id, [TransformationItem(**i) for i in items])


def test_preprocess_records_one_entry_per_request_and_revert_removes_it(db_session, tmp_path):
    data_file = _csv_file(db_session, tmp_path, history=[])

    _preprocess(db_session, data_file, tmp_path, {"transformation": "Min-Max Normalization", "feature": "num"})
    _preprocess(
        db_session,
        data_file,
        tmp_path,
        {"transformation": "Fill Missing Values", "feature": "num", "params": {"strategy": "median"}},
        {"transformation": "One Hot Encoding", "feature": "color"},
    )
    db_session.refresh(data_file)
    assert [len(entry["steps"]) for entry in data_file.preprocessing_history] == [1, 2]
    assert data_file.preprocessing_history[0]["steps"][0]["fitted"] == {"min": 1.0, "max": 100.0}

    with patch("app.services.data_process.get_settings") as settings:
        settings.return_value.upload_folder = str(tmp_path)
        _, status = revert_data_process_service(db_session, data_file.id)

    assert status == 200
    db_session.refresh(data_file)
    assert [len(entry["steps"]) for entry in data_file.preprocessing_history] == [1]


def test_preprocess_keeps_unknown_history_unknown(db_session, tmp_path):
    data_file = _csv_file(db_session, tmp_path, history=None)

    _, status = _preprocess(db_session, data_file, tmp_path, {"transformation": "Drop Column", "feature": "color"})

    assert status == 200
    db_session.refresh(data_file)
    assert data_file.preprocessing_history is None


def test_failed_preprocess_records_nothing(db_session, tmp_path):
    data_file = _csv_file(db_session, tmp_path, history=[])

    _, status = _preprocess(db_session, data_file, tmp_path, {"transformation": "Log Transform", "feature": "label"})

    assert status == 422
    db_session.refresh(data_file)
    assert data_file.preprocessing_history == []


# ---------------------------------------------------------------------------
# Holdout evaluation and batch prediction
# ---------------------------------------------------------------------------


@pytest.fixture
def scaled_regression(db_session: Session, tmp_path: Path):
    """A model that predicts its (min-max scaled) input, trained on a preprocessed CSV."""
    import tensorflow as tf

    upload_folder = tmp_path / "uploads"
    upload_folder.mkdir()
    train_df, scale = _capture(
        pd.DataFrame({"x": [0.0, 50.0, 100.0], "y": [0.0, 0.5, 1.0]}), "Min-Max Normalization", "x"
    )
    train_df.to_csv(upload_folder / "train.csv", index=False)
    # Raw holdout rows: y is x / 100, which is exactly what the model predicts after scaling.
    pd.DataFrame({"x": [10.0, 40.0, 80.0], "y": [0.1, 0.4, 0.8]}).to_csv(upload_folder / "test.csv", index=False)

    train_file = DataFile(
        file_name="train.csv",
        disk_name="train.csv",
        file_type="csv",
        preprocessing_history=[new_history_entry([scale])],
    )
    test_file = DataFile(file_name="test.csv", disk_name="test.csv", file_type="csv", preprocessing_history=[])
    db_session.add_all([train_file, test_file])
    db_session.commit()

    model = ModelBasic(
        model_name="scaled_model", file_id=train_file.id, target_field="y", model_type=ProblemType.REGRESSION
    )
    db_session.add(model)
    db_session.commit()
    job = TrainingJob(id=str(uuid.uuid4()), model_id=model.id, status=TrainingStatus.COMPLETED)
    db_session.add(job)
    db_session.commit()

    export_dir = tmp_path / "exports" / job.id
    export_dir.mkdir(parents=True)
    keras_model = tf.keras.Sequential([tf.keras.Input(shape=(1,)), tf.keras.layers.Dense(1)])
    keras_model.layers[0].set_weights([np.array([[1.0]]), np.array([0.0])])
    keras_model.save(export_dir / "model.keras")

    with (
        patch("app.services.evaluation_service.get_settings") as settings,
        patch("app.services.evaluation_service.EXPORTS_BASE", export_dir.parent),
    ):
        settings.return_value.upload_folder = str(upload_folder)
        yield {"job": job, "train_file": train_file, "test_file": test_file}


def test_evaluate_applies_training_preprocessing_to_raw_holdout(scaled_regression, client: TestClient):
    job, test_file = scaled_regression["job"], scaled_regression["test_file"]

    resp = client.post(f"/api/v1/model/analysis/{job.id}/evaluate", json={"file_id": str(test_file.id)})

    assert resp.status_code == 200
    body = resp.json()
    assert body["metrics"]["mae"] == pytest.approx(0.0, abs=1e-4)
    assert body["preprocessing"]["applied"] is True
    assert body["preprocessing"]["steps"] == ["Min-Max Normalization (x)"]


def test_evaluate_without_preprocessing_scores_raw_values(scaled_regression, client: TestClient):
    job, test_file = scaled_regression["job"], scaled_regression["test_file"]

    resp = client.post(
        f"/api/v1/model/analysis/{job.id}/evaluate",
        json={"file_id": str(test_file.id), "apply_training_preprocessing": False},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["metrics"]["mae"] > 1.0
    assert body["preprocessing"] == {"applied": False, "reason": "Not requested.", "steps": [], "warnings": []}


def test_evaluate_on_training_dataset_does_not_preprocess_twice(scaled_regression, client: TestClient):
    job, train_file = scaled_regression["job"], scaled_regression["train_file"]

    resp = client.post(f"/api/v1/model/analysis/{job.id}/evaluate", json={"file_id": str(train_file.id)})

    assert resp.status_code == 200
    assert resp.json()["preprocessing"]["applied"] is False
    assert resp.json()["metrics"]["mae"] == pytest.approx(0.0, abs=1e-4)


def test_evaluate_skips_dataset_with_its_own_preprocessing(scaled_regression, client: TestClient, db_session):
    job, test_file = scaled_regression["job"], scaled_regression["test_file"]
    test_file.preprocessing_history = scaled_regression["train_file"].preprocessing_history
    db_session.add(test_file)
    db_session.commit()

    resp = client.post(f"/api/v1/model/analysis/{job.id}/evaluate", json={"file_id": str(test_file.id)})

    assert resp.status_code == 200
    assert resp.json()["preprocessing"]["applied"] is False
    assert "preprocessing of its own" in resp.json()["preprocessing"]["reason"]


def test_evaluate_uses_history_recorded_when_the_job_trained(scaled_regression, client: TestClient, db_session):
    job, train_file, test_file = (scaled_regression[k] for k in ("job", "train_file", "test_file"))
    job.reproducibility = {"dataset": {"preprocessing_history": train_file.preprocessing_history}}
    train_file.preprocessing_history = []  # preprocessing changed after training
    db_session.add_all([job, train_file])
    db_session.commit()

    resp = client.post(f"/api/v1/model/analysis/{job.id}/evaluate", json={"file_id": str(test_file.id)})

    assert resp.json()["preprocessing"]["applied"] is True
    assert resp.json()["metrics"]["mae"] == pytest.approx(0.0, abs=1e-4)


def test_batch_predict_returns_raw_rows_with_predictions(scaled_regression, client: TestClient):
    job, test_file = scaled_regression["job"], scaled_regression["test_file"]

    resp = client.post(f"/api/v1/model/analysis/{job.id}/batch-predict", json={"file_id": str(test_file.id)})

    assert resp.status_code == 200
    rows = resp.json()["preview_rows"]
    assert [row["x"] for row in rows] == [10.0, 40.0, 80.0]
    assert [row["predicted_value"] for row in rows] == pytest.approx([0.1, 0.4, 0.8], abs=1e-4)
    assert resp.json()["preprocessing"]["applied"] is True
