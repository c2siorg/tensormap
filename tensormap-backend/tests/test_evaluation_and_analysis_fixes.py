"""Regression tests for analysis 404/inf handling, evaluation label/log_loss/inf fixes, and empty CSV handling."""

import warnings
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf
from sqlmodel import Session

from app.exceptions import AppException
from app.models.data import DataFile
from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob, TrainingStatus
from app.services.data_upload import add_file_service, get_all_files_service
from app.services.evaluation_service import EvaluationService
from app.services.interpretability import InterpretabilityService
from app.shared.csv_columns import read_csv_columns
from app.shared.enums import ProblemType


def _seed_completed_job(db_session: Session, model_type: int = ProblemType.CLASSIFICATION) -> str:
    model = ModelBasic(
        model_name=f"m_{uuid4().hex[:8]}",
        model_type=model_type,
        graph_ir={},
    )
    db_session.add(model)
    db_session.commit()
    db_session.refresh(model)

    job_id = str(uuid4())
    job = TrainingJob(
        id=job_id,
        model_id=model.id,
        status=TrainingStatus.COMPLETED,
        started_at=datetime.now(UTC),
        completed_at=datetime.now(UTC),
    )
    db_session.add(job)
    db_session.commit()
    return job_id


@pytest.mark.parametrize(
    ("endpoint", "model_type"),
    [
        ("uncertainty", ProblemType.CLASSIFICATION),
        ("confusion-matrix", ProblemType.CLASSIFICATION),
        ("roc-curve", ProblemType.CLASSIFICATION),
        ("calibration-curve", ProblemType.CLASSIFICATION),
        ("predictions", ProblemType.CLASSIFICATION),
        ("residuals", ProblemType.REGRESSION),
    ],
)
def test_missing_model_keras_returns_404_without_path_leak(
    client, db_session: Session, tmp_path: Path, endpoint, model_type
):
    """Missing model.keras must return 404 across all analysis endpoints (not Keras 3 ValueError 400/500)."""
    job_id = _seed_completed_job(db_session, model_type=model_type)
    with patch("app.services.interpretability.EXPORTS_BASE", tmp_path):
        resp = client.get(f"/api/v1/model/analysis/{job_id}/{endpoint}")
    assert resp.status_code == 404
    assert str(tmp_path) not in resp.text


def test_load_split_dataset_drops_inf_matching_training(db_session: Session, tmp_path: Path):
    """_load_split_dataset drops inf/-inf rows just like model_run._prepare_training_data."""
    df = pd.DataFrame(
        {
            "f1": [1.0, np.inf, 3.0, 4.0, -np.inf, 6.0, 7.0, 8.0, 9.0, 10.0],
            "f2": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        }
    )
    csv_name = f"inf_{uuid4().hex[:6]}.csv"
    df.to_csv(tmp_path / csv_name, index=False)

    data_file = DataFile(file_name="inf.csv", disk_name=csv_name, file_type="csv", row_count=10)
    db_session.add(data_file)
    db_session.commit()
    db_session.refresh(data_file)

    model = ModelBasic(
        model_name=f"inf_model_{uuid4().hex[:6]}",
        file_id=data_file.id,
        target_field="target",
        model_type=ProblemType.CLASSIFICATION,
        training_split=75.0,
    )
    db_session.add(model)
    db_session.commit()
    db_session.refresh(model)

    job_id = str(uuid4())
    db_session.add(TrainingJob(id=job_id, model_id=model.id, status=TrainingStatus.COMPLETED))
    db_session.commit()

    with patch("app.config.get_settings") as ms:
        ms.return_value.upload_folder = str(tmp_path)
        X_test, y_test, _, _, _ = InterpretabilityService()._load_split_dataset(job_id, db_session)

    # 8 finite rows * 0.75 = 6 train -> 2 test rows, all finite
    assert len(X_test) == 2
    assert len(y_test) == 2
    assert np.all(np.isfinite(X_test))


def test_evaluate_drops_unseen_numeric_labels_aligns_non_zero_indexed_and_computes_log_loss(
    db_session: Session, tmp_path: Path
):
    """Unseen labels keep gapped numeric indices and log_loss uses full output indices."""
    upload_dir = tmp_path / "uploads"
    export_dir = tmp_path / "exports"
    upload_dir.mkdir(parents=True)

    # Training CSV has gapped numeric classes 0 and 2.
    train_df = pd.DataFrame(
        {
            "f1": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "f2": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "label": [0, 2, 0, 2, 0, 2],
        }
    )
    # Holdout CSV includes an unseen label 99 and an inf row.
    test_df = pd.DataFrame(
        {
            "f1": [0.1, 0.2, 0.3, np.inf],
            "f2": [1.0, 2.0, 3.0, 4.0],
            "label": [0, 2, 99, 0],
        }
    )
    train_df.to_csv(upload_dir / "train.csv", index=False)
    test_df.to_csv(upload_dir / "test.csv", index=False)

    train_file = DataFile(file_name="train.csv", disk_name="train.csv", file_type="csv")
    test_file = DataFile(file_name="test.csv", disk_name="test.csv", file_type="csv")
    db_session.add(train_file)
    db_session.add(test_file)
    db_session.commit()
    db_session.refresh(train_file)
    db_session.refresh(test_file)

    model = ModelBasic(
        model_name=f"eval_m_{uuid4().hex[:6]}",
        file_id=train_file.id,
        target_field="label",
        model_type=ProblemType.CLASSIFICATION,
        training_split=80.0,
    )
    db_session.add(model)
    db_session.commit()
    db_session.refresh(model)

    job_id = str(uuid4())
    db_session.add(TrainingJob(id=job_id, model_id=model.id, status=TrainingStatus.COMPLETED))
    db_session.commit()

    # Build a deterministic 3-class model predicting class index 0 for row 0 and class index 1 for row 1
    keras_model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(2,)),
            tf.keras.layers.Dense(3, activation="softmax"),
        ]
    )
    keras_model.layers[-1].set_weights(
        [np.zeros((2, 3), dtype=np.float32), np.array([0.0, 0.0, 10.0], dtype=np.float32)]
    )
    job_export = export_dir / job_id
    job_export.mkdir(parents=True)
    keras_model.save(job_export / "model.keras")

    with (
        patch("app.services.evaluation_service.get_settings") as ms,
        patch("app.services.evaluation_service.EXPORTS_BASE", export_dir),
    ):
        ms.return_value.upload_folder = str(upload_dir)
        result = EvaluationService().evaluate_holdout_dataset(
            job_id=job_id,
            file_id=test_file.id,
            target_field="label",
            batch_size=32,
            session=db_session,
        )

    # Row with inf and unseen label 99 are dropped; labels 0 and 2 retain output indices.
    assert result.total_samples == 2
    assert sum(sum(row) for row in result.metrics["confusion_matrix"]) == 2
    confusion_matrix = result.metrics["confusion_matrix"]
    assert confusion_matrix[0][2] == 1
    assert confusion_matrix[2][2] == 1
    assert result.metrics["log_loss"] is not None


def test_batch_predict_rejects_all_inf_rows_with_400(db_session: Session, tmp_path: Path):
    """Batch prediction filters inf/-inf rows and returns 400 if none remain."""
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True)
    pd.DataFrame({"f1": [1.0, 2.0], "label": [0, 1]}).to_csv(upload_dir / "train.csv", index=False)
    pd.DataFrame({"f1": [np.inf, -np.inf, 1e100]}).to_csv(upload_dir / "pred.csv", index=False)

    train_file = DataFile(file_name="train.csv", disk_name="train.csv", file_type="csv")
    pred_file = DataFile(file_name="pred.csv", disk_name="pred.csv", file_type="csv")
    db_session.add(train_file)
    db_session.add(pred_file)
    db_session.commit()
    db_session.refresh(train_file)
    db_session.refresh(pred_file)

    model = ModelBasic(
        model_name=f"pred_m_{uuid4().hex[:6]}",
        file_id=train_file.id,
        target_field="label",
        model_type=ProblemType.CLASSIFICATION,
    )
    db_session.add(model)
    db_session.commit()
    db_session.refresh(model)

    job_id = str(uuid4())
    db_session.add(TrainingJob(id=job_id, model_id=model.id, status=TrainingStatus.COMPLETED))
    db_session.commit()

    with patch("app.services.evaluation_service.get_settings") as ms:
        ms.return_value.upload_folder = str(upload_dir)
        with warnings.catch_warnings(record=True) as caught, pytest.raises(AppException) as exc_info:
            warnings.simplefilter("always", RuntimeWarning)
            EvaluationService().run_batch_prediction(job_id, pred_file.id, 32, db_session)
        assert exc_info.value.status_code == 400
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_empty_csv_upload_rejected_cleanly_and_backfill_handles_empty_data_error(tmp_path: Path):
    """0-byte CSV upload returns 400 without orphaned file, and read_csv_columns/listing handle EmptyDataError."""
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    assert read_csv_columns(str(empty_csv)) is None

    db = MagicMock()
    fw = MagicMock()
    fw.filename = "empty.csv"
    fw.file.seek = MagicMock()
    fw.file.tell = MagicMock(return_value=0)
    fw.save = MagicMock(side_effect=lambda p: Path(p).write_text("", encoding="utf-8"))

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    with patch("app.services.data_upload.get_settings") as ms:
        ms.return_value.max_content_length = 200 * 1024 * 1024
        ms.return_value.upload_folder = str(upload_dir)
        body, status = add_file_service(db, fw)

    assert status == 400
    assert body["success"] is False
    assert list(upload_dir.iterdir()) == []

    # Backfill in get_all_files_service with an empty CSV on disk must not 500
    (upload_dir / "legacy_empty.csv").write_text("", encoding="utf-8")
    f = MagicMock()
    f.id = uuid4()
    f.file_name = "legacy_empty"
    f.file_type = "csv"
    f.disk_name = "legacy_empty.csv"
    f.columns = None
    f.row_count = None
    db.exec.side_effect = [MagicMock(one=MagicMock(return_value=1)), MagicMock(all=MagicMock(return_value=[f]))]

    with patch("app.services.data_upload.get_settings") as ms:
        ms.return_value.upload_folder = str(upload_dir)
        list_body, list_status = get_all_files_service(db)

    assert list_status == 200
    assert list_body["data"][0]["fields"] == []
    assert list_body["data"][0]["error"] is True
