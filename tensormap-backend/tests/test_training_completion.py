"""Tests for atomic model.keras persistence and deferred training completion."""

import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import tensorflow as tf

from app.callbacks.metrics_callback import MetricsCallback, save_model_artifact
from app.callbacks.resume_checkpoint import checkpoint_directory, latest_checkpoint
from app.models.data import DataFile
from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob, TrainingStatus
from app.services.model_run import model_run
from app.shared.enums import ProblemType


def _seed_job(factory, status: TrainingStatus = TrainingStatus.PENDING, model_id: int = 1) -> str:
    with factory() as session:
        job = TrainingJob(model_id=model_id, status=status)
        session.add(job)
        session.commit()
        session.refresh(job)
        return job.id


def _seed_tabular_training_fixture(factory, tmp_path: Path) -> tuple[str, str]:
    """Create a CSV dataset, Keras model JSON, ModelBasic, and PENDING TrainingJob."""
    csv_path = tmp_path / "train.csv"
    pd.DataFrame(
        {
            "f1": [0.0, 0.1, 0.2, 0.3, 0.8, 0.9, 1.0, 1.1, 0.2, 0.9],
            "f2": [0.0, 0.2, 0.1, 0.4, 0.9, 0.8, 1.1, 1.0, 0.1, 0.8],
            "target": [0, 0, 0, 0, 1, 1, 1, 1, 0, 1],
        }
    ).to_csv(csv_path, index=False)

    keras_model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(2,)),
            tf.keras.layers.Dense(4, activation="relu"),
            tf.keras.layers.Dense(2, activation="softmax"),
        ]
    )
    model_name = f"completion_model_{uuid.uuid4().hex[:8]}"
    model_json_dir = tmp_path / "json-models"
    model_json_dir.mkdir(parents=True, exist_ok=True)
    (model_json_dir / f"{model_name}.json").write_text(keras_model.to_json(), encoding="utf-8")

    with factory() as session:
        data_file = DataFile(
            file_name="train.csv",
            file_type="csv",
            disk_name="train.csv",
            columns=["f1", "f2", "target"],
            row_count=10,
        )
        session.add(data_file)
        session.commit()
        session.refresh(data_file)

        model_row = ModelBasic(
            model_name=model_name,
            file_id=data_file.id,
            model_type=int(ProblemType.CLASSIFICATION),
            target_field="target",
            training_split=80.0,
            optimizer="adam",
            metric="accuracy",
            epochs=2,
            batch_size=4,
            loss="sparse_categorical_crossentropy",
        )
        session.add(model_row)
        session.commit()
        session.refresh(model_row)

    job_id = _seed_job(factory, status=TrainingStatus.PENDING, model_id=model_row.id)
    return model_name, job_id


class TestSaveModelArtifact:
    def test_saves_atomically_without_leaving_temp_files(self, tmp_path):
        model = tf.keras.Sequential([tf.keras.layers.Input(shape=(2,)), tf.keras.layers.Dense(1)])

        saved_path = save_model_artifact(model, "job-atomic", export_base=tmp_path)

        assert saved_path == tmp_path / "job-atomic" / "model.keras"
        assert saved_path.is_file()
        assert [p.name for p in saved_path.parent.iterdir()] == ["model.keras"]
        loaded = tf.keras.models.load_model(saved_path)
        assert len(loaded.layers) == 1

    def test_cleans_up_temp_file_and_reraises_on_save_failure(self, tmp_path):
        export_dir = tmp_path / "job-fail"
        export_dir.mkdir(parents=True)
        existing_artifact = export_dir / "model.keras"
        existing_artifact.write_bytes(b"existing-valid-artifact")

        failing_model = MagicMock()

        def _partial_write_then_fail(path):
            Path(path).write_bytes(b"corrupted-partial")
            raise OSError("disk full")

        failing_model.save.side_effect = _partial_write_then_fail

        with pytest.raises(OSError, match="disk full"):
            save_model_artifact(failing_model, "job-fail", export_base=tmp_path)

        assert existing_artifact.read_bytes() == b"existing-valid-artifact"
        assert [p.name for p in export_dir.iterdir()] == ["model.keras"]


class TestMetricsCallbackCompletionOrdering:
    def test_commit_failure_removes_artifact(self, training_session_factory, tmp_path):
        job_id = _seed_job(training_session_factory, status=TrainingStatus.RUNNING)

        session = MagicMock()
        session.execute.return_value.rowcount = 1
        session.commit.side_effect = RuntimeError("database unavailable")
        session_context = MagicMock()
        session_context.__enter__.return_value = session
        session_context.__exit__.return_value = False

        cb = MetricsCallback(
            job_id,
            MagicMock(return_value=session_context),
            MagicMock(),
            loop=MagicMock(),
        )
        model = MagicMock()
        model.save.side_effect = lambda p: Path(p).write_bytes(b"keras-bytes")
        cb.set_model(model)

        with (
            patch("app.services.model_export.EXPORTS_BASE", tmp_path),
            pytest.raises(RuntimeError, match="database unavailable"),
        ):
            cb.finalize_training(model)

        session.rollback.assert_called_once()
        assert not (tmp_path / job_id / "model.keras").exists()

    def test_save_failure_is_not_swallowed_and_does_not_mark_completed(self, training_session_factory, tmp_path):
        job_id = _seed_job(training_session_factory, status=TrainingStatus.RUNNING)
        cb = MetricsCallback(job_id, training_session_factory, MagicMock(), loop=None)
        model = MagicMock()
        model.save.side_effect = OSError("no space left")
        cb.set_model(model)

        with (
            patch("app.services.model_export.EXPORTS_BASE", tmp_path),
            patch("app.callbacks.metrics_callback.schedule_room_emit") as mock_emit,
            pytest.raises(OSError, match="no space left"),
        ):
            cb.on_train_end()

        with training_session_factory() as session:
            job = session.get(TrainingJob, job_id)
            assert job.status == TrainingStatus.RUNNING
            assert job.completed_at is None
        mock_emit.assert_not_called()
        assert not (tmp_path / job_id / "model.keras").exists()

    def test_model_keras_exists_before_completed_commit_and_emit(self, training_session_factory, tmp_path):
        job_id = _seed_job(training_session_factory, status=TrainingStatus.RUNNING)
        cb = MetricsCallback(job_id, training_session_factory, MagicMock(), loop=MagicMock())
        model = MagicMock()
        model.save.side_effect = lambda p: Path(p).write_bytes(b"keras-bytes")
        cb.set_model(model)

        observations: list[tuple[str, bool, str]] = []

        def _record_emit(_sio, _loop, _jid, data):
            artifact_exists = (tmp_path / job_id / "model.keras").is_file()
            with training_session_factory() as session:
                db_status = session.get(TrainingJob, job_id).status.value
            observations.append((data.get("status"), artifact_exists, db_status))

        with (
            patch("app.services.model_export.EXPORTS_BASE", tmp_path),
            patch("app.callbacks.metrics_callback.schedule_room_emit", side_effect=_record_emit),
        ):
            cb.on_train_end()

        assert observations == [("completed", True, "completed")]

    def test_concurrent_cancel_during_save_removes_artifact_and_keeps_cancelled(
        self, training_session_factory, tmp_path
    ):
        job_id = _seed_job(training_session_factory, status=TrainingStatus.RUNNING)
        cb = MetricsCallback(job_id, training_session_factory, MagicMock(), loop=MagicMock())

        def _save_while_cancelled(path):
            Path(path).write_bytes(b"keras-bytes")
            with training_session_factory() as session:
                job = session.get(TrainingJob, job_id)
                job.status = TrainingStatus.CANCELLED
                session.add(job)
                session.commit()

        model = MagicMock()
        model.save.side_effect = _save_while_cancelled
        cb.set_model(model)

        with (
            patch("app.services.model_export.EXPORTS_BASE", tmp_path),
            patch("app.callbacks.metrics_callback.schedule_room_emit") as mock_emit,
        ):
            result = cb.finalize_training(model)

        assert result is False
        assert not (tmp_path / job_id / "model.keras").exists()
        with training_session_factory() as session:
            assert session.get(TrainingJob, job_id).status == TrainingStatus.CANCELLED
        mock_emit.assert_called_once()
        assert mock_emit.call_args[0][3]["status"] == "cancelled"


class TestModelRunCompletionLifecycle:
    def test_completed_committed_and_emitted_only_after_evaluation_and_save(
        self, training_session_factory, tmp_path, monkeypatch
    ):
        exports_base = tmp_path / "exports"
        monkeypatch.setattr("app.services.model_export.EXPORTS_BASE", exports_base)
        monkeypatch.setattr("app.callbacks.resume_checkpoint.EXPORTS_BASE", exports_base)
        monkeypatch.setattr("app.services.model_run.MODEL_GENERATION_LOCATION", str(tmp_path / "json-models"))
        monkeypatch.setattr(
            "app.services.model_run._helper_generate_file_location",
            lambda _db, file_id: str(tmp_path / "train.csv"),
        )

        model_name, job_id = _seed_tabular_training_fixture(training_session_factory, tmp_path)
        emitted_events: list[dict] = []
        eval_snapshots: list[tuple[str, bool, list[str]]] = []

        original_evaluate = tf.keras.Model.evaluate

        def _inspecting_evaluate(self, *args, **kwargs):
            with training_session_factory() as session:
                status_during_eval = session.get(TrainingJob, job_id).status.value
            artifact_during_eval = (exports_base / job_id / "model.keras").exists()
            statuses_emitted = [e.get("status") for e in emitted_events if e.get("type") == "status"]
            eval_snapshots.append((status_during_eval, artifact_during_eval, statuses_emitted))
            return original_evaluate(self, *args, **kwargs)

        monkeypatch.setattr(tf.keras.Model, "evaluate", _inspecting_evaluate)
        monkeypatch.setattr(
            "app.callbacks.metrics_callback.schedule_room_emit",
            lambda _sio, _loop, _jid, data: emitted_events.append(data),
        )

        with training_session_factory() as session:
            model_run(model_name, session, loop=MagicMock(), job_id=job_id)

        assert len(eval_snapshots) == 3
        assert all(snap == ("running", False, []) for snap in eval_snapshots)
        assert (exports_base / job_id / "model.keras").is_file()
        assert latest_checkpoint(job_id, exports_base) is None

        with training_session_factory() as session:
            job = session.get(TrainingJob, job_id)
            assert job.status == TrainingStatus.COMPLETED
            assert job.completed_at is not None

        status_events = [e["status"] for e in emitted_events if e.get("type") == "status"]
        assert status_events == ["completed"]

    def test_evaluation_failure_marks_failed_and_preserves_checkpoints(
        self, training_session_factory, tmp_path, monkeypatch
    ):
        exports_base = tmp_path / "exports"
        monkeypatch.setattr("app.services.model_export.EXPORTS_BASE", exports_base)
        monkeypatch.setattr("app.callbacks.resume_checkpoint.EXPORTS_BASE", exports_base)
        monkeypatch.setattr("app.services.model_run.MODEL_GENERATION_LOCATION", str(tmp_path / "json-models"))
        monkeypatch.setattr(
            "app.services.model_run._helper_generate_file_location",
            lambda _db, file_id: str(tmp_path / "train.csv"),
        )

        model_name, job_id = _seed_tabular_training_fixture(training_session_factory, tmp_path)
        emitted_events: list[dict] = []

        original_evaluate = tf.keras.Model.evaluate
        eval_calls = 0

        def _fail_post_fit_evaluate(self, *args, **kwargs):
            nonlocal eval_calls
            eval_calls += 1
            if eval_calls <= 2:
                return original_evaluate(self, *args, **kwargs)
            raise RuntimeError("evaluation crashed")

        monkeypatch.setattr(tf.keras.Model, "evaluate", _fail_post_fit_evaluate)
        monkeypatch.setattr(
            "app.callbacks.metrics_callback.schedule_room_emit",
            lambda _sio, _loop, _jid, data: emitted_events.append(data),
        )

        with training_session_factory() as session, pytest.raises(RuntimeError, match="evaluation crashed"):
            model_run(model_name, session, loop=MagicMock(), job_id=job_id)

        status_events = [e["status"] for e in emitted_events if e.get("type") == "status"]
        assert "completed" not in status_events
        assert status_events == ["failed"]
        assert not (exports_base / job_id / "model.keras").exists()
        assert latest_checkpoint(job_id, exports_base) is not None

        with training_session_factory() as session:
            job = session.get(TrainingJob, job_id)
            assert job.status == TrainingStatus.FAILED
            assert "evaluation crashed" in job.error_message

    def test_artifact_save_failure_marks_failed_and_preserves_checkpoints(
        self, training_session_factory, tmp_path, monkeypatch
    ):
        exports_base = tmp_path / "exports"
        monkeypatch.setattr("app.services.model_export.EXPORTS_BASE", exports_base)
        monkeypatch.setattr("app.callbacks.resume_checkpoint.EXPORTS_BASE", exports_base)
        monkeypatch.setattr("app.services.model_run.MODEL_GENERATION_LOCATION", str(tmp_path / "json-models"))
        monkeypatch.setattr(
            "app.services.model_run._helper_generate_file_location",
            lambda _db, file_id: str(tmp_path / "train.csv"),
        )

        model_name, job_id = _seed_tabular_training_fixture(training_session_factory, tmp_path)
        emitted_events: list[dict] = []

        monkeypatch.setattr(
            "app.callbacks.metrics_callback.save_model_artifact",
            MagicMock(side_effect=OSError("disk quota exceeded")),
        )
        monkeypatch.setattr(
            "app.callbacks.metrics_callback.schedule_room_emit",
            lambda _sio, _loop, _jid, data: emitted_events.append(data),
        )

        with training_session_factory() as session, pytest.raises(OSError, match="disk quota exceeded"):
            model_run(model_name, session, loop=MagicMock(), job_id=job_id)

        status_events = [e["status"] for e in emitted_events if e.get("type") == "status"]
        assert "completed" not in status_events
        assert status_events == ["failed"]
        assert not (exports_base / job_id / "model.keras").exists()
        assert checkpoint_directory(job_id, exports_base).is_dir()
        assert latest_checkpoint(job_id, exports_base) is not None

        with training_session_factory() as session:
            job = session.get(TrainingJob, job_id)
            assert job.status == TrainingStatus.FAILED
            assert "disk quota exceeded" in job.error_message
