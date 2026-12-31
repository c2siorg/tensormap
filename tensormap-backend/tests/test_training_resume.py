"""Tests for per-epoch checkpoints and resuming interrupted training jobs."""

import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.callbacks.cancellation_callback import CancellationCheckCallback
from app.callbacks.resume_checkpoint import (
    LatestCheckpointCallback,
    checkpoint_directory,
    clear_checkpoints,
    latest_checkpoint,
)
from app.exceptions import AppException
from app.models.data import DataFile
from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob, TrainingStatus
from app.models.training_metric import TrainingMetric
from app.services import training_resume
from app.services.model_run import _run
from app.services.training_service import get_job_metrics_grouped, update_job_status
from app.shared.enums import ProblemType


def _write_checkpoint(export_base: Path, job_id: str, epoch: int) -> Path:
    directory = checkpoint_directory(job_id, export_base)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"epoch-{epoch:04d}.keras"
    path.write_bytes(b"checkpoint")
    return path


@pytest.fixture
def export_base(tmp_path, monkeypatch) -> Path:
    """Point checkpoint storage at a temporary directory."""
    monkeypatch.setattr("app.callbacks.resume_checkpoint.EXPORTS_BASE", tmp_path)
    return tmp_path


@pytest.fixture
def resume_job(training_session_factory):
    """Create a failed job whose snapshot matches its model and dataset."""
    with training_session_factory() as session:
        file_id = uuid.uuid4()
        session.add(DataFile(id=file_id, file_name="resume-data", file_type="csv", disk_name="resume-data.csv"))
        model = ModelBasic(
            model_name="resume-model",
            file_id=file_id,
            model_type=int(ProblemType.CLASSIFICATION),
            target_field="y",
            training_split=80.0,
            optimizer="adam",
            metric="accuracy",
            epochs=5,
            batch_size=32,
            loss="sparse_categorical_crossentropy",
        )
        session.add(model)
        session.commit()
        session.refresh(model)

        job = TrainingJob(
            model_id=model.id,
            status=TrainingStatus.FAILED,
            hyperparams={},
            error_message="training crashed",
            reproducibility={
                "dataset": {"file_id": str(file_id), "fingerprint": "sha256:abc"},
                "training_config": {
                    "training_split": 80.0,
                    "target_field": "y",
                    "problem_type_id": int(ProblemType.CLASSIFICATION),
                    "batch_size": 32,
                    "optimizer": "adam",
                    "epochs": 5,
                    "loss": "sparse_categorical_crossentropy",
                    "metric": "accuracy",
                },
            },
        )
        session.add(job)
        session.commit()
        session.refresh(job)
        return {"job_id": job.id, "model_id": model.id, "file_id": file_id}


def _matching_dataset_snapshot(_db, _file_id):
    return {"fingerprint": "sha256:abc"}


# ---------------------------------------------------------------------------
# Checkpoint callback
# ---------------------------------------------------------------------------


class _FakeModel:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def save(self, path) -> None:
        if self.fail:
            raise OSError("disk full")
        Path(path).write_bytes(b"saved")


def test_checkpoint_callback_keeps_only_newest_epoch(export_base):
    callback = LatestCheckpointCallback("job-1", export_base=export_base)
    callback.set_model(_FakeModel())

    callback.on_epoch_end(0)
    assert latest_checkpoint("job-1", export_base) == (
        checkpoint_directory("job-1", export_base) / "epoch-0001.keras",
        1,
    )

    callback.on_epoch_end(1)
    saved = sorted(p.name for p in checkpoint_directory("job-1", export_base).glob("epoch-*.keras"))
    assert saved == ["epoch-0002.keras"]
    assert latest_checkpoint("job-1", export_base)[1] == 2
    assert callback.saved_epoch == 2


def test_checkpoint_callback_failure_keeps_training_and_previous_checkpoint(export_base, caplog):
    callback = LatestCheckpointCallback("job-1", export_base=export_base)
    callback.set_model(_FakeModel())
    callback.on_epoch_end(0)

    callback.set_model(_FakeModel(fail=True))
    callback.on_epoch_end(1)  # must not raise

    assert latest_checkpoint("job-1", export_base)[1] == 1
    assert not list(checkpoint_directory("job-1", export_base).glob(".epoch-*"))


@pytest.mark.slow
@pytest.mark.parametrize(
    ("cancel_epoch", "cancel_batch", "expected_checkpoint"),
    [
        pytest.param(1, 0, 1, id="mid-epoch"),
        pytest.param(2, 0, 2, id="mid-last-epoch"),
        pytest.param(0, 3, 1, id="between-epochs"),
        pytest.param(1, 2, 2, id="on-final-batch"),
    ],
)
def test_cancelled_run_checkpoints_only_fully_trained_epochs(
    training_session_factory, export_base, cancel_epoch, cancel_batch, expected_checkpoint
):
    """A cancelled run keeps the checkpoint of the last epoch that trained every batch."""
    import numpy as np
    import tensorflow as tf

    with training_session_factory() as session:
        job = TrainingJob(model_id=1, status=TrainingStatus.RUNNING)
        session.add(job)
        session.commit()
        job_id = job.id

    class CancelAfterBatch(tf.keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None) -> None:
            self.epoch = epoch

        def on_train_batch_end(self, batch, logs=None) -> None:
            if (self.epoch, batch) == (cancel_epoch, cancel_batch):
                with training_session_factory() as session:
                    update_job_status(job_id, TrainingStatus.CANCELLED, session)

    model = tf.keras.Sequential([tf.keras.layers.Input((2,)), tf.keras.layers.Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    steps_per_epoch = 4
    x = np.ones((steps_per_epoch * 8, 2), dtype="float32")
    y = np.ones((steps_per_epoch * 8, 1), dtype="float32")
    model.fit(
        x,
        y,
        epochs=3,
        batch_size=8,
        verbose=0,
        callbacks=[
            CancellationCheckCallback(job_id, training_session_factory, check_interval_batches=1),
            CancelAfterBatch(),
            LatestCheckpointCallback(job_id, export_base),
        ],
    )

    path, epoch = latest_checkpoint(job_id, export_base)
    assert epoch == expected_checkpoint
    assert int(tf.keras.models.load_model(path).optimizer.iterations) == expected_checkpoint * steps_per_epoch


# ---------------------------------------------------------------------------
# Resume validation
# ---------------------------------------------------------------------------


def test_prepare_resume_moves_failed_job_to_pending(resume_job, training_session_factory, export_base, monkeypatch):
    _write_checkpoint(export_base, resume_job["job_id"], 2)
    monkeypatch.setattr(training_resume, "resolve_dataset_snapshot", _matching_dataset_snapshot)

    with training_session_factory() as session:
        result = training_resume.prepare_resume(session, resume_job["job_id"])
        job = session.get(TrainingJob, resume_job["job_id"])

    assert result["resumed_from_epoch"] == 2
    assert result["total_epochs"] == 5
    assert result["status"] == "pending"
    assert job.status == TrainingStatus.PENDING
    assert job.completed_at is None
    assert job.error_message is None


@pytest.mark.parametrize(
    "status",
    [TrainingStatus.PENDING, TrainingStatus.RUNNING, TrainingStatus.COMPLETED],
)
def test_prepare_resume_rejects_non_resumable_status(resume_job, training_session_factory, export_base, status):
    _write_checkpoint(export_base, resume_job["job_id"], 2)
    with training_session_factory() as session:
        job = session.get(TrainingJob, resume_job["job_id"])
        job.status = status
        session.add(job)
        session.commit()

        with pytest.raises(AppException) as excinfo:
            training_resume.prepare_resume(session, resume_job["job_id"])

    assert excinfo.value.status_code == 409
    assert "failed or cancelled" in excinfo.value.message


def test_prepare_resume_requires_a_checkpoint(resume_job, training_session_factory, monkeypatch):
    monkeypatch.setattr(training_resume, "resolve_dataset_snapshot", _matching_dataset_snapshot)
    with training_session_factory() as session, pytest.raises(AppException) as excinfo:
        training_resume.prepare_resume(session, resume_job["job_id"])

    assert excinfo.value.status_code == 409
    assert "no checkpoint" in excinfo.value.message


def test_prepare_resume_rejects_changed_dataset(resume_job, training_session_factory, export_base, monkeypatch):
    _write_checkpoint(export_base, resume_job["job_id"], 2)
    monkeypatch.setattr(
        training_resume,
        "resolve_dataset_snapshot",
        lambda _db, _file_id: {"fingerprint": "sha256:changed"},
    )

    with training_session_factory() as session, pytest.raises(AppException) as excinfo:
        training_resume.prepare_resume(session, resume_job["job_id"])

    assert excinfo.value.status_code == 409
    assert "dataset has changed" in excinfo.value.message


def test_prepare_resume_rejects_changed_configuration(resume_job, training_session_factory, export_base, monkeypatch):
    _write_checkpoint(export_base, resume_job["job_id"], 2)
    monkeypatch.setattr(training_resume, "resolve_dataset_snapshot", _matching_dataset_snapshot)

    with training_session_factory() as session:
        model = session.get(ModelBasic, resume_job["model_id"])
        model.batch_size = 64
        session.add(model)
        session.commit()

        with pytest.raises(AppException) as excinfo:
            training_resume.prepare_resume(session, resume_job["job_id"])

    assert excinfo.value.status_code == 409
    assert "batch_size" in excinfo.value.message


def test_prepare_resume_waits_for_the_previous_worker_to_exit(
    resume_job, training_session_factory, export_base, monkeypatch
):
    _write_checkpoint(export_base, resume_job["job_id"], 2)
    monkeypatch.setattr(training_resume, "resolve_dataset_snapshot", _matching_dataset_snapshot)
    monkeypatch.setattr(training_resume, "is_training_active", lambda _job_id: True)

    with training_session_factory() as session, pytest.raises(AppException) as excinfo:
        training_resume.prepare_resume(session, resume_job["job_id"])

    assert excinfo.value.status_code == 409
    assert "still stopping" in excinfo.value.message


def test_prepare_resume_rejects_exhausted_epochs(resume_job, training_session_factory, export_base, monkeypatch):
    _write_checkpoint(export_base, resume_job["job_id"], 5)
    monkeypatch.setattr(training_resume, "resolve_dataset_snapshot", _matching_dataset_snapshot)

    with training_session_factory() as session, pytest.raises(AppException) as excinfo:
        training_resume.prepare_resume(session, resume_job["job_id"])

    assert excinfo.value.status_code == 400
    assert "nothing to resume" in excinfo.value.message


def test_prepare_resume_drops_metrics_after_the_checkpoint(
    resume_job, training_session_factory, export_base, monkeypatch
):
    job_id = resume_job["job_id"]
    _write_checkpoint(export_base, job_id, 2)
    monkeypatch.setattr(training_resume, "resolve_dataset_snapshot", _matching_dataset_snapshot)

    with training_session_factory() as session:
        for metric_job_id, epoch in [(job_id, 1), (job_id, 2), (job_id, 3), ("other-job", 3)]:
            session.add(TrainingMetric(job_id=metric_job_id, epoch=epoch, metric_name="loss", metric_value=0.5))
        session.commit()

        training_resume.prepare_resume(session, job_id)

    with training_session_factory() as session:
        assert [row["epoch"] for row in get_job_metrics_grouped(job_id, session)] == [1, 2]
        assert [row["epoch"] for row in get_job_metrics_grouped("other-job", session)] == [3]


# ---------------------------------------------------------------------------
# API and training-engine wiring
# ---------------------------------------------------------------------------


def test_resume_endpoint_launches_worker(client):
    prepared = {
        "job_id": "job-1",
        "model_name": "demo",
        "resumed_from_epoch": 2,
        "total_epochs": 5,
        "status": "pending",
    }
    with (
        patch("app.routers.training.prepare_resume", return_value=prepared),
        patch("app.routers.training.launch_training_job") as launch,
    ):
        response = client.post("/api/v1/model/training-job/job-1/resume")

    assert response.status_code == 202
    body = response.json()
    assert body["data"]["resumed_from_epoch"] == 2
    assert body["data"]["total_epochs"] == 5
    assert launch.call_args.kwargs["resume"] is True


def test_run_resume_loads_checkpoint_and_starts_at_next_epoch(training_session_factory, export_base):
    """A resumed run must load the checkpoint and pass ``initial_epoch`` to ``fit``."""
    config = MagicMock()
    config.model_type = ProblemType.CLASSIFICATION
    config.batch_size = 16
    config.epochs = 5
    config.optimizer = "adam"
    config.training_split = 50.0
    config.target_field = "y"
    config.loss = "sparse_categorical_crossentropy"
    config.metric = "accuracy"
    config.file_id = uuid.uuid4()

    job = MagicMock()
    job.hyperparams = {}
    job.reproducibility = {"dataset": {}, "training_config": {}}
    db = MagicMock()
    db.exec.return_value.first.return_value = config
    db.get.return_value = job

    fake_model = MagicMock()
    fake_model.optimizer = MagicMock()
    fake_model.stop_training = False
    checkpoint = _write_checkpoint(export_base, "job-x", 2)

    with (
        patch("app.services.model_run.latest_checkpoint", return_value=(checkpoint, 2)),
        patch("app.services.model_run.tf.keras.models.load_model", return_value=fake_model) as load_model,
        patch("app.services.model_run._helper_generate_file_location", return_value="/fake/data.csv"),
        patch("app.services.model_run.read_csv_cached", return_value=MagicMock()),
        patch(
            "app.services.model_run._prepare_training_data",
            return_value=(MagicMock(), MagicMock(), MagicMock(), MagicMock()),
        ),
        patch("app.services.model_run._build_training_callbacks", return_value=[]),
    ):
        _run("resume-model", db, job_id="job-x", resume=True)

    load_model.assert_called_once_with(str(checkpoint))
    fit_kwargs = fake_model.fit.call_args.kwargs
    assert fit_kwargs["initial_epoch"] == 2
    assert fit_kwargs["epochs"] == 5


@pytest.mark.slow
def test_resume_continues_a_real_keras_model_from_the_checkpoint(training_session_factory, export_base, tmp_path):
    """A real checkpoint is loaded and ``fit`` continues at the saved epoch."""
    import numpy as np
    import pandas as pd
    import tensorflow as tf

    rng = np.random.RandomState(0)
    features = pd.DataFrame({"a": rng.rand(20), "b": rng.rand(20), "y": rng.randint(0, 3, 20)})
    dataset_path = tmp_path / "data.csv"
    features.to_csv(dataset_path, index=False)

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input((2,)),
            tf.keras.layers.Dense(6, activation="relu"),
            tf.keras.layers.Dense(3, activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    x = features[["a", "b"]].values
    model.fit(x, features["y"].values, epochs=2, batch_size=8, verbose=0)
    checkpoint = _write_checkpoint(export_base, "job-real", 2)
    model.save(checkpoint)

    class EpochRecorder(tf.keras.callbacks.Callback):
        def __init__(self) -> None:
            super().__init__()
            self.epochs: list[int] = []

        def on_epoch_begin(self, epoch, logs=None) -> None:
            self.epochs.append(epoch)

    recorder = EpochRecorder()

    config = MagicMock()
    config.model_type = ProblemType.CLASSIFICATION
    config.batch_size = 8
    config.epochs = 5
    config.optimizer = "adam"
    config.training_split = 50.0
    config.target_field = "y"
    config.loss = "sparse_categorical_crossentropy"
    config.metric = "accuracy"
    config.file_id = uuid.uuid4()

    job = MagicMock()
    job.hyperparams = {}
    job.reproducibility = {"dataset": {}, "training_config": {}}
    db = MagicMock()
    db.exec.return_value.first.return_value = config
    db.get.return_value = job

    with (
        patch("app.services.model_run._helper_generate_file_location", return_value=str(dataset_path)),
        patch("app.services.model_run._build_training_callbacks", return_value=[recorder]),
    ):
        _run("resume-model", db, job_id="job-real", resume=True)

    assert recorder.epochs == [2, 3, 4]
    assert latest_checkpoint("job-real", export_base)[1] == 5


def test_checkpoint_directory_blocks_traversal(export_base):
    """checkpoint_directory rejects job_ids that escape export_base."""
    for bad_id in ("../outside", ".", ""):
        with pytest.raises(ValueError, match="Invalid job_id"):
            checkpoint_directory(bad_id, export_base)
        with pytest.raises(ValueError, match="Invalid job_id"):
            clear_checkpoints(bad_id, export_base)


@pytest.mark.parametrize("linked_job", [True, False])
def test_linked_checkpoint_paths_are_skipped(export_base, linked_job):
    original = _write_checkpoint(export_base, "other", 1)
    job = export_base / "linked"
    if linked_job:
        job.symlink_to(original.parent.parent, target_is_directory=True)
    else:
        job.mkdir()
        (job / "checkpoints").symlink_to(original.parent, target_is_directory=True)

    assert latest_checkpoint("linked", export_base) is None
    callback = LatestCheckpointCallback("linked", export_base)
    callback.set_model(_FakeModel())
    callback.on_epoch_end(1)
    assert callback.saved_epoch is None
    clear_checkpoints("linked", export_base)
    assert list(original.parent.iterdir()) == [original]
    assert original.read_bytes() == b"checkpoint"


@pytest.mark.parametrize("bad_epochs", [True, False, 3.5, float("inf"), float("nan"), 0, -2, "abc", None])
def test_validate_resume_rejects_unusable_snapshot_epochs(bad_epochs):
    """_validate_resume_against_snapshot rejects bool, non-integer float, and non-positive epochs."""
    from app.exceptions import AppException
    from app.services.training_resume import _validate_resume_against_snapshot

    file_id = uuid.uuid4()
    model = MagicMock()
    model.file_id = file_id
    model.training_split = 80.0
    model.target_field = "y"
    model.model_type = ProblemType.CLASSIFICATION
    model.batch_size = 32
    model.optimizer = "adam"
    model.epochs = bad_epochs
    model.loss = "sparse_categorical_crossentropy"
    model.metric = "accuracy"

    job = MagicMock()
    job.hyperparams = {}
    job.reproducibility = {
        "dataset": {"file_id": str(file_id), "fingerprint": "sha256:abc"},
        "training_config": {
            "training_split": 80.0,
            "target_field": "y",
            "problem_type_id": ProblemType.CLASSIFICATION,
            "batch_size": 32,
            "optimizer": "adam",
            "epochs": bad_epochs,
            "loss": "sparse_categorical_crossentropy",
            "metric": "accuracy",
        },
    }

    with (
        patch(
            "app.services.training_resume.resolve_dataset_snapshot",
            return_value={"file_id": str(file_id), "fingerprint": "sha256:abc"},
        ),
        pytest.raises(AppException) as exc_info,
    ):
        _validate_resume_against_snapshot(MagicMock(), job, model)

    assert exc_info.value.status_code == 409
    if isinstance(bad_epochs, float) and bad_epochs != bad_epochs:
        assert "epochs" in exc_info.value.message
    else:
        assert "usable epoch count" in exc_info.value.message


def test_latest_checkpoint_skips_symlinks(export_base):
    """latest_checkpoint ignores symlinked checkpoint files."""
    first = _write_checkpoint(export_base, "job-sym", 1)
    (first.parent / "epoch-0005.keras").symlink_to(first)
    result = latest_checkpoint("job-sym", export_base)
    assert result is not None
    assert result[1] == 1


def test_checkpoint_callback_handles_missing_steps_and_resets_flag(export_base):
    """Missing params['steps'] does not raise KeyError and epoch_interrupted resets per epoch."""
    callback = LatestCheckpointCallback("job-steps", export_base=export_base)
    model = _FakeModel()
    model.stop_training = True
    callback.set_model(model)
    callback.params = {}

    callback.on_epoch_begin(0)
    callback.on_train_batch_end(0)
    assert callback.epoch_interrupted is True
    callback.on_epoch_end(0)
    assert latest_checkpoint("job-steps", export_base) is None

    model.stop_training = False
    callback.on_epoch_begin(1)
    assert callback.epoch_interrupted is False
    callback.on_epoch_end(1)
    saved = latest_checkpoint("job-steps", export_base)
    assert saved is not None
    assert saved[1] == 2


def test_resume_state_false_when_checkpoint_reaches_total_epochs(export_base):
    """Jobs that already checkpointed the final epoch must not be advertised as resumable."""
    _write_checkpoint(export_base, "job-done", 5)
    job = MagicMock(spec=TrainingJob)
    job.id = "job-done"
    job.status = TrainingStatus.FAILED
    job.reproducibility = {"training_config": {"epochs": 5}}

    state = training_resume.resume_state(job)
    assert state == {"checkpoint_epoch": 5, "resumable": False}


def test_resume_state_true_when_checkpoint_before_total_epochs(export_base):
    """Jobs with remaining epochs remain resumable."""
    _write_checkpoint(export_base, "job-partial", 3)
    job = MagicMock(spec=TrainingJob)
    job.id = "job-partial"
    job.status = TrainingStatus.CANCELLED
    job.reproducibility = {"training_config": {"epochs": 5}}

    state = training_resume.resume_state(job)
    assert state == {"checkpoint_epoch": 3, "resumable": True}
