"""Unit and integration tests for training job cancellation lifecycle,

eval skipping, and artifact protection (Fixes Issue #469).
"""

from datetime import UTC, datetime
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from app.callbacks.cancellation_callback import CancellationCheckCallback
from app.callbacks.metrics_callback import MetricsCallback
from app.models.training_job import TrainingJob, TrainingStatus
from app.services.model_run import _should_skip_evaluation


def _seed_job(session_factory, status=TrainingStatus.RUNNING, hyperparams=None):
    with session_factory() as session:
        job = TrainingJob(
            id=str(uuid4()),
            model_id=1,
            status=status,
            hyperparams=hyperparams or {"epochs": 5, "batch_size": 32},
            started_at=datetime.now(UTC),
        )
        session.add(job)
        session.commit()
        return job.id


# ---------------------------------------------------------------------------
# CancellationCheckCallback unit tests
# ---------------------------------------------------------------------------


def test_cancellation_detected_during_batch_execution(training_session_factory):
    """Callback detects cancellation mid-epoch on batch boundaries."""
    job_id = _seed_job(training_session_factory, status=TrainingStatus.RUNNING)
    cb = CancellationCheckCallback(job_id, training_session_factory, check_interval_batches=2)
    model = MagicMock()
    model.stop_training = False
    cb.set_model(model)

    # Batch 1: Not a check interval, shouldn't trigger
    cb.on_train_batch_begin(0)
    assert cb.cancelled is False
    assert model.stop_training is False

    # Flip status in DB to CANCELLED
    with training_session_factory() as session:
        job = session.get(TrainingJob, job_id)
        job.status = TrainingStatus.CANCELLED
        session.add(job)
        session.commit()

    # Batch 2: Hits check_interval (counter=2), detects cancellation
    cb.on_train_batch_begin(1)
    assert cb.cancelled is True
    assert model.stop_training is True


def test_cancellation_halt_on_epoch_begin(training_session_factory):
    """Callback halts training at the start of an epoch."""
    job_id = _seed_job(training_session_factory, status=TrainingStatus.CANCELLED)
    cb = CancellationCheckCallback(job_id, training_session_factory)
    model = MagicMock()
    model.stop_training = False
    cb.set_model(model)

    cb.on_epoch_begin(0)
    assert cb.cancelled is True
    assert model.stop_training is True


def test_cancellation_halt_on_test_begin(training_session_factory):
    """Callback halts evaluation immediately if cancellation flag is active."""
    job_id = _seed_job(training_session_factory, status=TrainingStatus.CANCELLED)
    cb = CancellationCheckCallback(job_id, training_session_factory)
    model = MagicMock()
    model.stop_training = False
    cb.set_model(model)

    cb.on_test_begin()
    assert cb.cancelled is True
    assert model.stop_training is True


def test_cancellation_when_job_row_deleted(training_session_factory):
    """A job removed by a model/project cascade delete stops the orphaned training thread."""
    job_id = _seed_job(training_session_factory, status=TrainingStatus.RUNNING)
    cb = CancellationCheckCallback(job_id, training_session_factory, check_interval_batches=1)
    model = MagicMock()
    model.stop_training = False
    cb.set_model(model)

    cb.on_epoch_begin(0)
    assert cb.cancelled is False

    with training_session_factory() as session:
        session.delete(session.get(TrainingJob, job_id))
        session.commit()

    cb.on_train_batch_begin(0)
    assert cb.cancelled is True
    assert model.stop_training is True


def test_cancellation_for_unknown_job_id(training_session_factory):
    """A callback pointed at a job that never existed halts instead of training unobserved."""
    cb = CancellationCheckCallback(str(uuid4()), training_session_factory)
    model = MagicMock()
    model.stop_training = False
    cb.set_model(model)

    cb.on_train_begin()

    assert cb.cancelled is True
    assert model.stop_training is True


def test_fit_stops_early_when_job_deleted_mid_training(training_session_factory):
    """End to end: a real Keras fit exits after the job row is deleted mid-run."""
    import numpy as np
    import tensorflow as tf

    job_id = _seed_job(training_session_factory, status=TrainingStatus.RUNNING)
    epochs_run: list[int] = []

    class DeleteJobAfterFirstEpoch(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            epochs_run.append(epoch)
            if epoch == 0:
                with training_session_factory() as session:
                    session.delete(session.get(TrainingJob, job_id))
                    session.commit()

    model = tf.keras.Sequential([tf.keras.Input(shape=(2,)), tf.keras.layers.Dense(1)])
    model.compile(optimizer="sgd", loss="mse")
    x = np.random.rand(8, 2).astype("float32")
    y = np.random.rand(8, 1).astype("float32")

    model.fit(
        x,
        y,
        epochs=10,
        batch_size=4,
        verbose=0,
        callbacks=[DeleteJobAfterFirstEpoch(), CancellationCheckCallback(job_id, training_session_factory)],
    )

    # The flag is raised at the start of epoch 1; Keras finishes that epoch and then exits.
    assert epochs_run == [0, 1]


def test_real_callback_stack_stops_cleanly_when_job_deleted(training_session_factory, tmp_path):
    """The production callback stack, with foreign keys enforced, handles a deleted job.

    Postgres always enforces FKs; SQLite only does with the pragma. Before the fix,
    ``MetricsCallback`` inserted metric rows for the deleted job and ``fit`` raised
    ``IntegrityError``; ``LatestCheckpointCallback`` also recreated the job's export directory.
    """
    import numpy as np
    import tensorflow as tf
    from sqlmodel import select

    from app.callbacks.resume_checkpoint import LatestCheckpointCallback
    from app.models.training_metric import TrainingMetric

    job_id = _seed_job(training_session_factory, status=TrainingStatus.RUNNING)
    with training_session_factory() as session:
        session.connection().exec_driver_sql("PRAGMA foreign_keys=ON")
        assert session.connection().exec_driver_sql("PRAGMA foreign_keys").scalar() == 1
        session.rollback()

    epochs_run: list[int] = []

    class DeleteJobAfterFirstEpoch(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            epochs_run.append(epoch)
            if epoch == 0:
                with training_session_factory() as session:
                    session.delete(session.get(TrainingJob, job_id))
                    session.commit()

    model = tf.keras.Sequential([tf.keras.Input(shape=(2,)), tf.keras.layers.Dense(1)])
    model.compile(optimizer="sgd", loss="mse")
    x = np.random.rand(8, 2).astype("float32")
    y = np.random.rand(8, 1).astype("float32")

    metrics_cb = MetricsCallback(job_id, training_session_factory, MagicMock(), loop=None)
    with patch("app.callbacks.metrics_callback.save_model_artifact") as save_artifact:
        model.fit(
            x,
            y,
            epochs=10,
            batch_size=4,
            verbose=0,
            callbacks=[
                DeleteJobAfterFirstEpoch(),
                metrics_cb,
                CancellationCheckCallback(job_id, training_session_factory),
                LatestCheckpointCallback(job_id, export_base=tmp_path, session_factory=training_session_factory),
            ],
        )
        assert metrics_cb.finalize_training(model) is False

    assert epochs_run == [0]
    save_artifact.assert_not_called()
    assert list(tmp_path.iterdir()) == [], "no export directory may be recreated for a deleted job"
    with training_session_factory() as session:
        assert session.exec(select(TrainingMetric)).all() == []


def test_checkpoint_is_still_saved_for_live_job_with_session_factory(training_session_factory, tmp_path):
    """Passing a session factory must not change behaviour while the job row exists."""
    import numpy as np
    import tensorflow as tf

    from app.callbacks.resume_checkpoint import LatestCheckpointCallback, latest_checkpoint

    job_id = _seed_job(training_session_factory, status=TrainingStatus.RUNNING)
    model = tf.keras.Sequential([tf.keras.Input(shape=(2,)), tf.keras.layers.Dense(1)])
    model.compile(optimizer="sgd", loss="mse")

    model.fit(
        np.random.rand(8, 2).astype("float32"),
        np.random.rand(8, 1).astype("float32"),
        epochs=2,
        batch_size=4,
        verbose=0,
        callbacks=[LatestCheckpointCallback(job_id, export_base=tmp_path, session_factory=training_session_factory)],
    )

    found = latest_checkpoint(job_id, export_base=tmp_path)
    assert found is not None
    assert found[1] == 2


def test_cancellation_no_action_for_running_job(training_session_factory):
    """Callback leaves model untouched when job remains RUNNING."""
    job_id = _seed_job(training_session_factory, status=TrainingStatus.RUNNING)
    cb = CancellationCheckCallback(job_id, training_session_factory, check_interval_batches=2)
    model = MagicMock()
    model.stop_training = False
    cb.set_model(model)

    cb.on_train_batch_begin(0)
    cb.on_train_batch_begin(1)
    cb.on_epoch_begin(1)
    cb.on_epoch_end(1)

    assert cb.cancelled is False
    assert model.stop_training is False


# ---------------------------------------------------------------------------
# Model evaluation skipping logic
# ---------------------------------------------------------------------------


def test_should_skip_evaluation_when_cancelled_flag_set(training_session_factory):
    """_should_skip_evaluation returns True if cancellation callback was cancelled."""
    job_id = _seed_job(training_session_factory, status=TrainingStatus.RUNNING)
    cb = CancellationCheckCallback(job_id, training_session_factory)
    cb.cancelled = True
    model = MagicMock()
    model.stop_training = False

    assert _should_skip_evaluation([cb], model) is True


def test_should_skip_evaluation_when_model_stop_training_set():
    """_should_skip_evaluation returns True if model.stop_training is True."""
    model = MagicMock()
    model.stop_training = True

    assert _should_skip_evaluation([], model) is True


def test_should_not_skip_evaluation_for_normal_run(training_session_factory):
    """_should_skip_evaluation returns False when no cancellation occurred."""
    job_id = _seed_job(training_session_factory, status=TrainingStatus.RUNNING)
    cb = CancellationCheckCallback(job_id, training_session_factory)
    model = MagicMock()
    model.stop_training = False

    assert _should_skip_evaluation([cb], model) is False


# ---------------------------------------------------------------------------
# MetricsCallback artifact protection & status emit tests
# ---------------------------------------------------------------------------


def test_cancelled_job_does_not_save_model_artifact(training_session_factory, tmp_path):
    """on_train_end skips model.save() and cleans up partial files when job was CANCELLED."""
    job_id = _seed_job(training_session_factory, status=TrainingStatus.CANCELLED)

    sio = MagicMock()
    cb = MetricsCallback(job_id, training_session_factory, sio, loop=None)
    model = MagicMock()
    cb.set_model(model)

    # Pre-create a partial model.keras in export_dir to test cleanup
    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True, exist_ok=True)
    partial_file = export_dir / "model.keras"
    partial_file.write_text("corrupted_data")

    with (
        patch("app.callbacks.metrics_callback.schedule_room_emit") as mock_emit,
        patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"),
    ):
        cb.on_train_end()

    # Verify model.save was NOT called
    model.save.assert_not_called()

    # Verify partial corrupted model file was cleaned up
    assert not partial_file.exists()

    # Verify terminal status event emitted with "cancelled"
    mock_emit.assert_called_once()
    event = mock_emit.call_args[0][3]
    assert event["type"] == "status"
    assert event["status"] == "cancelled"


def test_failed_job_does_not_save_model_artifact(training_session_factory, tmp_path):
    """on_train_end skips model.save() when job has FAILED."""
    job_id = _seed_job(training_session_factory, status=TrainingStatus.FAILED)

    sio = MagicMock()
    cb = MetricsCallback(job_id, training_session_factory, sio, loop=None)
    model = MagicMock()
    cb.set_model(model)

    with (
        patch("app.callbacks.metrics_callback.schedule_room_emit") as mock_emit,
        patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"),
    ):
        cb.on_train_end()

    model.save.assert_not_called()
    event = mock_emit.call_args[0][3]
    assert event["type"] == "status"
    assert event["status"] == "failed"


def test_successful_job_saves_model_artifact(training_session_factory, tmp_path):
    """on_train_end saves model.keras and marks COMPLETED for normal RUNNING jobs."""
    job_id = _seed_job(training_session_factory, status=TrainingStatus.RUNNING)

    sio = MagicMock()
    cb = MetricsCallback(job_id, training_session_factory, sio, loop=None)
    model = MagicMock()
    cb.set_model(model)

    with (
        patch("app.callbacks.metrics_callback.schedule_room_emit") as mock_emit,
        patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"),
    ):
        cb.on_train_end()

    # Model save was called
    model.save.assert_called_once()

    # Job status updated to COMPLETED in DB
    with training_session_factory() as session:
        job = session.get(TrainingJob, job_id)
        assert job.status == TrainingStatus.COMPLETED
        assert job.completed_at is not None

    # Status event emitted with "completed"
    mock_emit.assert_called_once()
    event = mock_emit.call_args[0][3]
    assert event["type"] == "status"
    assert event["status"] == "completed"


def test_cancellation_halt_on_train_begin(training_session_factory):
    """CancellationCheckCallback detects cancellation before training batches start."""
    job_id = _seed_job(training_session_factory, status=TrainingStatus.CANCELLED)
    cb = CancellationCheckCallback(job_id, training_session_factory)
    model = MagicMock()
    model.stop_training = False
    cb.set_model(model)

    cb.on_train_begin()
    assert cb.cancelled is True
    assert model.stop_training is True


def test_cancelled_job_not_overwritten_to_running_at_train_begin(training_session_factory):
    """MetricsCallback.on_train_begin preserves CANCELLED status and stops training."""
    job_id = _seed_job(training_session_factory, status=TrainingStatus.CANCELLED)
    sio = MagicMock()
    cb = MetricsCallback(job_id, training_session_factory, sio, loop=None)
    model = MagicMock()
    model.stop_training = False
    cb.set_model(model)

    cb.on_train_begin()

    with training_session_factory() as session:
        job = session.get(TrainingJob, job_id)
        assert job.status == TrainingStatus.CANCELLED
    assert model.stop_training is True


def test_train_in_thread_skips_when_job_already_cancelled(training_session_factory):
    """_train_in_thread skips model_run and emits cancellation event if job is CANCELLED."""
    from app.services.training_service import _train_in_thread

    job_id = _seed_job(training_session_factory, status=TrainingStatus.CANCELLED)

    with (
        patch("app.services.training_service.make_session", training_session_factory),
        patch("app.services.model_run.model_run") as mock_run,
        patch("app.callbacks.metrics_callback.schedule_room_emit") as mock_emit,
    ):
        _train_in_thread("test_model", job_id, loop=None)

    mock_run.assert_not_called()
    mock_emit.assert_called_once()
    event = mock_emit.call_args[0][3]
    assert event["type"] == "status"
    assert event["status"] == "cancelled"


def test_train_in_thread_emits_failure_event_on_exception(training_session_factory):
    """_train_in_thread emits status='failed' Socket.IO event when model_run raises."""
    from app.services.training_service import _train_in_thread

    job_id = _seed_job(training_session_factory, status=TrainingStatus.RUNNING)
    loop_mock = MagicMock()

    with (
        patch("app.services.training_service.make_session", training_session_factory),
        patch("app.services.model_run.model_run", side_effect=RuntimeError("Dataset tensor shape mismatch")),
        patch("app.callbacks.metrics_callback.schedule_room_emit") as mock_emit,
    ):
        _train_in_thread("test_model", job_id, loop=loop_mock)

    mock_emit.assert_called_once()
    event = mock_emit.call_args[0][3]
    assert event["type"] == "status"
    assert event["status"] == "failed"
    assert event["job_id"] == job_id
    assert event["phase"] is None
    assert event["epoch"] is None
    assert event["batch"] is None
    assert event["steps"] is None
    assert "Dataset tensor shape mismatch" in event["error"]
    assert "Dataset tensor shape mismatch" in event["error_message"]


def test_cancel_training_job_endpoint_emits_room_event(client, db_session):
    """DELETE /model/training-job/{id} transitions status and emits socket event to room."""
    from unittest.mock import AsyncMock

    from app.models.ml import ModelBasic

    model = ModelBasic(model_name="test_cancel_emit_model")
    db_session.add(model)
    db_session.commit()

    job = TrainingJob(
        id=str(uuid4()),
        model_id=model.id,
        status=TrainingStatus.PENDING,
        hyperparams={"epochs": 5},
    )
    db_session.add(job)
    db_session.commit()

    with patch("app.socketio_instance.sio.emit", new_callable=AsyncMock) as mock_sio_emit:
        resp = client.delete(f"/api/v1/model/training-job/{job.id}")

    assert resp.status_code == 204
    db_session.refresh(job)
    assert job.status == TrainingStatus.CANCELLED
    assert job.completed_at is not None

    mock_sio_emit.assert_awaited_once()
    call_kwargs = mock_sio_emit.call_args.kwargs
    assert call_kwargs["room"] == job.id
    event_payload = mock_sio_emit.call_args[0][1]
    assert event_payload["type"] == "status"
    assert event_payload["status"] == "cancelled"


def test_cancellation_callback_rejects_invalid_check_interval(training_session_factory):
    for bad_interval in (0, -3, False, True, 1.5):
        with pytest.raises(ValueError, match="check_interval_batches"):
            CancellationCheckCallback("job-1", training_session_factory, check_interval_batches=bad_interval)  # type: ignore[arg-type]
