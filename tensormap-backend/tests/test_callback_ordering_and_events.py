"""Regression tests for callback execution order and versioned Socket.IO event contracts."""

from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import numpy as np
import tensorflow as tf
from sqlmodel import Session, select

from app.callbacks.cancellation_callback import CancellationCheckCallback
from app.callbacks.checkpoint_callback import BestModelCheckpointCallback
from app.callbacks.early_stopping import EarlyStoppingNotificationCallback
from app.callbacks.lr_schedulers import ReduceLROnPlateauCallback
from app.callbacks.metrics_callback import MetricsCallback
from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob, TrainingStatus
from app.models.training_metric import TrainingMetric
from app.services.model_run import _build_training_callbacks


@contextmanager
def _session_scope(session: Session):
    yield session


def _create_job(db_session: Session) -> str:
    model = ModelBasic(model_name=f"order_model_{uuid4().hex[:8]}", model_type=1)
    db_session.add(model)
    db_session.commit()
    db_session.refresh(model)

    job_id = str(uuid4())
    job = TrainingJob(id=job_id, model_id=model.id, status=TrainingStatus.RUNNING)
    db_session.add(job)
    db_session.commit()
    return job_id


def test_build_training_callbacks_orders_metrics_callback_last():
    """MetricsCallback must execute after weight-restoring and LR-decay callbacks."""
    with patch("app.services.training_service.make_session"):
        callbacks = _build_training_callbacks(
            "job-order",
            hyperparams={
                "reduce_lr_on_plateau": True,
                "early_stopping": True,
                "restore_best_weights": True,
            },
            has_validation=True,
        )

    types = [type(cb) for cb in callbacks]
    assert types[0] is CancellationCheckCallback
    assert types[-1] is MetricsCallback
    assert types.index(ReduceLROnPlateauCallback) < types.index(MetricsCallback)
    assert types.index(EarlyStoppingNotificationCallback) < types.index(MetricsCallback)
    assert types.index(BestModelCheckpointCallback) < types.index(MetricsCallback)


def test_saved_model_keras_has_restored_best_weights(db_session: Session, tmp_path):
    """Saved model.keras on disk must contain restored best weights, not final-epoch weights."""
    job_id = _create_job(db_session)
    model = tf.keras.Sequential([tf.keras.layers.Input(shape=(4,)), tf.keras.layers.Dense(2, use_bias=False)])
    model.compile(optimizer="sgd", loss="mse")

    with patch("app.services.training_service.make_session", side_effect=lambda: _session_scope(db_session)):
        callbacks = _build_training_callbacks(
            job_id,
            hyperparams={"restore_best_weights": True, "checkpoint_monitor": "val_loss"},
            has_validation=True,
        )

    for cb in callbacks:
        cb.set_model(model)

    with patch("app.services.model_export.EXPORTS_BASE", tmp_path):
        for cb in callbacks:
            cb.on_train_begin()

        # Epoch 1: best weights (all 1.0), val_loss = 0.2
        best_w = [np.ones((4, 2), dtype=np.float32) * 1.0]
        model.set_weights(best_w)
        for cb in callbacks:
            cb.on_epoch_end(0, logs={"loss": 0.3, "val_loss": 0.2})

        # Epoch 2: degraded weights (all 5.0), val_loss = 0.9
        worse_w = [np.ones((4, 2), dtype=np.float32) * 5.0]
        model.set_weights(worse_w)
        for cb in callbacks:
            cb.on_epoch_end(1, logs={"loss": 0.1, "val_loss": 0.9})

        for cb in callbacks:
            cb.on_train_end()

        callbacks[-1].finalize_training(model)

    saved_model = tf.keras.models.load_model(tmp_path / job_id / "model.keras")
    np.testing.assert_allclose(saved_model.get_weights()[0], best_w[0])

    job = db_session.get(TrainingJob, job_id)
    assert job.status == TrainingStatus.COMPLETED
    assert job.analysis_cache["best_checkpoint"]["epoch"] == 1
    assert job.analysis_cache["best_checkpoint"]["restored"] is True


def test_metrics_callback_persists_post_decay_lr(db_session: Session):
    """When ReduceLROnPlateau decays LR, MetricsCallback persists the updated LR for that epoch."""
    job_id = _create_job(db_session)
    model = tf.keras.Sequential([tf.keras.layers.Input(shape=(2,)), tf.keras.layers.Dense(1)])
    opt = tf.keras.optimizers.SGD(learning_rate=0.1)
    model.compile(optimizer=opt, loss="mse")

    with patch("app.services.training_service.make_session", side_effect=lambda: _session_scope(db_session)):
        callbacks = _build_training_callbacks(
            job_id,
            hyperparams={
                "reduce_lr_on_plateau": True,
                "reduce_lr_monitor": "val_loss",
                "reduce_lr_factor": 0.5,
                "reduce_lr_patience": 1,
                "reduce_lr_min_lr": 1e-6,
            },
            has_validation=True,
        )

    for cb in callbacks:
        cb.set_model(model)
        cb.on_train_begin()

    # Epoch 0 sets baseline best val_loss = 1.0 (lr=0.1);
    # Epoch 1 plateaus with patience=1 -> decays to 0.05;
    # Epoch 2 plateaus again -> decays to 0.025.
    for epoch, val_loss in [(0, 1.0), (1, 1.0), (2, 1.0)]:
        logs = {"loss": 1.0, "val_loss": val_loss}
        for cb in callbacks:
            cb.on_epoch_end(epoch, logs=logs)

    lr_rows = db_session.exec(
        select(TrainingMetric)
        .where(TrainingMetric.job_id == job_id, TrainingMetric.metric_name == "lr")
        .order_by(TrainingMetric.epoch)
    ).all()
    assert len(lr_rows) == 3
    assert np.isclose(lr_rows[0].metric_value, 0.1, atol=1e-6)
    assert np.isclose(lr_rows[1].metric_value, 0.05, atol=1e-6)
    assert np.isclose(lr_rows[2].metric_value, 0.025, atol=1e-6)


def test_lr_scheduler_emits_versioned_training_event(monkeypatch):
    """ReduceLROnPlateauCallback includes version and timestamp via training_event."""
    emit_mock = MagicMock()
    monkeypatch.setattr("app.callbacks.lr_schedulers.schedule_room_emit", emit_mock)

    model = tf.keras.Sequential([tf.keras.layers.Input(shape=(2,)), tf.keras.layers.Dense(1)])
    opt = tf.keras.optimizers.Adam(learning_rate=0.01)
    model.compile(optimizer=opt, loss="mse")

    cb = ReduceLROnPlateauCallback(
        job_id="job-lr",
        sio_instance=MagicMock(),
        loop=MagicMock(),
        monitor="loss",
    )
    cb.set_model(model)
    cb.on_train_begin()
    opt.learning_rate.assign(0.005)
    cb.on_epoch_end(0, logs={"loss": 1.0})

    payload = emit_mock.call_args[0][3]
    assert payload["version"] == 1
    assert payload["type"] == "learning_rate_reduced"
    assert isinstance(payload["timestamp"], str)


def test_cancel_training_job_emits_complete_status_envelope(client, db_session: Session):
    """DELETE /model/training-job/{id} emits phase/epoch/batch/steps=None in versioned status event."""
    job_id = _create_job(db_session)
    with patch("app.socketio_instance.sio.emit", new_callable=AsyncMock) as mock_emit:
        resp = client.delete(f"/api/v1/model/training-job/{job_id}")

    assert resp.status_code == 204
    mock_emit.assert_awaited_once()
    payload = mock_emit.call_args.args[1]
    assert payload["version"] == 1
    assert payload["type"] == "status"
    assert payload["status"] == "cancelled"
    assert payload["phase"] is None
    assert payload["epoch"] is None
    assert payload["batch"] is None
    assert payload["steps"] is None
