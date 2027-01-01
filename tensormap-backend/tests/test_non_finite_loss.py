"""Tests for failing a training run whose loss becomes NaN or infinite."""

import uuid
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import tensorflow as tf

from app.callbacks.metrics_callback import MetricsCallback
from app.callbacks.non_finite_loss import NonFiniteLossCallback, NonFiniteLossError
from app.models.training_job import TrainingJob, TrainingStatus
from app.services.model_run import _run, model_run
from app.shared.enums import ProblemType


@pytest.mark.parametrize("loss", [1.5, None, "n/a"])
def test_finite_or_missing_loss_does_not_raise(loss):
    cb = NonFiniteLossCallback()
    cb.on_epoch_begin(0)
    cb.on_train_batch_end(0, logs={"loss": loss})


@pytest.mark.parametrize(("loss", "kind"), [(float("nan"), "NaN"), (float("inf"), "infinite")])
def test_non_finite_loss_raises_with_epoch_and_hint(loss, kind):
    cb = NonFiniteLossCallback()
    cb.on_epoch_begin(2)
    with pytest.raises(NonFiniteLossError, match=f"epoch 3: the loss became {kind}") as exc:
        cb.on_train_batch_end(0, logs={"loss": loss})
    assert "lower learning rate" in str(exc.value)


def test_run_adds_the_guard_for_job_runs():
    cfg = MagicMock()
    cfg.model_type = ProblemType.REGRESSION
    cfg.target_field = "y"
    cfg.file_id = uuid.uuid4()
    cfg.training_split = 80
    cfg.optimizer = "sgd"
    cfg.metric = "mse"
    cfg.epochs = 1
    cfg.batch_size = 16
    cfg.loss = "mean_squared_error"
    job = MagicMock()
    job.hyperparams = {}
    db = MagicMock()
    db.exec.return_value.first.return_value = cfg
    db.get.return_value = job

    mock_model = MagicMock()
    mock_model.stop_training = False
    with (
        patch("app.services.model_run._build_training_callbacks", return_value=[]),
        patch("app.services.model_run._helper_generate_file_location", return_value="/fake/data.csv"),
        patch("app.services.model_run.read_csv_cached", return_value=MagicMock()),
        patch(
            "app.services.model_run._prepare_training_data",
            return_value=(MagicMock(), MagicMock(), MagicMock(), MagicMock()),
        ),
        patch("builtins.open", MagicMock()),
        patch("app.services.model_run.tf.keras.models.model_from_json", return_value=mock_model),
        patch("app.services.model_run._emits_logits", return_value=False),
        patch("app.services.model_run.LatestCheckpointCallback"),
    ):
        _run("diverging_model", db, job_id="job-1")

    callbacks = mock_model.fit.call_args.kwargs["callbacks"]
    assert any(isinstance(cb, NonFiniteLossCallback) for cb in callbacks)


@pytest.mark.slow
def test_diverging_run_is_failed_and_saves_no_model(training_session_factory, tmp_path):
    """Targets that overflow float32 make the loss infinite; the job must end FAILED without model.keras."""
    with training_session_factory() as session:
        job = TrainingJob(model_id=1, status=TrainingStatus.PENDING)
        session.add(job)
        session.commit()
        session.refresh(job)
        job_id = job.id

    rng = np.random.default_rng(3)
    x = rng.uniform(1, 2, size=(200, 2)).astype("float32")
    y = np.full(200, 1e30, dtype="float32")
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input((2,)),
            tf.keras.layers.Dense(8, activation="relu"),
            tf.keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer="sgd", loss="mean_squared_error")
    callbacks = [MetricsCallback(job_id, training_session_factory, MagicMock(), loop=None), NonFiniteLossCallback()]

    def fake_run(*args, **kwargs):
        model.fit(x, y, epochs=5, batch_size=16, verbose=0, callbacks=callbacks)

    with (
        patch("app.services.model_run._run", side_effect=fake_run),
        patch("app.services.model_export.EXPORTS_BASE", tmp_path),
        pytest.raises(NonFiniteLossError),
    ):
        model_run("diverging_model", MagicMock(), job_id=job_id)

    with training_session_factory() as session:
        job = session.get(TrainingJob, job_id)
        assert job.status == TrainingStatus.FAILED
        assert "the loss became" in job.error_message
    assert not (tmp_path / job_id / "model.keras").exists()
