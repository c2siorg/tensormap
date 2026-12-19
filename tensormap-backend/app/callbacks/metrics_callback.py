"""Keras callback that persists per-epoch metrics and streams them to a job room.

Replaces the old ``CustomProgressBar`` text emissions: instead of broadcasting
formatted strings to every client, it writes structured metrics to the
``training_metric`` table and emits them to the Socket.IO room for this job only.
"""

import asyncio
import contextlib
import math
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import tensorflow as tf
from sqlalchemy import update
from sqlalchemy.exc import IntegrityError

from app.models.training_job import TrainingJob, TrainingStatus
from app.models.training_metric import TrainingMetric
from app.shared.constants import SOCKETIO_DL_NAMESPACE, SOCKETIO_LISTENER
from app.shared.logging_config import get_logger
from app.shared.training_events import training_event

logger = get_logger(__name__)


def _utcnow() -> datetime:
    return datetime.now(UTC)


def schedule_room_emit(sio_instance, loop, job_id: str, data: dict) -> None:
    """Thread-safely emit ``data`` to a job's Socket.IO room from a worker thread.

    Shared by the per-epoch metrics emit and the terminal status emit (and the
    failure path in ``model_run``). A dropped event must never crash training.
    """
    if sio_instance is None or loop is None or not loop.is_running():
        logger.warning("No Socket.IO instance or running event loop for room emit (job %s)", job_id)
        return
    future = asyncio.run_coroutine_threadsafe(
        sio_instance.emit(SOCKETIO_LISTENER, data, room=job_id, namespace=SOCKETIO_DL_NAMESPACE),
        loop,
    )
    try:
        future.result(timeout=5)
    except Exception:  # noqa: BLE001 - a dropped progress event must not kill training
        logger.warning("Failed to emit to room for job %s", job_id)


def save_model_artifact(model, job_id: str, export_base: Path | None = None) -> Path:
    """Atomically save ``model`` to ``exports/{job_id}/model.keras``.

    Writes to a temporary ``.keras`` file inside the job's export directory and
    promotes it via ``os.replace`` so concurrent readers never observe a
    partially written archive. Cleans up the temporary file and re-raises on error.
    """
    from app.services.model_export import EXPORTS_BASE

    export_dir = (export_base if export_base is not None else EXPORTS_BASE) / job_id
    export_dir.mkdir(parents=True, exist_ok=True)
    final_path = export_dir / "model.keras"
    fd, tmp_name = tempfile.mkstemp(prefix=".model.", suffix=".tmp.keras", dir=export_dir)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        model.save(tmp_path)
        os.replace(tmp_path, final_path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise
    logger.info("Saved model.keras for job %s", job_id)
    return final_path


def _remove_partial_artifact(job_id: str, export_base: Path | None = None) -> None:
    """Remove any leftover ``model.keras`` for a non-completed job."""
    from app.services.model_export import EXPORTS_BASE

    export_dir = (export_base if export_base is not None else EXPORTS_BASE) / job_id
    partial_model_path = export_dir / "model.keras"
    if partial_model_path.exists():
        with contextlib.suppress(OSError):
            partial_model_path.unlink()


class MetricsCallback(tf.keras.callbacks.Callback):
    """Persist structured metrics to the DB per epoch and emit them to a room.

    Args:
        job_id: The training job these metrics belong to.
        session_factory: Zero-arg callable returning a fresh DB ``Session``
            (callbacks run in a worker thread, so they own their sessions).
        sio_instance: The Socket.IO server used to emit progress.
        loop: The main event loop, for thread-safe coroutine scheduling.
        defer_completion: When True, ``on_train_end`` skips saving ``model.keras``
            and marking the job COMPLETED so the caller (``model_run``) can finish
            post-fit evaluation and atomic artifact persistence first.
    """

    def __init__(
        self,
        job_id,
        session_factory,
        sio_instance,
        loop,
        defer_completion: bool = False,
    ) -> None:
        super().__init__()
        self.job_id = job_id
        self.session_factory = session_factory
        self.sio = sio_instance
        self.loop = loop
        self.defer_completion = defer_completion
        self.terminal_status_emitted = False
        self.start_time = None
        self.current_batch = 0
        self.current_steps = 0
        self.validation_batch = 0
        self.validation_steps = 0

    def on_epoch_begin(self, epoch: int, logs: dict = None) -> None:
        """Reset per-epoch counters before training batches begin."""
        self.current_batch = 0
        self.current_steps = 0
        self.validation_batch = 0
        self.validation_steps = 0

    def on_train_begin(self, logs: dict = None) -> None:
        """Mark the job RUNNING and record the start time."""
        self.start_time = _utcnow()
        self.terminal_status_emitted = False
        with self.session_factory() as session:
            job = session.get(TrainingJob, self.job_id)
            if job is not None:
                if job.status in (TrainingStatus.CANCELLED, TrainingStatus.FAILED):
                    logger.info("Job %s is already %s at train begin; halting", self.job_id, job.status.value)
                    if self.model is not None:
                        self.model.stop_training = True
                    return
                job.status = TrainingStatus.RUNNING
                # Keep the original start time when a job is resumed so charts
                # report total run time rather than only the resumed segment.
                if job.started_at is None:
                    job.started_at = self.start_time
                session.add(job)
                session.commit()

    def on_train_batch_end(self, batch: int, logs: dict = None) -> None:
        """Track the current training batch and step."""
        self.current_batch += 1
        self.current_steps += 1

    def on_test_batch_end(self, batch: int, logs: dict = None) -> None:
        """Track validation batches independently of training progress."""
        self.validation_batch += 1
        self.validation_steps += 1

    def on_epoch_end(self, epoch: int, logs: dict = None) -> None:
        """Persist this epoch's metrics and emit them to the job's room."""
        logs = logs or {}
        payload = {
            "epoch": epoch + 1,
            "loss": _as_float(logs.get("loss")),
            "accuracy": _as_float(logs.get("accuracy", logs.get("acc"))),
            "val_loss": _as_float(logs.get("val_loss")) if "val_loss" in logs else None,
            "val_accuracy": (
                _as_float(logs.get("val_accuracy", logs.get("val_acc")))
                if ("val_accuracy" in logs or "val_acc" in logs)
                else None
            ),
        }

        # Normalize and dynamically record all other metrics present in logs (e.g. mae, mse, lr, precision)
        handled_keys = {"epoch", "loss", "val_loss", "acc", "val_acc", "accuracy", "val_accuracy"}
        for k, v in logs.items():
            if isinstance(k, str) and k.strip() and k not in handled_keys:
                payload[k] = _as_float(v)

        # Ensure learning rate is captured if present on optimizer
        if "lr" not in payload and self.model is not None:
            with contextlib.suppress(Exception):
                if hasattr(self.model, "optimizer"):
                    opt = self.model.optimizer
                    lr_val = getattr(opt, "learning_rate", getattr(opt, "lr", None))
                    if lr_val is not None:
                        import numpy as np

                        val = float(lr_val.numpy()) if hasattr(lr_val, "numpy") else float(np.array(lr_val))
                        if math.isfinite(val):
                            payload["lr"] = val

        # 1. Persist each present metric as its own row. If the job row is gone (its model or
        # project was deleted), there is nothing to attach the metrics to: stop training.
        with self.session_factory() as session:
            if session.get(TrainingJob, self.job_id) is None:
                self._stop_for_deleted_job()
                return
            for name, value in payload.items():
                if name != "epoch" and value is not None:
                    session.add(
                        TrainingMetric(
                            job_id=self.job_id,
                            epoch=epoch + 1,
                            metric_name=name,
                            metric_value=value,
                        )
                    )
            try:
                session.commit()
            except IntegrityError:
                # The job was deleted between the check above and the insert.
                session.rollback()
                self._stop_for_deleted_job()
                return

        # 2. Emit training metrics to this job's room only.
        self._emit(
            training_event(
                self.job_id,
                "metrics",
                phase="train",
                batch=self.current_batch,
                steps=self.current_steps,
                validation_batch=self.validation_batch,
                validation_steps=self.validation_steps,
                **payload,
            )
        )

    def _stop_for_deleted_job(self) -> None:
        """Halt ``fit`` cleanly because this job's row no longer exists."""
        logger.info("Job %s no longer exists (model or project deleted); stopping training", self.job_id)
        if self.model is not None:
            self.model.stop_training = True

    def _emit_terminal_status(self, status_value: str) -> None:
        """Emit a terminal status event once for this job."""
        self._emit(
            training_event(
                self.job_id,
                "status",
                status=status_value,
                phase=None,
                epoch=None,
                batch=self.current_batch,
                steps=self.current_steps,
            )
        )
        self.terminal_status_emitted = True

    def _handle_non_completed_exit(self) -> bool:
        """Clean up artifacts and emit status if the job is already CANCELLED or FAILED.

        Returns True when no further completion work should run (job missing,
        cancelled, or failed).
        """
        with self.session_factory() as session:
            job = session.get(TrainingJob, self.job_id)
            if job is None:
                return True
            if job.status in (TrainingStatus.CANCELLED, TrainingStatus.FAILED):
                _remove_partial_artifact(self.job_id)
                logger.info(
                    "Skipped saving model.keras for non-completed job %s (status=%s)",
                    self.job_id,
                    job.status.value,
                )
                if not self.terminal_status_emitted:
                    self._emit_terminal_status(job.status.value)
                return True
        return False

    def finalize_training(self, model=None) -> bool:
        """Save ``model.keras`` atomically, then mark the job COMPLETED and emit status.

        Returns True if the job transitioned to COMPLETED, False otherwise.
        """
        if self.terminal_status_emitted or self._handle_non_completed_exit():
            return False

        target_model = model if model is not None else self.model
        if target_model is not None:
            save_model_artifact(target_model, self.job_id)

        try:
            with self.session_factory() as session:
                result = session.execute(
                    update(TrainingJob)
                    .where(TrainingJob.id == self.job_id, TrainingJob.status == TrainingStatus.RUNNING)
                    .values(status=TrainingStatus.COMPLETED, completed_at=_utcnow())
                )
                session.commit()
                if result.rowcount == 1:
                    self._emit_terminal_status(TrainingStatus.COMPLETED.value)
                    return True

                # Concurrent cancellation or failure happened while saving model.keras.
                job = session.get(TrainingJob, self.job_id)
                if job is not None and job.status in (TrainingStatus.CANCELLED, TrainingStatus.FAILED):
                    _remove_partial_artifact(self.job_id)
                    if not self.terminal_status_emitted:
                        self._emit_terminal_status(job.status.value)
        except Exception:
            with contextlib.suppress(Exception):
                session.rollback()
            _remove_partial_artifact(self.job_id)
            raise
        return False

    def on_train_end(self, logs: dict = None) -> None:
        """Handle the end of ``model.fit()``.

        Cancellation sets ``model.stop_training`` and still calls ``on_train_end``;
        when ``defer_completion`` is False this also saves ``model.keras`` and
        marks the job COMPLETED. When ``defer_completion`` is True (``model_run``),
        only non-completed exits are finalized here so post-fit evaluation and
        atomic artifact saving finish before COMPLETED is committed and emitted.
        """
        if self.defer_completion:
            self._handle_non_completed_exit()
            return
        self.finalize_training(self.model)

    def _emit(self, data: dict) -> None:
        """Schedule a thread-safe emit to the job room on the main loop."""
        schedule_room_emit(self.sio, self.loop, self.job_id, data)


def _as_float(value) -> float | None:
    """Coerce a Keras log value to float, or None if it is missing or non-finite."""
    if value is None:
        return None
    try:
        val = float(value)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    except (TypeError, ValueError):
        return None
