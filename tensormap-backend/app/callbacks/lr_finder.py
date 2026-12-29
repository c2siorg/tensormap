"""Learning Rate Finder callback based on Leslie Smith's LR range test."""

import math
import threading
import time
from typing import Any

import numpy as np
import tensorflow as tf

from app.shared.logging_config import get_logger

logger = get_logger(__name__)


def _extract_lr(optimizer: Any) -> float:
    """Extract numeric learning rate from Keras 2 / Keras 3 optimizer."""
    lr = getattr(optimizer, "learning_rate", getattr(optimizer, "lr", None))
    if hasattr(lr, "numpy"):
        return float(lr.numpy())
    if hasattr(lr, "value"):
        val = lr.value()
        if hasattr(val, "numpy"):
            return float(val.numpy())
    return float(lr)


def _set_lr(optimizer: Any, value: float) -> None:
    """Set numeric learning rate on Keras 2 / Keras 3 optimizer."""
    lr = getattr(optimizer, "learning_rate", getattr(optimizer, "lr", None))
    if hasattr(lr, "assign"):
        lr.assign(value)
        return
    if hasattr(optimizer, "learning_rate"):
        try:
            optimizer.learning_rate = value
            return
        except (AttributeError, TypeError):
            tf.keras.backend.set_value(optimizer.learning_rate, value)
            return
    raise RuntimeError(f"Cannot assign learning rate on optimizer of type {type(optimizer).__name__}")


class LRFinderCallback(tf.keras.callbacks.Callback):
    """Exponentially sweeps learning rate across batches and records smoothed loss.

    Restores original weights and learning rate when completed.
    """

    def __init__(
        self,
        start_lr: float = 1e-6,
        end_lr: float = 1.0,
        num_batches: int = 50,
        beta: float = 0.98,
        stop_factor: float = 4.0,
        timeout_seconds: float | None = None,
        cancel_event: threading.Event | None = None,
        batch_size: int | None = None,
        num_samples: int | None = None,
    ) -> None:
        super().__init__()
        self.start_lr = float(start_lr)
        self.end_lr = float(end_lr)
        self.num_batches = max(10, int(num_batches))
        self.beta = float(beta)
        self.stop_factor = float(stop_factor)
        self.timeout_seconds = timeout_seconds
        self._cancel_event = cancel_event
        self._deadline: float | None = None
        self.batch_size = int(batch_size) if batch_size is not None else None
        self.num_samples = int(num_samples) if num_samples is not None else None

        self.lr_multiplier = (self.end_lr / self.start_lr) ** (1.0 / max(1, self.num_batches - 1))

        self.history: list[dict[str, float]] = []
        self.best_loss = float("inf")
        self.avg_loss = 0.0
        self.batch_count = 0
        self.diverged = False
        self.timed_out = False
        self._epoch_weighted_loss_sum = 0.0
        self._epoch_example_count = 0
        self._initial_weights: list[np.ndarray] | None = None
        self._initial_lr: float | None = None

    def _batch_example_count(self, batch: int, logs: dict[str, Any]) -> int:
        if self.num_samples is not None and self.batch_size is not None and self.batch_size > 0:
            remaining = max(0, self.num_samples - batch * self.batch_size)
            if remaining > 0:
                return min(self.batch_size, remaining)
        size = logs.get("size")
        if isinstance(size, (int, float)) and size > 0:
            return int(size)
        return 1

    def on_train_begin(self, logs: dict[str, Any] | None = None) -> None:
        self.history = []
        self.best_loss = float("inf")
        self.avg_loss = 0.0
        self.batch_count = 0
        self.diverged = False
        self.timed_out = False
        self._epoch_weighted_loss_sum = 0.0
        self._epoch_example_count = 0
        self._deadline = time.monotonic() + self.timeout_seconds if self.timeout_seconds is not None else None

        self._initial_weights = [w.copy() for w in self.model.get_weights()]

        optimizer = self.model.optimizer
        if hasattr(optimizer, "learning_rate") or hasattr(optimizer, "lr"):
            self._initial_lr = _extract_lr(optimizer)
            _set_lr(optimizer, self.start_lr)

    def on_epoch_begin(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        self._epoch_weighted_loss_sum = 0.0
        self._epoch_example_count = 0

    def on_train_batch_end(self, batch: int, logs: dict[str, Any] | None = None) -> None:
        if (self._cancel_event is not None and self._cancel_event.is_set()) or (
            self._deadline is not None and time.monotonic() >= self._deadline
        ):
            self.model.stop_training = True
            self.timed_out = True
            logger.warning("LR finder stopped cooperatively at batch %d due to timeout/cancellation", self.batch_count)
            return

        logs = logs or {}
        running_mean = logs.get("loss")
        if running_mean is None or not math.isfinite(running_mean):
            self.model.stop_training = True
            self.diverged = True
            return

        running_mean = float(running_mean)
        batch_examples = self._batch_example_count(batch, logs)
        # Keras weights its running epoch loss by cumulative example count, so track
        # example counts to recover the exact per-batch loss even on a short final batch.
        if batch == 0 or self._epoch_example_count == 0:
            loss = running_mean
            self._epoch_example_count = batch_examples
            self._epoch_weighted_loss_sum = running_mean * batch_examples
        else:
            new_count = self._epoch_example_count + batch_examples
            new_sum = running_mean * new_count
            loss = (new_sum - self._epoch_weighted_loss_sum) / batch_examples
            self._epoch_weighted_loss_sum = new_sum
            self._epoch_example_count = new_count

        self.batch_count += 1

        self.avg_loss = self.beta * self.avg_loss + (1 - self.beta) * loss
        smooth_loss = self.avg_loss / (1 - self.beta**self.batch_count)

        optimizer = self.model.optimizer
        current_lr = _extract_lr(optimizer)

        diverged_positive = self.best_loss > 0 and smooth_loss > self.stop_factor * self.best_loss
        diverged_non_positive = (
            self.best_loss <= 0 and smooth_loss > self.best_loss + abs(self.best_loss) * (self.stop_factor - 1.0) + 1e-6
        )
        if self.batch_count > 1 and (diverged_positive or diverged_non_positive):
            self.model.stop_training = True
            self.diverged = True
            logger.info("LR finder stopping early at batch %d: loss diverged", self.batch_count)
            return

        if smooth_loss < self.best_loss:
            self.best_loss = smooth_loss

        self.history.append({"learning_rate": current_lr, "loss": smooth_loss})

        if self.batch_count >= self.num_batches:
            self.model.stop_training = True
            return

        next_lr = current_lr * self.lr_multiplier
        _set_lr(optimizer, next_lr)

    def on_train_end(self, logs: dict[str, Any] | None = None) -> None:
        if self._initial_weights is not None:
            self.model.set_weights(self._initial_weights)
        if self._initial_lr is not None and (
            hasattr(self.model.optimizer, "learning_rate") or hasattr(self.model.optimizer, "lr")
        ):
            _set_lr(self.model.optimizer, self._initial_lr)

    def get_results(self) -> dict[str, Any]:
        """Compute optimal suggested learning rate and summary metrics."""
        if not self.history:
            return {
                "history": [],
                "suggested_lr": None,
                "min_loss": None,
                "diverged": self.diverged,
                "timed_out": self.timed_out,
                "num_batches_completed": 0,
            }

        lrs = [pt["learning_rate"] for pt in self.history]
        losses = [pt["loss"] for pt in self.history]
        min_loss = float(min(losses))

        suggested_lr: float | None = None
        if len(self.history) >= 4:
            log_lrs = np.log10(lrs)
            gradients = np.gradient(losses, log_lrs)
            min_loss_idx = int(np.argmin(losses))
            if min_loss_idx >= 1:
                steepest_idx = int(np.argmin(gradients[: min_loss_idx + 1]))
                suggested_lr = float(lrs[steepest_idx])

        return {
            "history": self.history,
            "suggested_lr": suggested_lr,
            "min_loss": min_loss,
            "diverged": self.diverged,
            "timed_out": self.timed_out,
            "num_batches_completed": self.batch_count,
        }
