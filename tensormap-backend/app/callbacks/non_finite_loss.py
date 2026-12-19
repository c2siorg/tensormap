"""Keras callback that fails a run as soon as the training loss stops being finite.

Keras keeps training after the loss becomes NaN or inf, so a diverged run used to
finish as COMPLETED with NaN weights. Raising here makes ``model_run`` mark the job
FAILED with this message, and ``MetricsCallback.on_train_end`` never saves the model.
"""

import math

import tensorflow as tf


class NonFiniteLossError(Exception):
    """Raised when the training loss becomes NaN or infinite."""


class NonFiniteLossCallback(tf.keras.callbacks.Callback):
    """Stop training with ``NonFiniteLossError`` when the batch loss is NaN or inf."""

    def __init__(self) -> None:
        super().__init__()
        self.epoch = 0

    def on_epoch_begin(self, epoch: int, logs: dict = None) -> None:
        """Remember the current epoch for the error message."""
        self.epoch = epoch

    def on_train_batch_end(self, batch: int, logs: dict = None) -> None:
        """Raise if the loss reported for this batch is not finite."""
        loss = (logs or {}).get("loss")
        if loss is None:
            return
        try:
            value = float(loss)
        except (TypeError, ValueError):
            return
        if not math.isfinite(value):
            kind = "NaN" if math.isnan(value) else "infinite"
            raise NonFiniteLossError(
                f"Training stopped at epoch {self.epoch + 1}: the loss became {kind}. "
                "Try a lower learning rate or scale the input data."
            )
