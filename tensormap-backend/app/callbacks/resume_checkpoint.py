"""Per-epoch checkpoints that let an interrupted training job resume.

Training runs in an in-process worker thread, so a crash, a restart or a user
cancellation would otherwise discard every completed epoch: the only model
artifact is written when ``fit`` returns. This callback saves the newest
completed epoch under ``exports/{job_id}/checkpoints/`` so a failed or
cancelled job can continue from it instead of starting over.
"""

import contextlib
import os
import re
import shutil
from pathlib import Path

import tensorflow as tf

from app.services.model_export import EXPORTS_BASE
from app.shared.logging_config import get_logger

logger = get_logger(__name__)

CHECKPOINT_DIRECTORY = "checkpoints"
_CHECKPOINT_PATTERN = re.compile(r"^epoch-(\d+)\.keras$")


def checkpoint_directory(job_id: str, export_base: Path | None = None) -> Path:
    """Return the directory that holds ``job_id``'s per-epoch checkpoints."""
    base_dir = (export_base if export_base is not None else EXPORTS_BASE).resolve()
    job_dir = (base_dir / job_id).resolve()
    if job_dir == base_dir or base_dir not in job_dir.parents:
        raise ValueError(f"Invalid job_id for checkpoint directory: {job_id!r}")
    return job_dir / CHECKPOINT_DIRECTORY


def latest_checkpoint(job_id: str, export_base: Path | None = None) -> tuple[Path, int] | None:
    """Return the newest checkpoint path and its completed-epoch number, if any."""
    directory = checkpoint_directory(job_id, export_base)
    if not directory.is_dir() or directory.is_symlink():
        return None

    newest: tuple[Path, int] | None = None
    for path in directory.glob("epoch-*.keras"):
        if path.is_symlink() or not path.is_file():
            continue
        match = _CHECKPOINT_PATTERN.match(path.name)
        if match is None:
            continue
        epoch = int(match.group(1))
        if newest is None or epoch > newest[1]:
            newest = (path, epoch)
    return newest


def clear_checkpoints(job_id: str, export_base: Path | None = None) -> None:
    """Remove every checkpoint for ``job_id``. Safe when none exist."""
    directory = checkpoint_directory(job_id, export_base)
    if directory.is_symlink():
        return
    with contextlib.suppress(OSError):
        shutil.rmtree(directory)


class LatestCheckpointCallback(tf.keras.callbacks.Callback):
    """Save the model after each epoch, keeping only the newest checkpoint.

    Saving is best-effort: a failed write is logged and training continues, so a
    storage problem can degrade resume support but must not fail a healthy run.
    """

    def __init__(self, job_id: str, export_base: Path | None = None) -> None:
        super().__init__()
        self.job_id = job_id
        self.export_base = export_base
        self.saved_epoch: int | None = None

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        """Persist the epoch that just completed, replacing the previous checkpoint."""
        completed_epoch = epoch + 1
        directory = checkpoint_directory(self.job_id, self.export_base)
        target = directory / f"epoch-{completed_epoch:04d}.keras"
        temporary = directory / f".epoch-{completed_epoch:04d}.tmp.keras"

        try:
            directory.mkdir(parents=True, exist_ok=True)
            self.model.save(temporary)
            os.replace(temporary, target)
        except Exception:  # noqa: BLE001 - checkpointing must never abort training
            logger.exception("Could not save checkpoint for job %s at epoch %d", self.job_id, completed_epoch)
            with contextlib.suppress(OSError):
                temporary.unlink()
            return

        self.saved_epoch = completed_epoch
        for stale in directory.glob("epoch-*.keras"):
            if stale != target:
                with contextlib.suppress(OSError):
                    stale.unlink()
        logger.info("Saved checkpoint epoch %d for job %s", completed_epoch, self.job_id)
