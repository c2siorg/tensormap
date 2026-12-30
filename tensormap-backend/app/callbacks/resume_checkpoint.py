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
import tempfile
from pathlib import Path

import tensorflow as tf

from app.models.training_job import TrainingJob
from app.services.model_export import EXPORTS_BASE
from app.shared.logging_config import get_logger

logger = get_logger(__name__)

CHECKPOINT_DIRECTORY = "checkpoints"
_CHECKPOINT_PATTERN = re.compile(r"^epoch-(\d+)\.keras$")


def checkpoint_directory(job_id: str, export_base: Path | None = None) -> Path:
    """Return the directory that holds ``job_id``'s per-epoch checkpoints."""
    base_dir = (export_base if export_base is not None else EXPORTS_BASE).resolve()
    if not job_id or job_id in (".", "..") or Path(job_id).name != job_id:
        raise ValueError(f"Invalid job_id for checkpoint directory: {job_id!r}")
    job_dir = base_dir / job_id
    directory = job_dir / CHECKPOINT_DIRECTORY
    if job_dir.is_symlink() or directory.is_symlink() or directory.resolve().parent != job_dir:
        raise OSError("Unsafe checkpoint directory")
    return directory


def latest_checkpoint(job_id: str, export_base: Path | None = None) -> tuple[Path, int] | None:
    """Return the newest checkpoint path and its completed-epoch number, if any."""
    try:
        directory = checkpoint_directory(job_id, export_base)
    except OSError:
        return None
    if not directory.is_dir():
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
    with contextlib.suppress(OSError):
        shutil.rmtree(checkpoint_directory(job_id, export_base))


class LatestCheckpointCallback(tf.keras.callbacks.Callback):
    """Save the model after each epoch, keeping only the newest checkpoint.

    ``fit`` also calls ``on_epoch_end`` for an epoch that a stop request cut short.
    Such an epoch is not saved, so a resumed job trains it again in full.

    Saving is best-effort: a failed write is logged and training continues, so a
    storage problem can degrade resume support but must not fail a healthy run.
    """

    def __init__(self, job_id: str, export_base: Path | None = None, session_factory=None) -> None:
        super().__init__()
        self.job_id = job_id
        self.export_base = export_base
        # When given, checkpoints are skipped once the job row is gone so a deleted
        # model or project does not get its ``exports/{job_id}/`` directory recreated.
        self.session_factory = session_factory
        self.saved_epoch: int | None = None
        self.epoch_interrupted = False

    def on_train_batch_end(self, batch: int, logs: dict | None = None) -> None:
        """Record whether a stop request ends this epoch before its final batch."""
        self.epoch_interrupted = self.model.stop_training and batch + 1 != self.params["steps"]

    def _job_deleted(self) -> bool:
        """Return True when a session factory was given and the job row no longer exists."""
        if self.session_factory is None:
            return False
        try:
            with self.session_factory() as session:
                return session.get(TrainingJob, self.job_id) is None
        except Exception:  # noqa: BLE001 - a failed lookup must never abort training
            logger.exception("Could not check whether job %s still exists", self.job_id)
            return False

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        """Persist the epoch that just completed, replacing the previous checkpoint."""
        if self.epoch_interrupted:
            logger.info("Epoch %d of job %s was interrupted; checkpoint not updated", epoch + 1, self.job_id)
            return

        if self._job_deleted():
            logger.info("Job %s no longer exists; checkpoint not saved", self.job_id)
            return

        completed_epoch = epoch + 1
        try:
            directory = checkpoint_directory(self.job_id, self.export_base)
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / f"epoch-{completed_epoch:04d}.keras"
            with tempfile.TemporaryDirectory(dir=directory) as staging:
                temporary = Path(staging) / target.name
                self.model.save(temporary)
                os.replace(temporary, target)
        except Exception:  # noqa: BLE001 - checkpointing must never abort training
            logger.exception("Could not save checkpoint for job %s at epoch %d", self.job_id, completed_epoch)
            return

        self.saved_epoch = completed_epoch
        for stale in directory.glob("epoch-*.keras"):
            if stale != target:
                with contextlib.suppress(OSError):
                    stale.unlink()
        logger.info("Saved checkpoint epoch %d for job %s", completed_epoch, self.job_id)
