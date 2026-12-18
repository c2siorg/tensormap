"""Model export service for SavedModel, TFLite, and ONNX formats.

Exports are generated lazily on first request and cached in exports/{job_id}/.
Background cleanup task removes exports older than retention_days.

The same directory also holds ``model.keras``, the trained model written when a
job completes. It is the source every export, analysis and evaluation is built
from and cannot be regenerated, so retention cleanup never removes it; only
deleting the model or project does.
"""

import os
import re
import shutil
import tempfile
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sqlmodel import Session, select

from app.models.training_job import TrainingJob, TrainingStatus
from app.shared.logging_config import get_logger

logger = get_logger(__name__)

EXPORTS_BASE = Path("./exports")

# Files in exports/{job_id}/ that are training output rather than cached exports.
# Retention cleanup keeps them; delete_job_exports() still removes them when the
# model or project is deleted.
SOURCE_ARTIFACTS = frozenset({"model.keras"})


def _sanitize_filename(name: str) -> str:
    """Sanitize model name to prevent path traversal attacks.

    Removes any path separators and ensures the name is safe for filesystem use.
    Only allows alphanumeric, underscore, hyphen, and dot characters.
    """
    # Remove any path separators
    name = name.replace("/", "_").replace("\\", "_")
    # Remove parent directory references
    name = name.replace("..", "_")
    # Only allow safe characters: alphanumeric, underscore, hyphen, dot
    name = re.sub(r"[^\w\-.]", "_", name)
    # Ensure it doesn't start with a dot (hidden file)
    if name.startswith("."):
        name = "_" + name[1:]
    # Strip leading/trailing dots/underscores and fallback if empty
    name = name.strip("._") or "model"
    # Limit length
    if len(name) > 100:
        name = name[:100]
    return name


def _new_scratch_dir(export_dir: Path) -> Path:
    """Create a private working directory inside a job's export directory.

    SavedModel and TFLite exports both write an intermediate SavedModel, and the
    download endpoint runs each request in a threadpool, so two requests for one
    job can export at the same time. Writing into a shared ``savedmodel/``
    directory made them race on TensorFlow's checkpoint files and one request
    failed with a 500. Each export works in its own directory instead and only
    publishes the finished file with an atomic rename.

    The caller removes the directory in a ``finally`` block. If the process is killed
    mid-export (OOM, SIGKILL) a ``.export-*`` directory is left behind; it is reclaimed
    by the retention task along with the job's other cached exports.
    """
    return Path(tempfile.mkdtemp(prefix=".export-", dir=export_dir))


# Striped locks keyed by output file: concurrent requests for the same export wait for
# the first one and reuse its file instead of generating it again. A fixed pool keeps
# memory bounded no matter how many jobs are exported.
_EXPORT_LOCKS = [threading.Lock() for _ in range(64)]


def _export_lock(output_path: Path) -> threading.Lock:
    return _EXPORT_LOCKS[hash(str(output_path)) % len(_EXPORT_LOCKS)]


class ONNXUnsupportedError(Exception):
    """Raised when ONNX export is not supported for the model architecture."""

    def __init__(self, issues: list[str]):
        self.issues = issues
        super().__init__(f"ONNX export not supported: {'; '.join(issues)}")


def _keras_export_filename(safe_name: str) -> str:
    """Return the cached Keras export filename, avoiding collision with source model.keras."""
    filename = f"{safe_name}.keras"
    if filename in SOURCE_ARTIFACTS:
        return f"{safe_name}-export.keras"
    return filename


def export_keras(job_id: str, model_name: str) -> Path:
    """Exports model to native Keras (.keras) format. Returns .keras path."""
    safe_name = _sanitize_filename(model_name)
    export_dir = EXPORTS_BASE / job_id
    keras_filename = _keras_export_filename(safe_name)
    keras_path = export_dir / keras_filename

    with _export_lock(keras_path):
        if keras_path.exists():
            logger.info(f"Keras export already exists for job {job_id}")
            return keras_path

        source_path = export_dir / "model.keras"
        if not source_path.exists():
            raise FileNotFoundError(f"model.keras not found for job {job_id}")

        scratch_dir = _new_scratch_dir(export_dir)
        try:
            staged_path = scratch_dir / keras_filename
            shutil.copyfile(source_path, staged_path)
            os.replace(staged_path, keras_path)
        finally:
            shutil.rmtree(scratch_dir, ignore_errors=True)
        logger.info(f"Keras model saved to {keras_path}")

    return keras_path


def export_savedmodel(job_id: str, model_name: str) -> Path:
    """Exports model to SavedModel format, zips it, returns zip path.

    Generates on-demand; returns existing zip if already generated.
    """
    # Sanitize model_name to prevent path traversal
    safe_name = _sanitize_filename(model_name)
    export_dir = EXPORTS_BASE / job_id
    zip_path = export_dir / f"{safe_name}.savedmodel.zip"

    with _export_lock(zip_path):
        if zip_path.exists():
            logger.info(f"SavedModel export already exists for job {job_id}")
            return zip_path  # Already generated

        model_path = export_dir / "model.keras"
        if not model_path.exists():
            raise FileNotFoundError(f"model.keras not found for job {job_id}")

        # Lazy import to avoid loading TensorFlow in non-training processes
        import tensorflow as tf

        logger.info(f"Loading model from {model_path}")
        model = tf.keras.models.load_model(model_path)

        scratch_dir = _new_scratch_dir(export_dir)
        try:
            savedmodel_dir = scratch_dir / "savedmodel"
            logger.info(f"Saving SavedModel to {savedmodel_dir}")
            # Keras 3 (bundled with the TensorFlow 2.16.x this project pins) dropped
            # the ``save_format`` argument: ``save_model`` only writes ``.keras``/``.h5``
            # checkpoints, so passing a directory plus ``save_format="tf"`` raised
            #   ValueError: The `save_format` argument is deprecated in Keras 3.
            # and every SavedModel download returned HTTP 500. ``Model.export`` is the
            # supported way to write a SavedModel directory in Keras 3.
            model.export(str(savedmodel_dir))

            # Zip the savedmodel directory
            logger.info(f"Creating zip archive at {zip_path}")
            archive = shutil.make_archive(str(scratch_dir / "archive"), "zip", str(scratch_dir), "savedmodel")
            os.replace(archive, zip_path)
        finally:
            shutil.rmtree(scratch_dir, ignore_errors=True)

    return zip_path


def export_tflite(job_id: str, model_name: str) -> Path:
    """Exports model to TFLite format. Returns .tflite path."""
    # Sanitize model_name to prevent path traversal
    safe_name = _sanitize_filename(model_name)
    export_dir = EXPORTS_BASE / job_id
    tflite_path = export_dir / f"{safe_name}.tflite"

    with _export_lock(tflite_path):
        if tflite_path.exists():
            logger.info(f"TFLite export already exists for job {job_id}")
            return tflite_path

        model_path = export_dir / "model.keras"
        if not model_path.exists():
            raise FileNotFoundError(f"model.keras not found for job {job_id}")

        # Lazy import
        import tensorflow as tf

        logger.info(f"Loading model from {model_path}")
        model = tf.keras.models.load_model(model_path)

        # TF 2.16's TFLiteConverter.from_keras_model() cannot handle Keras 3 models: it calls
        # keras_deps.get_call_context_function(), which is only registered by the legacy Keras 2
        # package (tf_keras), so conversion always dies with
        #   TypeError: 'NoneType' object is not callable
        # Exporting the model to a SavedModel first and converting from that directory uses the
        # supported path and works for single-input and multi-input models alike.
        scratch_dir = _new_scratch_dir(export_dir)
        try:
            savedmodel_dir = scratch_dir / "savedmodel"
            logger.info(f"Exporting SavedModel to {savedmodel_dir} for TFLite conversion")
            model.export(str(savedmodel_dir))

            logger.info("Converting to TFLite")
            converter = tf.lite.TFLiteConverter.from_saved_model(str(savedmodel_dir))
            tflite_model = converter.convert()

            staged_path = scratch_dir / "model.tflite"
            staged_path.write_bytes(tflite_model)
            os.replace(staged_path, tflite_path)
        finally:
            shutil.rmtree(scratch_dir, ignore_errors=True)
        logger.info(f"TFLite model saved to {tflite_path}")

    return tflite_path


def validate_onnx_compatible(model, graph_ir: dict | None) -> list[str]:
    """Pre-flight check for tf2onnx compatibility.

    Returns list of issues (empty = compatible).

    Checks:
    - LSTM/GRU with return_sequences=True: require fixed sequence_length in Input spec
    - Unsupported tf.keras ops (tf.while_loop etc.)

    Returns: list[str] of human-readable issue descriptions
    """
    issues = []

    if graph_ir is None:
        # No graph IR available, skip validation
        return issues

    nodes = graph_ir.get("nodes", [])

    # Check for LSTM/GRU with return_sequences=True and variable-length inputs
    has_lstm_gru = False
    has_variable_input = False

    for node in nodes:
        node_params = node.get("node_params", {})
        layer_type = node_params.get("layer_type", "")

        if layer_type in ("lstm", "gru"):
            has_lstm_gru = True
            return_sequences = node_params.get("return_sequences", False)
            if return_sequences:
                # Check if any Input node has None in shape
                for inp_node in nodes:
                    inp_params = inp_node.get("node_params", {})
                    if inp_params.get("layer_type") == "input":
                        shape = inp_params.get("shape", [])
                        if isinstance(shape, (list, tuple)) and None in shape:
                            has_variable_input = True
                            break

    if has_lstm_gru and has_variable_input:
        issues.append(
            "LSTM/GRU with return_sequences=True requires fixed input "
            "sequence length. Set a fixed shape in your Input layer (e.g., [10, 128] instead of [None, 128])."
        )

    return issues


def export_onnx(job_id: str, model_name: str, graph_ir: dict | None = None) -> Path:
    """Exports model to ONNX format using tf2onnx.

    Args:
        job_id: Training job ID
        model_name: Model name for output filename
        graph_ir: Graph IR JSON for compatibility validation

    Returns:
        Path to generated .onnx file

    Raises:
        ONNXUnsupportedError: If model architecture is not ONNX-compatible
        FileNotFoundError: If model.keras doesn't exist
    """
    # Sanitize model_name to prevent path traversal
    safe_name = _sanitize_filename(model_name)
    export_dir = EXPORTS_BASE / job_id
    onnx_path = export_dir / f"{safe_name}.onnx"

    with _export_lock(onnx_path):
        if onnx_path.exists():
            logger.info(f"ONNX export already exists for job {job_id}")
            return onnx_path

        model_path = export_dir / "model.keras"
        if not model_path.exists():
            raise FileNotFoundError(f"model.keras not found for job {job_id}")

        # Lazy import
        import tensorflow as tf

        logger.info(f"Loading model from {model_path}")
        model = tf.keras.models.load_model(model_path)

        # Pre-flight check
        issues = validate_onnx_compatible(model, graph_ir)
        if issues:
            logger.warning(f"ONNX export unsupported for job {job_id}: {issues}")
            raise ONNXUnsupportedError(issues)

        # Import tf2onnx. On the pinned stack the onnx/tf2onnx toolchain can fail at import
        # time with an exception that is *not* an ImportError - e.g. onnx 1.19 needs
        # ml_dtypes.float4_e2m1fn, which the ml_dtypes 0.3.2 that TensorFlow 2.16 pins does not
        # have, so `import tf2onnx` raises AttributeError. Any such failure must degrade to the
        # documented 400 "onnx_unsupported" response instead of bubbling up as a raw 500.
        try:
            import tf2onnx  # noqa: F401
        except Exception as e:  # noqa: BLE001 - any import-time failure means ONNX is unavailable
            logger.error(f"tf2onnx/onnx toolchain unavailable: {e}")
            raise ONNXUnsupportedError([f"tf2onnx/onnx toolchain unavailable: {e}"]) from e

        logger.info("Converting to ONNX")
        # Build input signature preserving each input's dtype (e.g., int64 token IDs).
        model_inputs = getattr(model, "inputs", None)
        if isinstance(model_inputs, (list, tuple)) and model_inputs:
            if len(model_inputs) > 1:
                spec = tuple(
                    tf.TensorSpec(inp.shape, inp.dtype, name=f"input_{i}") for i, inp in enumerate(model_inputs)
                )
            else:
                spec = (tf.TensorSpec(model_inputs[0].shape, model_inputs[0].dtype, name="input"),)
        else:
            input_shape = model.input_shape
            if isinstance(input_shape, list):
                spec = tuple(tf.TensorSpec(shape, tf.float32, name=f"input_{i}") for i, shape in enumerate(input_shape))
            else:
                spec = (tf.TensorSpec(input_shape, tf.float32, name="input"),)

        onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature=spec)

        # Writing straight to onnx_path let a second request truncate the file while the
        # first was still sending it, and a failed write left a partial file that later
        # requests served as a finished export. Stage it in a private directory and
        # publish it with an atomic rename, like the other formats.
        scratch_dir = _new_scratch_dir(export_dir)
        try:
            staged_path = scratch_dir / "model.onnx"
            staged_path.write_bytes(onnx_model.SerializeToString())
            os.replace(staged_path, onnx_path)
        finally:
            shutil.rmtree(scratch_dir, ignore_errors=True)
        logger.info(f"ONNX model saved to {onnx_path}")

    return onnx_path


def get_export_formats(job_id: str, model_name: str, graph_ir: dict | None = None) -> dict:
    """Returns available export formats with existence status and metadata.

    Returns:
        dict with format info:
        {
            "savedmodel": {
                "available": bool,
                "size_bytes": int | None,
                "expires_at": str | None (ISO format)
            },
            "tflite": {...},
            "onnx": {
                ...,
                "onnx_supported": bool,
                "onnx_issues": list[str] | None
            }
        }
    """
    # Sanitize model_name to prevent path traversal
    safe_name = _sanitize_filename(model_name)
    export_dir = EXPORTS_BASE / job_id
    model_path = export_dir / "model.keras"

    formats = {}

    # Check if model.keras exists
    if not model_path.exists():
        # Training not completed yet
        return {
            "savedmodel": {"available": False, "size_bytes": None, "expires_at": None},
            "tflite": {"available": False, "size_bytes": None, "expires_at": None},
            "onnx": {
                "available": False,
                "size_bytes": None,
                "expires_at": None,
                "onnx_supported": False,
                "onnx_issues": ["Training not completed"],
            },
            "keras": {"available": False, "size_bytes": None, "expires_at": None},
        }

    # SavedModel
    savedmodel_zip = export_dir / f"{safe_name}.savedmodel.zip"
    formats["savedmodel"] = {
        "available": savedmodel_zip.exists(),
        "size_bytes": savedmodel_zip.stat().st_size if savedmodel_zip.exists() else None,
        "expires_at": _get_expiry_date(savedmodel_zip) if savedmodel_zip.exists() else None,
    }

    # TFLite
    tflite_file = export_dir / f"{safe_name}.tflite"
    formats["tflite"] = {
        "available": tflite_file.exists(),
        "size_bytes": tflite_file.stat().st_size if tflite_file.exists() else None,
        "expires_at": _get_expiry_date(tflite_file) if tflite_file.exists() else None,
    }

    # ONNX - check compatibility without loading the model
    # The validate_onnx_compatible function doesn't actually use the model parameter
    onnx_issues = validate_onnx_compatible(None, graph_ir)
    onnx_supported = len(onnx_issues) == 0

    onnx_file = export_dir / f"{safe_name}.onnx"
    formats["onnx"] = {
        "available": onnx_file.exists(),
        "size_bytes": onnx_file.stat().st_size if onnx_file.exists() else None,
        "expires_at": _get_expiry_date(onnx_file) if onnx_file.exists() else None,
        "onnx_supported": onnx_supported,
        "onnx_issues": onnx_issues if not onnx_supported else None,
    }

    # Keras (.keras)
    keras_file = export_dir / _keras_export_filename(safe_name)
    formats["keras"] = {
        "available": keras_file.exists(),
        "size_bytes": keras_file.stat().st_size if keras_file.exists() else None,
        "expires_at": _get_expiry_date(keras_file) if keras_file.exists() else None,
    }

    return formats


def _get_expiry_date(file_path: Path) -> str:
    """Calculate expiry date for an export file using configured retention."""
    import os

    try:
        retention_days = max(1, int(os.getenv("EXPORT_RETENTION_DAYS", "7")))
    except (TypeError, ValueError):
        retention_days = 7
    mtime = datetime.fromtimestamp(file_path.stat().st_mtime, UTC)
    expires_at = mtime + timedelta(days=retention_days)
    return expires_at.isoformat()


def _reclaimable_entries(export_dir: Path) -> list[Path]:
    """Return the entries of a job's export directory that retention may delete.

    Everything except the source artifacts: cached SavedModel/TFLite/ONNX/Keras
    exports, resume checkpoints and leftover ``.export-*`` scratch directories.
    Symlinks are skipped so cleanup never acts on anything outside the directory.
    """
    if not export_dir.is_dir() or export_dir.is_symlink():
        return []
    return [
        entry
        for entry in export_dir.iterdir()
        if not entry.is_symlink() and not (entry.name in SOURCE_ARTIFACTS and entry.is_file())
    ]


def _entry_size(entry: Path) -> int:
    if entry.is_file():
        return entry.stat().st_size
    return sum(f.stat().st_size for f in entry.rglob("*") if f.is_file() and not f.is_symlink())


def reclaimable_export_bytes() -> int:
    """Total size of the cached exports that retention cleanup is allowed to delete.

    Source artifacts are excluded: they are never reclaimed, so counting them
    against the storage limit would keep aggressive cleanup running forever.
    """
    if not EXPORTS_BASE.is_dir():
        return 0
    total = 0
    for export_dir in EXPORTS_BASE.iterdir():
        for entry in _reclaimable_entries(export_dir):
            try:
                total += _entry_size(entry)
            except OSError:
                continue
    return total


def _clean_export_dir(export_dir: Path) -> bool:
    """Delete a job's cached exports, keeping its source artifacts.

    Removes the directory itself when nothing is left in it. Returns True if
    anything was deleted.
    """
    removed = False
    for entry in _reclaimable_entries(export_dir):
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink()
        removed = True
    if export_dir.is_dir() and not export_dir.is_symlink() and not any(export_dir.iterdir()):
        export_dir.rmdir()
        removed = True
    return removed


def cleanup_exports(retention_days: int = 7, session: Session = None) -> int:
    """Delete cached exports for jobs completed more than retention_days ago.

    The trained ``model.keras`` (see ``SOURCE_ARTIFACTS``) is kept, so analysis,
    evaluation and re-exporting keep working for old jobs.

    Returns the number of job directories cleaned.
    """
    if not EXPORTS_BASE.exists():
        return 0

    cutoff = datetime.now(UTC) - timedelta(days=retention_days)
    cleaned_count = 0

    # If session provided, query completed jobs
    if session:
        stmt = select(TrainingJob).where(
            TrainingJob.status.in_([TrainingStatus.COMPLETED, TrainingStatus.FAILED, TrainingStatus.CANCELLED]),
            TrainingJob.completed_at < cutoff,
        )
        old_jobs = session.exec(stmt).all()

        for job in old_jobs:
            export_dir = EXPORTS_BASE / job.id
            try:
                if _clean_export_dir(export_dir):
                    cleaned_count += 1
                    logger.info(f"Cleaned cached exports for job {job.id}")
            except Exception as e:
                logger.error(f"Failed to clean export directory for job {job.id}: {e}")
    else:
        # Fallback: iterate all directories and check mtime
        for export_dir in EXPORTS_BASE.iterdir():
            if not export_dir.is_dir() or export_dir.is_symlink():
                continue

            # Check directory modification time
            mtime = datetime.fromtimestamp(export_dir.stat().st_mtime, UTC)
            if mtime < cutoff:
                try:
                    if _clean_export_dir(export_dir):
                        cleaned_count += 1
                        logger.info(f"Cleaned cached exports in {export_dir.name}")
                except Exception as e:
                    logger.error(f"Failed to clean export directory {export_dir.name}: {e}")

    return cleaned_count


def _infer_artifact_format(filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".savedmodel.zip"):
        return "savedmodel"
    if lower.endswith(".tflite"):
        return "tflite"
    if lower.endswith(".onnx"):
        return "onnx"
    if lower.endswith(".keras"):
        return "keras"
    return "other"


def _resolve_job_export_dir(job_id: str, action: str) -> Path:
    """Resolve and validate a per-job directory under EXPORTS_BASE without following symlinks."""
    if not job_id or Path(job_id).parts != (job_id,) or job_id in {".", ".."}:
        raise ValueError(f"Invalid job_id for {action}: {job_id}")
    raw_dir = EXPORTS_BASE / job_id
    if raw_dir.is_symlink():
        raise ValueError(f"Invalid job_id for {action}: {job_id}")
    base_dir = EXPORTS_BASE.resolve()
    export_dir = raw_dir.resolve()
    if export_dir == base_dir or base_dir not in export_dir.parents:
        raise ValueError(f"Invalid job_id for {action}: {job_id}")
    return export_dir


def get_export_inventory(job_id: str) -> dict:
    """Return an inventory of cached export artifacts on disk for a training job."""
    export_dir = _resolve_job_export_dir(job_id, "export inventory")

    if not export_dir.is_dir():
        return {
            "job_id": job_id,
            "directory_exists": False,
            "total_files": 0,
            "total_size_bytes": 0,
            "artifacts": [],
        }

    artifacts = []
    total_size = 0
    for item in sorted(export_dir.iterdir(), key=lambda p: p.name):
        if item.is_symlink() or not item.is_file():
            continue
        stat = item.stat()
        total_size += stat.st_size
        artifacts.append(
            {
                "filename": item.name,
                "format": _infer_artifact_format(item.name),
                "size_bytes": stat.st_size,
                "modified_at": datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(),
                "expires_at": None if item.name in SOURCE_ARTIFACTS else _get_expiry_date(item),
            }
        )

    return {
        "job_id": job_id,
        "directory_exists": True,
        "total_files": len(artifacts),
        "total_size_bytes": total_size,
        "artifacts": artifacts,
    }


def clear_job_export_cache(job_id: str) -> bool:
    """Delete derived export cache files for a job, preserving source artifacts, checkpoints, and scratch dirs."""
    export_dir = _resolve_job_export_dir(job_id, "export cache cleanup")
    if not export_dir.is_dir():
        return False
    removed = False
    for entry in export_dir.iterdir():
        if entry.is_symlink() or not entry.is_file():
            continue
        if entry.name in SOURCE_ARTIFACTS:
            continue
        entry.unlink()
        removed = True
    return removed


def delete_job_exports(job_id: str) -> bool:
    """Delete all exports for a specific job.

    Returns True if directory was deleted, False if it didn't exist.
    Raises exception on deletion failure.
    """
    export_dir = _resolve_job_export_dir(job_id, "export deletion")
    if export_dir.exists():
        shutil.rmtree(export_dir)
        logger.info(f"Deleted export directory for job {job_id}")
        return True
    return False


def delete_exports_for_job_ids(job_ids: list[str]) -> int:
    """Delete exports for the given jobs, continuing on failure."""
    deleted_count = 0
    for job_id in job_ids:
        try:
            if delete_job_exports(job_id):
                deleted_count += 1
        except Exception as e:
            logger.error(f"Failed to delete export directory for job {job_id}: {e}")

    return deleted_count


def delete_model_exports(model_id: int, session: Session) -> int:
    """Delete all exports for all jobs of a given model (best-effort)."""
    stmt = select(TrainingJob).where(TrainingJob.model_id == model_id)
    return delete_exports_for_job_ids([job.id for job in session.exec(stmt).all()])
