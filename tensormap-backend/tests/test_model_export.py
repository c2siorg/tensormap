"""Tests for model export service (SavedModel, TFLite, ONNX)."""

import contextlib
import importlib.util
import shutil
import threading
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob, TrainingStatus
from app.services.model_export import (
    ONNXUnsupportedError,
    cleanup_exports,
    delete_job_exports,
    delete_model_exports,
    export_keras,
    export_onnx,
    export_savedmodel,
    export_tflite,
    get_export_formats,
    reclaimable_export_bytes,
    validate_onnx_compatible,
)


def _check_tf2onnx_available():
    """Check if tf2onnx can be imported without errors."""
    try:
        import tf2onnx  # noqa: F401

        return True
    except (ImportError, AttributeError):
        return False


def test_tf2onnx_toolchain_imports():
    """tf2onnx is a required dependency, so an incompatible onnx/ml-dtypes set must fail loudly."""
    import tf2onnx  # noqa: F401


@pytest.fixture
def mock_keras_model():
    """Create a mock Keras model."""
    mock_model = Mock()
    mock_model.input_shape = (None, 28, 28, 1)
    mock_model.save = Mock()

    def fake_export(path):
        Path(path).mkdir(parents=True)
        (Path(path) / "saved_model.pb").write_text("dummy pb")

    mock_model.export.side_effect = fake_export
    return mock_model


@pytest.fixture
def setup_export_dir(tmp_path):
    """Create a temporary export directory with model.keras."""
    job_id = str(uuid4())
    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)

    # Create a dummy model.keras file
    model_file = export_dir / "model.keras"
    model_file.write_text("dummy model content")

    return job_id, export_dir


def test_savedmodel_export_uses_model_export(tmp_path, mock_keras_model):
    """SavedModel export writes through Model.export(), not save_model().

    Regression guard for the Keras 3 breakage: ``tf.keras.models.save_model``
    rejects ``save_format`` and cannot write a SavedModel directory.
    """
    job_id = str(uuid4())
    model_name = "test_model"

    # Setup
    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_text("dummy")

    # Patch EXPORTS_BASE and tensorflow
    with (
        patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"),
        patch("tensorflow.keras.models.load_model", return_value=mock_keras_model),
        patch("tensorflow.keras.models.save_model") as mock_save_model,
    ):
        zip_path = export_savedmodel(job_id, model_name)

        # The Keras-2 call with save_format="tf" must not come back.
        mock_save_model.assert_not_called()
        assert mock_keras_model.export.call_count == 1
        savedmodel_dir = Path(mock_keras_model.export.call_args[0][0])
        assert savedmodel_dir.name == "savedmodel"
        assert savedmodel_dir.is_relative_to(export_dir)

        assert zip_path.exists()
        assert zip_path.suffix == ".zip"
        assert model_name in zip_path.name
        with zipfile.ZipFile(zip_path) as archive:
            assert "savedmodel/saved_model.pb" in {n.replace("\\", "/") for n in archive.namelist()}


@pytest.mark.slow
def test_savedmodel_export_produces_real_savedmodel_zip(tmp_path):
    """SavedModel export works end-to-end with the installed (Keras 3) runtime.

    Previously ``POST /model/export/{job_id}?format=savedmodel`` always failed
    with a 500 because ``save_model(..., save_format="tf")`` is unsupported in
    Keras 3. This exercises the real save/export path without mocks.
    """
    import tensorflow as tf

    job_id = str(uuid4())
    model_name = "real_model"

    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    model = tf.keras.Sequential([tf.keras.layers.Input((4,)), tf.keras.layers.Dense(2)])
    model.save(export_dir / "model.keras")

    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"):
        zip_path = export_savedmodel(job_id, model_name)

    assert zip_path.exists()
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
    assert any(name.endswith("saved_model.pb") for name in names)
    # Cached: a second call returns the same archive without re-exporting.
    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"):
        assert export_savedmodel(job_id, model_name) == zip_path


def test_tflite_export_uses_savedmodel_path(tmp_path, mock_keras_model):
    """TFLite export converts from a SavedModel, never via from_keras_model().

    Regression guard for the TF 2.16 / Keras 3 breakage: TFLiteConverter
    .from_keras_model() always raises "TypeError: 'NoneType' object is not
    callable" for Keras 3 models.
    """
    job_id = str(uuid4())
    model_name = "test_model"

    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_text("dummy")

    # Mock TFLite converter
    mock_converter = Mock()
    mock_converter.convert.return_value = b"tflite model bytes"

    # Import tensorflow to make the patch work
    import tensorflow as tf

    with (
        patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"),
        patch.object(tf.keras.models, "load_model", return_value=mock_keras_model),
        patch.object(tf.lite.TFLiteConverter, "from_keras_model") as mock_from_keras,
        patch.object(tf.lite.TFLiteConverter, "from_saved_model", return_value=mock_converter) as mock_from_saved,
    ):
        tflite_path = export_tflite(job_id, model_name)

        # The Keras-3-incompatible entry point must not come back.
        mock_from_keras.assert_not_called()
        # The model is exported to a SavedModel inside the job's directory first,
        # and the converter reads that same SavedModel.
        mock_keras_model.export.assert_called_once()
        savedmodel_dir = mock_keras_model.export.call_args[0][0]
        assert Path(savedmodel_dir).is_relative_to(export_dir)
        mock_from_saved.assert_called_once_with(savedmodel_dir)

        assert tflite_path.exists()
        assert tflite_path.suffix == ".tflite"
        assert tflite_path.read_bytes() == b"tflite model bytes"


def _tflite_output(interpreter):
    """Run an already-fed TFLite interpreter and return its output tensor."""
    interpreter.invoke()
    return interpreter.get_tensor(interpreter.get_output_details()[0]["index"])


@pytest.mark.slow
def test_tflite_export_produces_working_tflite(tmp_path):
    """TFLite export produces a file the TFLite interpreter can actually run.

    Previously the conversion always failed on the pinned TensorFlow 2.16 /
    Keras 3 stack ("TypeError: 'NoneType' object is not callable"), so every
    TFLite download returned HTTP 500. Exercises the real save → export →
    convert path without mocks.
    """
    import numpy as np
    import tensorflow as tf

    job_id = str(uuid4())
    model_name = "real_model"

    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    model = tf.keras.Sequential([tf.keras.layers.Input((8,)), tf.keras.layers.Dense(4), tf.keras.layers.Dense(2)])
    model.save(export_dir / "model.keras")

    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"):
        tflite_path = export_tflite(job_id, model_name)

    assert tflite_path.exists()
    assert tflite_path.suffix == ".tflite"

    interpreter = tf.lite.Interpreter(model_content=tflite_path.read_bytes())
    interpreter.allocate_tensors()
    details = interpreter.get_input_details()[0]
    assert tuple(details["shape"]) == (1, 8)

    sample = np.zeros((1, 8), dtype=np.float32)
    interpreter.set_tensor(details["index"], sample)
    got = _tflite_output(interpreter)

    reference = model(sample).numpy()
    assert got.shape == reference.shape
    assert np.allclose(reference, got, atol=1e-5)


@pytest.mark.slow
def test_tflite_export_supports_multi_input_models(tmp_path):
    """TFLite export also works for multi-input (functional) models.

    Converting from a SavedModel keeps working where the concrete-function
    recipes do not, and TFLite input ordering is not guaranteed, so the test
    matches inputs by shape.
    """
    import numpy as np
    import tensorflow as tf

    job_id = str(uuid4())
    model_name = "multi_input_model"

    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    wide = tf.keras.layers.Input((8,))
    narrow = tf.keras.layers.Input((4,))
    merged = tf.keras.layers.Concatenate()([wide, narrow])
    model = tf.keras.Model(inputs=[wide, narrow], outputs=[tf.keras.layers.Dense(2)(merged)])
    model.save(export_dir / "model.keras")

    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"):
        tflite_path = export_tflite(job_id, model_name)

    interpreter = tf.lite.Interpreter(model_content=tflite_path.read_bytes())
    interpreter.allocate_tensors()
    by_shape = {tuple(detail["shape"]): detail for detail in interpreter.get_input_details()}
    assert set(by_shape) == {(1, 8), (1, 4)}

    wide_sample = np.zeros((1, 8), dtype=np.float32)
    narrow_sample = np.zeros((1, 4), dtype=np.float32)
    interpreter.set_tensor(by_shape[(1, 8)]["index"], wide_sample)
    interpreter.set_tensor(by_shape[(1, 4)]["index"], narrow_sample)
    got = _tflite_output(interpreter)

    reference = model([wide_sample, narrow_sample]).numpy()
    assert got.shape == reference.shape
    assert np.allclose(reference, got, atol=1e-5)


def test_savedmodel_cached_on_second_call(tmp_path, mock_keras_model):
    """Second call to export_savedmodel returns existing file without regenerating."""
    job_id = str(uuid4())
    model_name = "test_model"

    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_text("dummy")

    # Create existing zip
    zip_path = export_dir / f"{model_name}.savedmodel.zip"
    zip_path.write_text("existing zip")

    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"):
        result = export_savedmodel(job_id, model_name)

        assert result == zip_path
        assert result.read_text() == "existing zip"  # Not regenerated


def test_export_keras_success(tmp_path):
    """export_keras copies model.keras to <safe_name>.keras."""
    job_id = str(uuid4())
    model_name = "mnist_classifier"

    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_bytes(b"dummy keras v3 payload")

    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"):
        result = export_keras(job_id, model_name)

        assert result.exists()
        assert result.name == "mnist_classifier.keras"
        assert result.read_bytes() == b"dummy keras v3 payload"


def test_export_keras_same_name(tmp_path):
    """export_keras uses model-export.keras when model_name sanitizes to 'model'."""
    job_id = str(uuid4())
    model_name = "model"

    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    source_file = export_dir / "model.keras"
    source_file.write_bytes(b"model bytes")

    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"):
        result = export_keras(job_id, model_name)

        assert result == export_dir / "model-export.keras"
        assert result != source_file
        assert result.read_bytes() == b"model bytes"


def test_export_keras_cached_on_second_call(tmp_path):
    """Second call to export_keras returns existing file without re-copying."""
    job_id = str(uuid4())
    model_name = "cached_model"

    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_bytes(b"new model bytes")

    existing_keras = export_dir / f"{model_name}.keras"
    existing_keras.write_bytes(b"existing cached bytes")

    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"):
        result = export_keras(job_id, model_name)

        assert result == existing_keras
        assert result.read_bytes() == b"existing cached bytes"


def test_export_keras_fails_if_no_keras_file(tmp_path):
    """export_keras fails with FileNotFoundError if model.keras is missing."""
    job_id = str(uuid4())
    model_name = "test_model"

    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)

    with (
        patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"),
        pytest.raises(FileNotFoundError, match="model.keras not found"),
    ):
        export_keras(job_id, model_name)


def test_export_fails_404_if_no_keras_file(tmp_path):
    """Export fails if model.keras doesn't exist (training not completed)."""
    job_id = str(uuid4())
    model_name = "test_model"

    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    # No model.keras file

    with (
        patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"),
        pytest.raises(FileNotFoundError, match="model.keras not found"),
    ):
        export_savedmodel(job_id, model_name)


def test_validate_onnx_compatible_passes_for_simple_model():
    """validate_onnx_compatible returns empty list for simple Dense model."""
    graph_ir = {
        "nodes": [
            {"node_params": {"layer_type": "input", "shape": [28, 28, 1]}},
            {"node_params": {"layer_type": "dense", "units": 10}},
        ]
    }

    mock_model = Mock()
    issues = validate_onnx_compatible(mock_model, graph_ir)

    assert issues == []


def test_validate_onnx_compatible_fails_for_rnn_var_length():
    """validate_onnx_compatible detects LSTM with variable-length input."""
    graph_ir = {
        "nodes": [
            {"node_params": {"layer_type": "input", "shape": [None, 128]}},  # Variable length
            {"node_params": {"layer_type": "lstm", "units": 64, "return_sequences": True}},
        ]
    }

    mock_model = Mock()
    issues = validate_onnx_compatible(mock_model, graph_ir)

    assert len(issues) > 0
    assert "LSTM/GRU" in issues[0]
    assert "fixed input sequence length" in issues[0]


@pytest.mark.skipif(
    not importlib.util.find_spec("tf2onnx") or not _check_tf2onnx_available(),
    reason="tf2onnx not available or dependencies incompatible",
)
def test_onnx_export_simple_dense(tmp_path, mock_keras_model):
    """ONNX export succeeds for simple Dense model."""
    job_id = str(uuid4())
    model_name = "test_model"

    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_text("dummy")

    graph_ir = {
        "nodes": [
            {"node_params": {"layer_type": "input", "shape": [28, 28]}},
            {"node_params": {"layer_type": "dense", "units": 10}},
        ]
    }

    # Mock ONNX model
    mock_onnx_model = Mock()
    mock_onnx_model.SerializeToString.return_value = b"onnx model bytes"

    with (
        patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"),
        patch("tensorflow.keras.models.load_model", return_value=mock_keras_model),
        patch("tensorflow.TensorSpec", return_value="tensor_spec"),
        patch("tf2onnx.convert.from_keras", return_value=(mock_onnx_model, None)),
    ):
        onnx_path = export_onnx(job_id, model_name, graph_ir)

        assert onnx_path.exists()
        assert onnx_path.suffix == ".onnx"


def test_onnx_export_raises_on_unsupported(tmp_path, mock_keras_model):
    """ONNX export raises ONNXUnsupportedError for incompatible architecture."""
    job_id = str(uuid4())
    model_name = "test_model"

    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_text("dummy")

    graph_ir = {
        "nodes": [
            {"node_params": {"layer_type": "input", "shape": [None, 128]}},
            {"node_params": {"layer_type": "lstm", "units": 64, "return_sequences": True}},
        ]
    }

    with (
        patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"),
        patch("tensorflow.keras.models.load_model", return_value=mock_keras_model),
        pytest.raises(ONNXUnsupportedError) as exc_info,
    ):
        export_onnx(job_id, model_name, graph_ir)

    assert len(exc_info.value.issues) > 0


def test_onnx_export_degrades_when_toolchain_unavailable(tmp_path, mock_keras_model):
    """A broken onnx/tf2onnx toolchain raises ONNXUnsupportedError, not a raw exception.

    onnx 1.19 needs ml_dtypes.float4_e2m1fn, which the ml_dtypes 0.3.2 that
    TensorFlow 2.16 pins does not provide, so ``import tf2onnx`` raises
    AttributeError at import time. That must surface as the documented
    400 "onnx_unsupported" response, not a raw 500.
    """
    import builtins

    job_id = str(uuid4())
    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_text("dummy")

    real_import = builtins.__import__

    def broken_import(name, *args, **kwargs):
        if name == "tf2onnx":
            raise AttributeError("module 'ml_dtypes' has no attribute 'float4_e2m1fn'")
        return real_import(name, *args, **kwargs)

    with (
        patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"),
        patch("tensorflow.keras.models.load_model", return_value=mock_keras_model),
        patch.object(builtins, "__import__", side_effect=broken_import),
        pytest.raises(ONNXUnsupportedError) as exc_info,
    ):
        export_onnx(job_id, "test_model")

    joined = "; ".join(exc_info.value.issues)
    assert "tf2onnx/onnx toolchain unavailable" in joined
    assert "ml_dtypes" in joined


@pytest.mark.skipif(
    not importlib.util.find_spec("tf2onnx") or not _check_tf2onnx_available(),
    reason="tf2onnx not available or dependencies incompatible",
)
def test_onnx_export_succeeds_with_fixed_shape(tmp_path, mock_keras_model):
    """ONNX export succeeds for LSTM with fixed input shape."""
    job_id = str(uuid4())
    model_name = "test_model"

    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_text("dummy")

    graph_ir = {
        "nodes": [
            {"node_params": {"layer_type": "input", "shape": [10, 128]}},  # Fixed length
            {"node_params": {"layer_type": "lstm", "units": 64, "return_sequences": True}},
        ]
    }

    # Mock ONNX model
    mock_onnx_model = Mock()
    mock_onnx_model.SerializeToString.return_value = b"onnx model bytes"

    with (
        patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"),
        patch("tensorflow.keras.models.load_model", return_value=mock_keras_model),
        patch("tensorflow.TensorSpec", return_value="tensor_spec"),
        patch("tf2onnx.convert.from_keras", return_value=(mock_onnx_model, None)),
    ):
        onnx_path = export_onnx(job_id, model_name, graph_ir)

        assert onnx_path.exists()


def _fake_tf2onnx(from_keras):
    """A stand-in tf2onnx module, so these tests run even where the real toolchain cannot import."""
    from types import SimpleNamespace

    return SimpleNamespace(convert=SimpleNamespace(from_keras=from_keras))


def test_concurrent_onnx_exports_never_serve_a_partial_file(tmp_path, mock_keras_model):
    """A second ONNX request for one job must not truncate the file the first one returned."""
    import itertools
    import sys

    job_id = str(uuid4())
    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_text("dummy")
    onnx_bytes = b"onnx model bytes" * 1024

    # Both requests get past the "already exported" check before either one writes, the
    # way two requests handled in parallel by the download endpoint's threadpool do. The
    # second conversion only finishes after the first request has returned its path.
    both_converting = threading.Barrier(2)
    first_done = threading.Event()
    second_writing = threading.Event()
    served_read = threading.Event()
    call_numbers = itertools.count(1)

    def from_keras(model, input_signature):
        call_number = next(call_numbers)
        with contextlib.suppress(threading.BrokenBarrierError):
            both_converting.wait(timeout=1)
        onnx_model = Mock()
        if call_number == 1:
            onnx_model.SerializeToString.return_value = onnx_bytes
        else:
            first_done.wait(timeout=5)

            def serialize():
                second_writing.set()
                served_read.wait(timeout=5)
                return onnx_bytes

            onnx_model.SerializeToString.side_effect = serialize
        return onnx_model, None

    results, errors = [], []

    def worker():
        try:
            results.append(export_onnx(job_id, "test_model"))
            first_done.set()
        except Exception as e:  # noqa: BLE001 - the test inspects whatever was raised
            errors.append(e)

    with (
        patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"),
        patch("tensorflow.keras.models.load_model", return_value=mock_keras_model),
        patch.dict(sys.modules, {"tf2onnx": _fake_tf2onnx(from_keras)}),
    ):
        threads = [threading.Thread(target=worker) for _ in range(2)]
        for thread in threads:
            thread.start()
        first_done.wait(timeout=5)
        second_writing.wait(timeout=2)
        # The first request's response is being served from this path right now.
        served = results[0].read_bytes()
        served_read.set()
        for thread in threads:
            thread.join()

    assert errors == []
    assert served == onnx_bytes
    assert results[0].read_bytes() == onnx_bytes
    assert {p.name for p in export_dir.iterdir()} == {"model.keras", "test_model.onnx"}


def test_failed_onnx_write_leaves_no_partial_file(tmp_path, mock_keras_model):
    """A failed ONNX write must not leave a file that later requests serve as the export."""
    import sys

    job_id = str(uuid4())
    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_text("dummy")

    # protobuf refuses to serialize messages over 2 GB, so a very large model fails here.
    too_large = Mock()
    too_large.SerializeToString.side_effect = ValueError("Message onnx.ModelProto exceeds maximum protobuf size of 2GB")

    with (
        patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"),
        patch("tensorflow.keras.models.load_model", return_value=mock_keras_model),
        patch.dict(sys.modules, {"tf2onnx": _fake_tf2onnx(Mock(return_value=(too_large, None)))}),
        pytest.raises(ValueError),
    ):
        export_onnx(job_id, "test_model")

    assert {p.name for p in export_dir.iterdir()} == {"model.keras"}


def test_get_export_formats_structure(tmp_path):
    """get_export_formats returns correct structure."""
    job_id = str(uuid4())
    model_name = "test_model"

    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_text("dummy")

    graph_ir = {"nodes": [{"node_params": {"layer_type": "dense", "units": 10}}]}

    mock_model = Mock()
    with (
        patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"),
        patch("tensorflow.keras.models.load_model", return_value=mock_model),
    ):
        formats = get_export_formats(job_id, model_name, graph_ir)

        assert "savedmodel" in formats
        assert "tflite" in formats
        assert "onnx" in formats
        assert "keras" in formats

        # Check structure
        assert "available" in formats["savedmodel"]
        assert "size_bytes" in formats["savedmodel"]
        assert "expires_at" in formats["savedmodel"]
        assert "available" in formats["keras"]
        assert "size_bytes" in formats["keras"]
        assert "expires_at" in formats["keras"]

        # ONNX should have additional fields
        assert "onnx_supported" in formats["onnx"]


def test_cleanup_deletes_old_exports_and_keeps_trained_model(tmp_path, db_session: Session):
    """cleanup_exports removes cached exports older than retention_days but keeps model.keras."""
    # Create old export directory with the trained model and cached exports
    old_job_id = str(uuid4())
    old_dir = tmp_path / "exports" / old_job_id
    old_dir.mkdir(parents=True)
    (old_dir / "model.keras").write_text("old")
    (old_dir / "my_model.tflite").write_text("tflite")
    (old_dir / "my_model.onnx").write_text("onnx")
    (old_dir / "my_model.savedmodel.zip").write_text("zip")
    (old_dir / "my_model.keras").write_text("keras copy")
    (old_dir / ".export-abc123").mkdir()
    (old_dir / ".export-abc123" / "partial.pb").write_text("partial")

    # Create recent export directory
    recent_job_id = str(uuid4())
    recent_dir = tmp_path / "exports" / recent_job_id
    recent_dir.mkdir(parents=True)
    (recent_dir / "model.keras").write_text("recent")
    (recent_dir / "my_model.tflite").write_text("tflite")

    # Parent model row so the training_job FK constraint is satisfied (Postgres/CI).
    db_session.add(ModelBasic(id=1, model_name="export-cleanup-model"))
    db_session.commit()

    # Create training jobs
    old_job = TrainingJob(
        id=old_job_id,
        model_id=1,
        status=TrainingStatus.COMPLETED,
        hyperparams={},
        completed_at=datetime.now(UTC) - timedelta(days=10),
    )
    recent_job = TrainingJob(
        id=recent_job_id,
        model_id=1,
        status=TrainingStatus.COMPLETED,
        hyperparams={},
        completed_at=datetime.now(UTC),
    )

    db_session.add(old_job)
    db_session.add(recent_job)
    db_session.commit()

    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"):
        count = cleanup_exports(retention_days=7, session=db_session)

        assert count == 1
        # The trained model is the source for analysis and re-exports and must survive.
        assert (old_dir / "model.keras").read_text() == "old"
        assert sorted(p.name for p in old_dir.iterdir()) == ["model.keras"]
        # Recent jobs are untouched.
        assert (recent_dir / "model.keras").exists()
        assert (recent_dir / "my_model.tflite").exists()


def test_cleanup_removes_checkpoints_of_old_failed_job(tmp_path, db_session: Session):
    """A failed job has no trained model; its resume checkpoints and directory are reclaimed."""
    job_id = str(uuid4())
    export_dir = tmp_path / "exports" / job_id
    (export_dir / "checkpoints").mkdir(parents=True)
    (export_dir / "checkpoints" / "epoch-3.keras").write_text("ckpt")

    db_session.add(ModelBasic(id=1, model_name="export-cleanup-failed-model"))
    db_session.commit()
    db_session.add(
        TrainingJob(
            id=job_id,
            model_id=1,
            status=TrainingStatus.FAILED,
            hyperparams={},
            completed_at=datetime.now(UTC) - timedelta(days=10),
        )
    )
    db_session.commit()

    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"):
        count = cleanup_exports(retention_days=7, session=db_session)

    assert count == 1
    assert not export_dir.exists()


def test_cleanup_is_noop_when_only_trained_model_remains(tmp_path, db_session: Session):
    """A job directory that only holds model.keras is not counted or modified."""
    job_id = str(uuid4())
    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_text("trained")

    db_session.add(ModelBasic(id=1, model_name="export-cleanup-noop-model"))
    db_session.commit()
    db_session.add(
        TrainingJob(
            id=job_id,
            model_id=1,
            status=TrainingStatus.COMPLETED,
            hyperparams={},
            completed_at=datetime.now(UTC) - timedelta(days=30),
        )
    )
    db_session.commit()

    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"):
        assert cleanup_exports(retention_days=7, session=db_session) == 0

    assert (export_dir / "model.keras").read_text() == "trained"


def test_cleanup_without_session_keeps_trained_model(tmp_path):
    """The mtime-based fallback also keeps model.keras."""
    import os

    job_id = str(uuid4())
    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_text("trained")
    (export_dir / "my_model.onnx").write_text("onnx")
    old = (datetime.now(UTC) - timedelta(days=10)).timestamp()
    os.utime(export_dir, (old, old))

    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"):
        assert cleanup_exports(retention_days=7) == 1

    assert sorted(p.name for p in export_dir.iterdir()) == ["model.keras"]


def test_cleanup_skips_symlinks(tmp_path, db_session: Session):
    """Symlinks inside a job directory are left alone so cleanup never follows them."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")

    job_id = str(uuid4())
    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_text("trained")
    (export_dir / "linked").symlink_to(outside, target_is_directory=True)

    db_session.add(ModelBasic(id=1, model_name="export-cleanup-symlink-model"))
    db_session.commit()
    db_session.add(
        TrainingJob(
            id=job_id,
            model_id=1,
            status=TrainingStatus.COMPLETED,
            hyperparams={},
            completed_at=datetime.now(UTC) - timedelta(days=10),
        )
    )
    db_session.commit()

    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"):
        cleanup_exports(retention_days=7, session=db_session)

    assert (outside / "keep.txt").exists()
    assert (export_dir / "model.keras").exists()


def test_reclaimable_export_bytes_excludes_trained_models(tmp_path):
    """Storage accounting only counts cached exports, not the trained models retention keeps."""
    job_dir = tmp_path / "exports" / str(uuid4())
    (job_dir / "checkpoints").mkdir(parents=True)
    (job_dir / "model.keras").write_bytes(b"m" * 5000)
    (job_dir / "my_model.tflite").write_bytes(b"t" * 300)
    (job_dir / "checkpoints" / "epoch-1.keras").write_bytes(b"c" * 200)

    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"):
        assert reclaimable_export_bytes() == 500

    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "missing"):
        assert reclaimable_export_bytes() == 0


def test_delete_job_exports(tmp_path):
    """delete_job_exports removes export directory for a specific job."""
    job_id = str(uuid4())
    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_text("dummy")

    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"):
        result = delete_job_exports(job_id)

        assert result is True
        assert not export_dir.exists()


def test_delete_model_exports_cascades(tmp_path, db_session: Session):
    """delete_model_exports removes all export directories for model's jobs."""
    model_id = 1

    # Parent model row so the training_job FK constraint is satisfied (Postgres/CI).
    db_session.add(ModelBasic(id=model_id, model_name="export-cascade-model"))
    db_session.commit()

    # Create multiple jobs for the model
    job1_id = str(uuid4())
    job2_id = str(uuid4())

    job1 = TrainingJob(id=job1_id, model_id=model_id, status=TrainingStatus.COMPLETED, hyperparams={})
    job2 = TrainingJob(id=job2_id, model_id=model_id, status=TrainingStatus.COMPLETED, hyperparams={})

    db_session.add(job1)
    db_session.add(job2)
    db_session.commit()

    # Create export directories
    job1_dir = tmp_path / "exports" / job1_id
    job1_dir.mkdir(parents=True)
    (job1_dir / "model.keras").write_text("job1")

    job2_dir = tmp_path / "exports" / job2_id
    job2_dir.mkdir(parents=True)
    (job2_dir / "model.keras").write_text("job2")

    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"):
        count = delete_model_exports(model_id, db_session)

        assert count == 2
        assert not job1_dir.exists()
        assert not job2_dir.exists()


def test_path_traversal_prevention(tmp_path, mock_keras_model):
    """Model names with path traversal attempts are sanitized."""
    job_id = str(uuid4())
    # Attempt path traversal with malicious model name
    malicious_name = "../../../tmp/pwned"

    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_text("dummy")

    with (
        patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"),
        patch("tensorflow.keras.models.load_model", return_value=mock_keras_model),
        patch("tensorflow.keras.models.save_model"),
    ):
        zip_path = export_savedmodel(job_id, malicious_name)

        # Verify the file is created inside the export_dir, not outside
        assert zip_path.is_relative_to(export_dir)
        assert ".." not in str(zip_path)
        # Verify sanitized name doesn't contain path separators
        assert "/" not in zip_path.name
        assert "\\" not in zip_path.name
        # Verify the actual path traversal was prevented
        assert zip_path.parent == export_dir


def test_export_directory_not_found(tmp_path):
    """get_export_formats returns 404-like structure when export directory doesn't exist."""
    job_id = str(uuid4())
    model_name = "nonexistent_model"

    # No export directory created - job hasn't run yet
    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"):
        formats = get_export_formats(job_id, model_name, None)

        # All formats should be unavailable
        assert formats["savedmodel"]["available"] is False
        assert formats["tflite"]["available"] is False
        assert formats["onnx"]["available"] is False

        # ONNX should indicate training not completed
        assert formats["onnx"]["onnx_supported"] is False
        assert "Training not completed" in formats["onnx"]["onnx_issues"]


def test_concurrent_export_requests(tmp_path, mock_keras_model):
    """Two simultaneous requests for same format should both succeed (no duplicate generation)."""
    import threading

    job_id = str(uuid4())
    model_name = "test_model"

    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_text("dummy")

    results = []
    errors = []

    def export_worker():
        try:
            results.append(export_tflite(job_id, model_name))
        except Exception as e:
            errors.append(e)

    # Mock TFLite converter
    mock_converter = Mock()
    mock_converter.convert.return_value = b"tflite model bytes"

    import tensorflow as tf

    # Patch once on the main thread: patching inside each worker can unwind out of
    # order and leave the mocks installed for the rest of the test session.
    with (
        patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"),
        patch.object(tf.keras.models, "load_model", return_value=mock_keras_model),
        patch.object(tf.lite.TFLiteConverter, "from_saved_model", return_value=mock_converter),
    ):
        # Start two threads simultaneously
        thread1 = threading.Thread(target=export_worker)
        thread2 = threading.Thread(target=export_worker)

        thread1.start()
        thread2.start()

        thread1.join()
        thread2.join()

    # Both should succeed (no errors)
    assert len(errors) == 0
    assert len(results) == 2

    # Both should return the same path
    assert results[0] == results[1]
    assert results[0].exists()
    # The second request reused the first one's file instead of converting again.
    assert mock_converter.convert.call_count == 1


def _racing_export(barrier):
    """Stand-in for ``Model.export`` that writes the way TensorFlow does.

    TensorFlow writes checkpoint shards into ``variables/variables_temp/``, then
    MergeV2Checkpoints merges them into ``variables/`` and deletes the temp
    directory. The barrier holds every caller between those two steps, so callers
    sharing one directory deterministically reproduce the race reported in #425:
    whoever merges second finds the temp directory already gone. Exports that do
    not overlap (because they were serialized) give up waiting and carry on.
    """

    def export(path):
        temp_dir = Path(path) / "variables" / "variables_temp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        (temp_dir / "part-00000-of-00001").write_bytes(b"checkpoint shard")
        with contextlib.suppress(threading.BrokenBarrierError):
            barrier.wait(timeout=2)
        merged = b"".join(shard.read_bytes() for shard in sorted(temp_dir.iterdir()))
        (temp_dir.parent / "variables.data-00000-of-00001").write_bytes(merged)
        shutil.rmtree(temp_dir)
        (Path(path) / "saved_model.pb").write_bytes(b"graph")

    return export


def _run_concurrently(*calls):
    """Run each zero-argument callable in its own thread; return (results, errors)."""
    results, errors = [], []

    def worker(call):
        try:
            results.append(call())
        except Exception as e:  # noqa: BLE001 - the test inspects whatever was raised
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(call,)) for call in calls]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results, errors


@pytest.mark.parametrize(
    "formats",
    [("savedmodel", "tflite"), ("savedmodel", "savedmodel"), ("tflite", "tflite")],
    ids=["savedmodel+tflite", "savedmodel+savedmodel", "tflite+tflite"],
)
def test_concurrent_exports_for_one_job_do_not_collide(tmp_path, formats):
    """Concurrent exports of one job don't share a SavedModel directory (#425).

    Different formats export in parallel, each in its own directory; a second
    request for the same format reuses the first one's file.
    """
    import tensorflow as tf

    job_id = str(uuid4())
    model_name = "test_model"
    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_text("dummy")

    model = Mock()
    model.export.side_effect = _racing_export(threading.Barrier(len(set(formats))))
    converter = Mock()
    converter.convert.return_value = b"tflite model bytes"
    exporters = {"savedmodel": export_savedmodel, "tflite": export_tflite}

    with (
        patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"),
        patch.object(tf.keras.models, "load_model", return_value=model),
        patch.object(tf.lite.TFLiteConverter, "from_saved_model", return_value=converter),
    ):
        results, errors = _run_concurrently(*(lambda f=f: exporters[f](job_id, model_name) for f in formats))

    assert errors == []
    assert len(results) == len(formats)
    assert model.export.call_count == len(set(formats))
    for path in results:
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as archive:
                assert archive.testzip() is None
                assert "savedmodel/saved_model.pb" in {n.replace("\\", "/") for n in archive.namelist()}
        else:
            assert path.read_bytes() == b"tflite model bytes"
    # Scratch directories are removed once each export is published.
    assert {p.name for p in export_dir.iterdir()} == {"model.keras"} | {p.name for p in results}


@pytest.mark.slow
def test_concurrent_real_savedmodel_and_tflite_exports(tmp_path):
    """The reproduction from #425 with a real model: SavedModel and TFLite at once."""
    import tensorflow as tf

    job_id = str(uuid4())
    model_name = "real_model"
    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    model = tf.keras.Sequential([tf.keras.layers.Input((4,)), tf.keras.layers.Dense(2)])
    model.save(export_dir / "model.keras")

    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"):
        results, errors = _run_concurrently(
            lambda: export_savedmodel(job_id, model_name),
            lambda: export_tflite(job_id, model_name),
        )

    assert errors == []
    zip_path, tflite_path = sorted(results, key=lambda p: p.suffix != ".zip")
    with zipfile.ZipFile(zip_path) as archive:
        assert any(name.endswith("saved_model.pb") for name in archive.namelist())
    tf.lite.Interpreter(model_content=tflite_path.read_bytes()).allocate_tensors()


def test_storage_limit_triggers_cleanup(tmp_path, db_session: Session):
    """Verify that cleanup_exports is called with aggressive retention when storage exceeds limit."""
    # This test verifies the cleanup logic, not the main.py background task itself
    # Create multiple export directories
    from datetime import timedelta

    model_id = 1
    db_session.add(ModelBasic(id=model_id, model_name="storage-test-model"))
    db_session.commit()

    # Create old jobs that should be cleaned up
    old_jobs = []
    for _ in range(3):
        job_id = str(uuid4())
        export_dir = tmp_path / "exports" / job_id
        export_dir.mkdir(parents=True)
        (export_dir / "model.keras").write_text("old" * 1000)  # Some content
        (export_dir / "storage-test-model.tflite").write_text("tflite" * 1000)

        job = TrainingJob(
            id=job_id,
            model_id=model_id,
            status=TrainingStatus.COMPLETED,
            hyperparams={},
            completed_at=datetime.now(UTC) - timedelta(days=2),  # 2 days old
        )
        db_session.add(job)
        old_jobs.append(job_id)

    db_session.commit()

    # Verify cleanup with 1 day retention (aggressive)
    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"):
        count = cleanup_exports(retention_days=1, session=db_session)

        # Should clean all 3 directories (all are > 1 day old)
        assert count == 3

        for job_id in old_jobs:
            export_dir = tmp_path / "exports" / job_id
            assert not (export_dir / "storage-test-model.tflite").exists()
            # Aggressive cleanup still keeps the trained model.
            assert (export_dir / "model.keras").exists()


def test_export_size_in_formats_response(tmp_path, mock_keras_model):
    """Verify that get_export_formats returns correct size_bytes for existing exports."""
    job_id = str(uuid4())
    model_name = "test_model"

    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_text("dummy")

    # Create a TFLite export with known size
    tflite_path = export_dir / f"{model_name}.tflite"
    test_content = b"tflite test content" * 100
    tflite_path.write_bytes(test_content)
    expected_size = len(test_content)

    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"):
        formats = get_export_formats(job_id, model_name, None)

        # TFLite should be available with correct size
        assert formats["tflite"]["available"] is True
        assert formats["tflite"]["size_bytes"] == expected_size

        # SavedModel and ONNX should not be available
        assert formats["savedmodel"]["available"] is False
        assert formats["onnx"]["available"] is False


def test_expires_at_in_formats_response(tmp_path):
    """Verify that expires_at is correctly calculated and formatted."""
    import os
    from datetime import timedelta

    job_id = str(uuid4())
    model_name = "test_model"

    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_text("dummy")

    # Create a TFLite export
    tflite_path = export_dir / f"{model_name}.tflite"
    tflite_path.write_bytes(b"test")

    # Record the creation time
    creation_time = datetime.fromtimestamp(tflite_path.stat().st_mtime, UTC)

    # Mock retention days
    retention_days = 7
    with (
        patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"),
        patch.dict(os.environ, {"EXPORT_RETENTION_DAYS": str(retention_days)}),
    ):
        formats = get_export_formats(job_id, model_name, None)

        # Verify expires_at exists and is correctly formatted
        assert formats["tflite"]["expires_at"] is not None
        expires_at_str = formats["tflite"]["expires_at"]

        # Parse ISO format
        expires_at = datetime.fromisoformat(expires_at_str)
        expected_expires = creation_time + timedelta(days=retention_days)

        # Allow 1 second tolerance for file system time precision
        time_diff = abs((expires_at - expected_expires).total_seconds())
        assert time_diff < 1, f"Expected {expected_expires}, got {expires_at}"


def test_export_endpoints_reject_non_completed_job_status(client: TestClient, db_session: Session):
    """Both /formats and download endpoints return 400 when training is not completed."""
    model = ModelBasic(id=10, model_name="status_test_model", graph_ir={})
    db_session.add(model)
    db_session.commit()

    non_completed_statuses = [
        TrainingStatus.PENDING,
        TrainingStatus.RUNNING,
        TrainingStatus.FAILED,
        TrainingStatus.CANCELLED,
    ]

    for status in non_completed_statuses:
        job = TrainingJob(
            id=str(uuid4()),
            model_id=model.id,
            status=status,
            hyperparams={},
        )
        db_session.add(job)
        db_session.commit()

        # Check /formats endpoint
        formats_resp = client.get(f"/api/v1/model/export/{job.id}/formats")
        assert formats_resp.status_code == 400
        assert f"Current status: {status.value}" in formats_resp.json()["detail"]
        assert "Export only available for completed training jobs" in formats_resp.json()["detail"]

        # Check download endpoint
        download_resp = client.get(f"/api/v1/model/export/{job.id}?format=savedmodel")
        assert download_resp.status_code == 400
        assert f"Current status: {status.value}" in download_resp.json()["detail"]
        assert "Export only available for completed training jobs" in download_resp.json()["detail"]


def test_export_endpoints_return_404_when_job_not_found(client: TestClient):
    """Endpoints return 404 when requested job_id does not exist."""
    missing_job_id = str(uuid4())

    formats_resp = client.get(f"/api/v1/model/export/{missing_job_id}/formats")
    assert formats_resp.status_code == 404
    assert formats_resp.json()["detail"] == "Training job not found"

    download_resp = client.get(f"/api/v1/model/export/{missing_job_id}?format=savedmodel")
    assert download_resp.status_code == 404
    assert download_resp.json()["detail"] == "Training job not found"


def test_export_endpoints_return_404_when_model_missing(client: TestClient, db_session: Session):
    """Endpoints return 404 when job's associated model is missing."""
    model = ModelBasic(id=11, model_name="missing_model_test", graph_ir={})
    db_session.add(model)
    db_session.commit()

    job = TrainingJob(
        id=str(uuid4()),
        model_id=model.id,
        status=TrainingStatus.COMPLETED,
        hyperparams={},
    )
    db_session.add(job)
    db_session.commit()

    with patch.object(
        Session, "get", side_effect=lambda entity, ident, *a, **k: job if entity is TrainingJob else None
    ):
        formats_resp = client.get(f"/api/v1/model/export/{job.id}/formats")
        assert formats_resp.status_code == 404
        assert formats_resp.json()["detail"] == "Model not found"

        download_resp = client.get(f"/api/v1/model/export/{job.id}?format=savedmodel")
        assert download_resp.status_code == 404
        assert download_resp.json()["detail"] == "Model not found"


def test_export_endpoints_success_for_completed_job(client: TestClient, db_session: Session, tmp_path):
    """Endpoints succeed for completed training jobs."""
    model = ModelBasic(id=12, model_name="success_model", graph_ir={})
    db_session.add(model)
    db_session.commit()

    job_id = str(uuid4())
    job = TrainingJob(
        id=job_id,
        model_id=model.id,
        status=TrainingStatus.COMPLETED,
        hyperparams={},
    )
    db_session.add(job)
    db_session.commit()

    dummy_zip = tmp_path / "dummy.zip"
    dummy_zip.write_bytes(b"PK\x05\x06" + b"\x00" * 18)

    with (
        patch("app.routers.export.export_savedmodel", return_value=dummy_zip),
        patch("app.routers.export.get_export_formats", return_value={"savedmodel": {"available": True}}),
    ):
        formats_resp = client.get(f"/api/v1/model/export/{job_id}/formats")
        assert formats_resp.status_code == 200
        assert formats_resp.json() == {"formats": {"savedmodel": {"available": True}}}

        download_resp = client.get(f"/api/v1/model/export/{job_id}?format=savedmodel")
        assert download_resp.status_code == 200
        assert download_resp.headers["content-type"] == "application/zip"
        assert download_resp.content == b"PK\x05\x06" + b"\x00" * 18

    dummy_keras = tmp_path / "dummy.keras"
    dummy_keras.write_bytes(b"dummy keras content")

    with patch("app.routers.export.export_keras", return_value=dummy_keras):
        keras_resp = client.get(f"/api/v1/model/export/{job_id}?format=keras")
        assert keras_resp.status_code == 200
        assert keras_resp.headers["content-type"] == "application/octet-stream"
        assert keras_resp.content == b"dummy keras content"


def test_export_download_model_file_missing_on_disk(client: TestClient, db_session: Session):
    """Download endpoint returns 404 if model file is missing on disk for a completed job."""
    model = ModelBasic(id=13, model_name="missing_disk_model", graph_ir={})
    db_session.add(model)
    db_session.commit()

    job_id = str(uuid4())
    job = TrainingJob(
        id=job_id,
        model_id=model.id,
        status=TrainingStatus.COMPLETED,
        hyperparams={},
    )
    db_session.add(job)
    db_session.commit()

    with patch("app.routers.export.export_savedmodel", side_effect=FileNotFoundError("model.keras missing")):
        download_resp = client.get(f"/api/v1/model/export/{job_id}?format=savedmodel")
        assert download_resp.status_code == 404
        assert "Model file not found" in download_resp.json()["detail"]


def test_export_download_onnx_unsupported(client: TestClient, db_session: Session):
    """Download endpoint returns 400 when ONNX export is unsupported."""
    model = ModelBasic(id=14, model_name="onnx_unsupported_model", graph_ir={})
    db_session.add(model)
    db_session.commit()

    job_id = str(uuid4())
    job = TrainingJob(
        id=job_id,
        model_id=model.id,
        status=TrainingStatus.COMPLETED,
        hyperparams={},
    )
    db_session.add(job)
    db_session.commit()

    with patch(
        "app.routers.export.export_onnx",
        side_effect=ONNXUnsupportedError(["RNN layers with variable seq length not supported"]),
    ):
        download_resp = client.get(f"/api/v1/model/export/{job_id}?format=onnx")
        assert download_resp.status_code == 400
        data = download_resp.json()
        assert data["detail"]["error"] == "onnx_unsupported"
        assert "RNN layers with variable seq length not supported" in data["detail"]["issues"]


def test_export_download_updates_timestamp(client: TestClient, db_session: Session, tmp_path):
    """Successful download updates last_export_download_at on the training job."""
    model = ModelBasic(id=15, model_name="timestamp_model", graph_ir={})
    db_session.add(model)
    db_session.commit()

    job_id = str(uuid4())
    job = TrainingJob(
        id=job_id,
        model_id=model.id,
        status=TrainingStatus.COMPLETED,
        hyperparams={},
        last_export_download_at=None,
    )
    db_session.add(job)
    db_session.commit()

    dummy_zip = tmp_path / "dummy.zip"
    dummy_zip.write_bytes(b"PK\x05\x06" + b"\x00" * 18)

    with patch("app.routers.export.export_savedmodel", return_value=dummy_zip):
        download_resp = client.get(f"/api/v1/model/export/{job_id}?format=savedmodel")
        assert download_resp.status_code == 200

    db_session.refresh(job)
    assert job.last_export_download_at is not None


def test_sanitize_filename_dots_underscores_fallback():
    """_sanitize_filename returns 'model' when input reduces to dots, underscores, or empty."""
    from app.services.model_export import _sanitize_filename

    assert _sanitize_filename("") == "model"
    assert _sanitize_filename("...") == "model"
    assert _sanitize_filename("___") == "model"
    assert _sanitize_filename("..my_model..") == "my_model"


def test_get_expiry_date_handles_invalid_and_non_positive_env(tmp_path, monkeypatch):
    """_get_expiry_date falls back to 7 days on invalid env and clamps to at least 1 day."""
    from datetime import datetime

    from app.services.model_export import _get_expiry_date

    target = tmp_path / "model.keras"
    target.write_text("x")
    mtime = datetime.fromtimestamp(target.stat().st_mtime)

    monkeypatch.setenv("EXPORT_RETENTION_DAYS", "not-a-number")
    expires_invalid = datetime.fromisoformat(_get_expiry_date(target)).replace(tzinfo=None)
    assert (expires_invalid - mtime).days >= 6

    monkeypatch.setenv("EXPORT_RETENTION_DAYS", "-5")
    expires_neg = datetime.fromisoformat(_get_expiry_date(target)).replace(tzinfo=None)
    assert 0 <= (expires_neg - mtime).days <= 1


def test_delete_job_exports_blocks_traversal(tmp_path):
    """delete_job_exports raises ValueError when job_id escapes EXPORTS_BASE."""
    from app.services.model_export import delete_job_exports

    exports_base = tmp_path / "exports"
    exports_base.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    with patch("app.services.model_export.EXPORTS_BASE", exports_base):
        with pytest.raises(ValueError, match="Invalid job_id"):
            delete_job_exports("../outside")
        with pytest.raises(ValueError, match="Invalid job_id"):
            delete_job_exports(".")
        assert outside.exists()


def test_export_download_sanitizes_content_disposition_filename(client: TestClient, db_session: Session, tmp_path):
    """Download endpoint sanitizes model_name in Content-Disposition across export formats."""
    model = ModelBasic(id=99, model_name='../../evil"name\r\n', graph_ir={})
    db_session.add(model)
    db_session.commit()

    job_id = str(uuid4())
    job = TrainingJob(
        id=job_id,
        model_id=model.id,
        status=TrainingStatus.COMPLETED,
        hyperparams={},
    )
    db_session.add(job)
    db_session.commit()

    dummy_file = tmp_path / "artifact.bin"
    dummy_file.write_bytes(b"payload")

    with (
        patch("app.routers.export.export_savedmodel", return_value=dummy_file),
        patch("app.routers.export.export_tflite", return_value=dummy_file),
        patch("app.routers.export.export_onnx", return_value=dummy_file),
        patch("app.routers.export.export_keras", return_value=dummy_file),
    ):
        for fmt, ext in (
            ("savedmodel", "savedmodel.zip"),
            ("tflite", "tflite"),
            ("onnx", "onnx"),
            ("keras", "keras"),
        ):
            resp = client.get(f"/api/v1/model/export/{job_id}?format={fmt}")
            assert resp.status_code == 200
            cd = resp.headers["content-disposition"]
            assert ".." not in cd
            assert "/" not in cd
            assert "\r" not in cd
            assert "\n" not in cd
            assert f"evil_name.{ext}" in cd


def test_export_keras_avoids_source_model_keras_collision(tmp_path):
    """When model_name sanitizes to 'model', export_keras and get_export_formats avoid model.keras."""
    from app.services.model_export import export_keras, get_export_formats

    job_id = str(uuid4())
    exports_base = tmp_path / "exports"
    export_dir = exports_base / job_id
    export_dir.mkdir(parents=True)
    source_file = export_dir / "model.keras"
    source_file.write_bytes(b"source-model-bytes")

    with patch("app.services.model_export.EXPORTS_BASE", exports_base):
        formats_before = get_export_formats(job_id, "model", None)
        assert formats_before["keras"]["available"] is False

        exported = export_keras(job_id, "model")
        assert exported == export_dir / "model-export.keras"
        assert exported != source_file
        assert exported.read_bytes() == b"source-model-bytes"

        formats_after = get_export_formats(job_id, "model", None)
        assert formats_after["keras"]["available"] is True


def test_onnx_export_preserves_input_dtype(tmp_path):
    """export_onnx builds TensorSpec with each model input's dtype (e.g., int64 token IDs)."""
    import tensorflow as tf

    exports_base = tmp_path / "exports"

    def _run_export(name: str, model: Mock):
        job_id = str(uuid4())
        export_dir = exports_base / job_id
        export_dir.mkdir(parents=True)
        (export_dir / "model.keras").write_text("dummy")

        mock_onnx_model = Mock()
        mock_onnx_model.SerializeToString.return_value = b"onnx bytes"
        fake_tf2onnx = Mock()
        fake_tf2onnx.convert.from_keras.return_value = (mock_onnx_model, None)

        with (
            patch("app.services.model_export.EXPORTS_BASE", exports_base),
            patch("app.services.model_export.validate_onnx_compatible", return_value=[]),
            patch.dict("sys.modules", {"tf2onnx": fake_tf2onnx}),
            patch.object(tf.keras.models, "load_model", return_value=model),
            patch.object(tf, "TensorSpec", side_effect=lambda shape, dtype, name=None: (shape, dtype, name)),
        ):
            export_onnx(job_id, name, graph_ir={})

        return fake_tf2onnx.convert.from_keras.call_args.kwargs["input_signature"]

    single_int_model = Mock(inputs=[Mock(shape=(None, 16), dtype=tf.int64)])
    assert _run_export("nlp_single", single_int_model) == (((None, 16), tf.int64, "input"),)

    multi_model = Mock(
        inputs=[
            Mock(shape=(None, 16), dtype=tf.int32),
            Mock(shape=(None, 4), dtype=tf.float32),
        ]
    )
    assert _run_export("nlp_multi", multi_model) == (
        ((None, 16), tf.int32, "input_0"),
        ((None, 4), tf.float32, "input_1"),
    )

    fallback_model = Mock(inputs=None, input_shape=(None, 8))
    assert _run_export("nlp_fallback", fallback_model) == (((None, 8), tf.float32, "input"),)
