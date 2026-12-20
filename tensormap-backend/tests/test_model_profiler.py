"""Unit and API tests for pre-training model architecture profiler and parameter inspector."""

import os

import tensorflow as tf
from fastapi.testclient import TestClient
from sqlmodel import Session

from app.models.ml import ModelBasic
from app.schemas.model_profiler import ModelComplexityProfile
from app.services.deep_learning import _validate_model_path
from app.services.model_profiler import profile_keras_model, profile_model_service


def test_profile_keras_model_dense():
    """Tests parameter and memory calculations for standard feed-forward networks."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(10,)),
            tf.keras.layers.Dense(64, activation="relu", name="dense_1"),
            tf.keras.layers.Dense(10, activation="softmax", name="dense_out"),
        ]
    )
    profile = profile_keras_model(model, batch_size=32)

    assert isinstance(profile, ModelComplexityProfile)
    assert profile.total_layers == 2
    assert profile.total_params == 1354
    assert profile.trainable_params == 1354
    assert profile.non_trainable_params == 0
    assert profile.param_memory_mb > 0
    assert profile.estimated_activation_memory_mb > 0
    assert len(profile.layers) == 2
    assert profile.layers[0].layer_name == "dense_1"
    assert profile.layers[0].total_params == 704


def test_profile_keras_model_bottleneck_warning():
    """Tests detection of severe dimensional drops between adjacent intermediate layers."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(256,)),
            tf.keras.layers.Dense(256, name="wide_layer"),
            tf.keras.layers.Dense(4, name="bottleneck_layer"),
            tf.keras.layers.Dense(2, name="output_layer"),
        ]
    )
    profile = profile_keras_model(model)
    assert any(w.category == "extreme_bottleneck" for w in profile.warnings)
    bottleneck_warn = next(w for w in profile.warnings if w.category == "extreme_bottleneck")
    assert bottleneck_warn.layer_name == "bottleneck_layer"


def test_output_layer_compression_not_flagged_as_bottleneck():
    """Tests that ordinary compression into final classifier head is not flagged as bottleneck."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(128,)),
            tf.keras.layers.Dense(128, name="feature_layer"),
            tf.keras.layers.Dense(10, activation="softmax", name="output_classes"),
        ]
    )
    profile = profile_keras_model(model)
    # Output layer compression (128 -> 10) must not be flagged
    assert not any(w.category == "extreme_bottleneck" for w in profile.warnings)


def test_profile_keras_model_zero_trainable_warning():
    """Tests warning raised when model contains parameters but all are frozen."""
    model = tf.keras.Sequential([tf.keras.layers.Input(shape=(10,)), tf.keras.layers.Dense(32)])
    model.trainable = False
    profile = profile_keras_model(model)
    assert any(w.category == "zero_trainable" for w in profile.warnings)


def test_profile_keras_model_parameter_concentration():
    """Tests warning raised when a single layer holds >=85% of total model parameters."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(10,)),
            tf.keras.layers.Dense(2, name="small_layer_1"),
            tf.keras.layers.Dense(1024, name="huge_concentrated_layer"),
            tf.keras.layers.Dropout(0.2, name="drop_layer"),
        ]
    )
    profile = profile_keras_model(model)
    assert any(w.category == "parameter_concentration" for w in profile.warnings)
    warn = next(w for w in profile.warnings if w.category == "parameter_concentration")
    assert warn.layer_name == "huge_concentrated_layer"


def test_profile_model_service_not_found(db_session: Session):
    """Tests 404 response when profiling a non-existent model ID."""
    body, status_code = profile_model_service(db_session, model_id=99999)
    assert status_code == 404
    assert body["success"] is False
    assert "Model not found" in body["message"]


def test_profile_model_service_missing_architecture_file_404(db_session: Session):
    """Tests 404 response when DB record exists but model architecture file is missing on disk."""
    model_name = "missing_arch_test_model"
    model_record = ModelBasic(model_name=model_name, model_type=1, epochs=5, batch_size=32)
    db_session.add(model_record)
    db_session.commit()
    db_session.refresh(model_record)

    body, status_code = profile_model_service(db_session, model_id=model_record.id)
    assert status_code == 404
    assert body["success"] is False
    assert "Model architecture file not found" in body["message"]


def test_profile_model_service_and_api(db_session: Session, client: TestClient):
    """Tests end-to-end service and GET endpoint execution using validated model file paths."""
    model_name = "test_profiler_model"
    model = tf.keras.Sequential([tf.keras.layers.Input(shape=(8,)), tf.keras.layers.Dense(16, name="d1")])
    model_path = _validate_model_path(model_name)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "w", encoding="utf-8") as f:
        f.write(model.to_json())

    try:
        model_record = ModelBasic(model_name=model_name, model_type=1, epochs=10, batch_size=32)
        db_session.add(model_record)
        db_session.commit()
        db_session.refresh(model_record)

        body, status = profile_model_service(db_session, model_id=model_record.id)
        assert status == 200
        assert body["success"] is True
        assert body["data"]["total_params"] == (8 * 16 + 16)

        # Valid batch_size
        resp = client.get(f"/api/v1/model/{model_record.id}/profile?batch_size=64")
        assert resp.status_code == 200
        assert resp.json()["success"] is True

        # Batch size validation (ge=1, le=1024)
        resp_invalid_low = client.get(f"/api/v1/model/{model_record.id}/profile?batch_size=0")
        assert resp_invalid_low.status_code == 422

        resp_invalid_high = client.get(f"/api/v1/model/{model_record.id}/profile?batch_size=2000")
        assert resp_invalid_high.status_code == 422
    finally:
        if os.path.exists(model_path):
            os.remove(model_path)


def test_profile_keras_model_invalid_batch_size_raises():
    """Tests that profile_keras_model rejects non-positive batch_size values."""
    import pytest

    model = tf.keras.Sequential([tf.keras.layers.Input(shape=(4,)), tf.keras.layers.Dense(2)])
    with pytest.raises(ValueError, match="batch_size must be at least 1"):
        profile_keras_model(model, batch_size=0)


def test_profile_keras_model_multi_output_list_shape_activation_memory():
    """Tests that multi-output list shapes contribute to activation memory estimation."""
    from unittest.mock import MagicMock

    layer = MagicMock()
    layer.name = "split_layer"
    layer.__class__.__name__ = "Lambda"
    layer.count_params.return_value = 0
    layer.trainable_weights = []
    layer.non_trainable_weights = []
    layer.output_shape = [(None, 256), (None, 256)]

    fake_model = MagicMock()
    fake_model.layers = [layer]
    fake_model.name = "multi_out"

    profile = profile_keras_model(fake_model, batch_size=64)
    # 64 * 256 * 2 outputs * 4 bytes = 131072 bytes (~0.125 MB)
    assert profile.estimated_activation_memory_mb > 0
    assert profile.layers[0].output_shape == [[None, 256], [None, 256]]


def test_profile_model_service_invalid_batch_and_corrupted_json_400(db_session: Session):
    """Tests 400 responses for invalid batch_size and corrupted model JSON."""
    model_name = "corrupted_json_test_model"
    model_path = _validate_model_path(model_name)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "w", encoding="utf-8") as f:
        f.write("{not valid keras json")

    try:
        model_record = ModelBasic(model_name=model_name, model_type=1, epochs=5, batch_size=32)
        db_session.add(model_record)
        db_session.commit()
        db_session.refresh(model_record)

        body_batch, status_batch = profile_model_service(db_session, model_id=model_record.id, batch_size=0)
        assert status_batch == 400
        assert body_batch["success"] is False

        body_json, status_json = profile_model_service(db_session, model_id=model_record.id, batch_size=32)
        assert status_json == 400
        assert body_json["success"] is False
        assert "Invalid model architecture JSON" in body_json["message"]
    finally:
        if os.path.exists(model_path):
            os.remove(model_path)


def test_profiler_validate_model_path_blocks_traversal_and_root(monkeypatch, tmp_path):
    """Tests that model_profiler._validate_model_path rejects traversal and the base directory itself."""
    import pytest

    from app.services import model_profiler

    monkeypatch.setattr(model_profiler, "MODEL_GENERATION_LOCATION", str(tmp_path))
    monkeypatch.setattr(model_profiler, "MODEL_GENERATION_TYPE", "")

    with pytest.raises(ValueError, match="escapes model directory"):
        model_profiler._validate_model_path(".")

    with pytest.raises(ValueError, match="escapes model directory"):
        model_profiler._validate_model_path("../outside")


def test_profile_model_service_validates_batch_size_before_db_lookup(db_session: Session):
    """Invalid batch_size returns 400 even when the model does not exist."""
    body, status_code = profile_model_service(db_session, model_id=99999, batch_size=0)
    assert status_code == 400
    assert body["success"] is False
    assert "batch_size" in body["message"]


def test_profile_model_service_rejects_symlink_file(db_session: Session, monkeypatch, tmp_path):
    """Real symlink inside the model directory pointing to a valid JSON file returns 404."""
    import pytest

    from app.services import model_profiler

    model_name = "symlink_profile_model"
    monkeypatch.setattr(model_profiler, "MODEL_GENERATION_LOCATION", str(tmp_path))
    monkeypatch.setattr(model_profiler, "MODEL_GENERATION_TYPE", ".json")

    real_file = tmp_path / "real_target.json"
    real_file.write_text('{"class_name": "Sequential"}', encoding="utf-8")
    symlink_path = tmp_path / f"{model_name}.json"
    try:
        symlink_path.symlink_to(real_file)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows symlink privilege not available")
        raise

    model_record = ModelBasic(model_name=model_name, model_type=1, epochs=5, batch_size=32)
    db_session.add(model_record)
    db_session.commit()
    db_session.refresh(model_record)

    body, status_code = profile_model_service(db_session, model_id=model_record.id, batch_size=32)
    assert status_code == 404
    assert body["success"] is False
