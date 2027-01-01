"""Tests for Training Run Reproducibility Metadata (Issue #520)."""

import os
import uuid as uuid_pkg

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from app.models.data import DataFile
from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob, TrainingStatus
from app.services.reproducibility import (
    capture_reproducibility_snapshot,
    compute_file_fingerprint,
    get_runtime_environment,
)
from app.services.training_service import create_training_job
from app.shared.enums import ProblemType

BASE = "/api/v1/model"


def test_compute_file_fingerprint_deterministic(tmp_path):
    """Identical file contents must produce identical deterministic SHA-256 fingerprints."""
    file1 = tmp_path / "file1.csv"
    file2 = tmp_path / "file2.csv"
    file3 = tmp_path / "file3.csv"

    content = b"feature1,feature2,target\n1.0,2.0,0\n3.0,4.0,1\n"
    file1.write_bytes(content)
    file2.write_bytes(content)
    file3.write_bytes(b"different,content\n1,2\n")

    fp1 = compute_file_fingerprint(str(file1))
    fp2 = compute_file_fingerprint(str(file2))
    fp3 = compute_file_fingerprint(str(file3))

    assert fp1 is not None
    assert fp1.startswith("sha256:")
    assert fp1 == fp2
    assert fp1 != fp3


def test_compute_file_fingerprint_directory(tmp_path):
    """Directory tree hashing must be deterministic regardless of file discovery order."""
    dir1 = tmp_path / "dir1"
    dir2 = tmp_path / "dir2"

    dir1.mkdir()
    dir2.mkdir()

    (dir1 / "b.txt").write_text("file b")
    (dir1 / "a.txt").write_text("file a")

    (dir2 / "a.txt").write_text("file a")
    (dir2 / "b.txt").write_text("file b")

    fp1 = compute_file_fingerprint(str(dir1))
    fp2 = compute_file_fingerprint(str(dir2))

    assert fp1 is not None
    assert fp1 == fp2


def test_compute_file_fingerprint_missing_file():
    """Non-existent file should gracefully return None without raising exceptions."""
    assert compute_file_fingerprint("/non/existent/path/here.csv") is None
    assert compute_file_fingerprint(None) is None


def test_get_runtime_environment_no_secrets():
    """Runtime environment returns expected versions and contains no env vars or tokens."""
    env_info = get_runtime_environment()
    assert "python_version" in env_info
    assert "platform" in env_info
    assert "libraries" in env_info
    assert "tensorflow" in env_info["libraries"]
    assert "numpy" in env_info["libraries"]
    assert "pandas" in env_info["libraries"]

    # Verify no arbitrary environment keys leaked
    assert "SECRET_KEY" not in env_info
    assert "DATABASE_URL" not in env_info
    assert "PATH" not in env_info


def test_capture_reproducibility_snapshot(db_session: Session, tmp_path, monkeypatch):
    """Snapshot accurately records dataset fingerprint, configuration, seed, and environment."""
    from app.config import get_settings

    upload_folder = str(tmp_path / "uploads")
    os.makedirs(upload_folder, exist_ok=True)
    monkeypatch.setattr(get_settings(), "upload_folder", upload_folder)

    # Create dummy data file
    disk_name = "iris_test.csv"
    data_path = os.path.join(upload_folder, disk_name)
    with open(data_path, "wb") as f:
        f.write(b"col1,col2,target\n1,2,0\n3,4,1\n")

    data_file = DataFile(
        file_name="iris.csv",
        file_type="csv",
        disk_name=disk_name,
        row_count=2,
    )
    db_session.add(data_file)
    db_session.commit()
    db_session.refresh(data_file)

    model = ModelBasic(
        model_name="reproducibility_test_model",
        file_id=data_file.id,
        model_type=ProblemType.CLASSIFICATION,
        target_field="target",
        optimizer="adam",
        metric="accuracy",
        loss="sparse_categorical_crossentropy",
        epochs=15,
        batch_size=16,
        training_split=80.0,
    )
    db_session.add(model)
    db_session.commit()
    db_session.refresh(model)

    snapshot = capture_reproducibility_snapshot(
        session=db_session,
        model=model,
        hyperparams={"lr": 0.005, "epochs": 20, "seed": 999},
    )

    assert snapshot["dataset"]["file_name"] == "iris.csv"
    assert snapshot["dataset"]["fingerprint"].startswith("sha256:")
    assert snapshot["dataset"]["row_count"] == 2
    assert snapshot["training_config"]["problem_type"] == "classification"
    assert snapshot["training_config"]["target_field"] == "target"
    assert snapshot["training_config"]["epochs"] == 20  # overridden by hyperparams
    assert snapshot["training_config"]["learning_rate"] == 0.005
    assert snapshot["random_seed"] == 999  # custom seed


def test_capture_reproducibility_snapshot_default_seeds(db_session: Session):
    """Default seeds are 42 for tabular and 123 for image classification."""
    model_tabular = ModelBasic(
        model_name="tabular_model",
        model_type=ProblemType.REGRESSION,
        target_field="price",
        optimizer="adam",
        metric="mse",
        loss="mean_squared_error",
    )
    model_image = ModelBasic(
        model_name="image_model",
        model_type=ProblemType.IMAGE_CLASSIFICATION,
        optimizer="adam",
        metric="accuracy",
        loss="sparse_categorical_crossentropy",
    )
    db_session.add(model_tabular)
    db_session.add(model_image)
    db_session.commit()

    snap_tabular = capture_reproducibility_snapshot(db_session, model_tabular)
    snap_image = capture_reproducibility_snapshot(db_session, model_image)

    assert snap_tabular["random_seed"] == 42
    assert snap_image["random_seed"] == 123


def test_capture_reproducibility_snapshot_seed_zero(db_session: Session):
    """Explicit random seed of 0 is preserved and not replaced by default."""
    model = ModelBasic(
        model_name="seed_zero_model",
        model_type=ProblemType.CLASSIFICATION,
        optimizer="adam",
        metric="accuracy",
        loss="sparse_categorical_crossentropy",
    )
    db_session.add(model)
    db_session.commit()

    snap = capture_reproducibility_snapshot(db_session, model, hyperparams={"seed": 0})
    assert snap["random_seed"] == 0


def test_capture_reproducibility_snapshot_default_learning_rate(db_session: Session):
    """When learning rate is unset in hyperparams, defaults to optimizer learning rate."""
    model_adam = ModelBasic(
        model_name="adam_model",
        model_type=ProblemType.CLASSIFICATION,
        optimizer="adam",
        metric="accuracy",
        loss="sparse_categorical_crossentropy",
    )
    model_sgd = ModelBasic(
        model_name="sgd_model",
        model_type=ProblemType.CLASSIFICATION,
        optimizer="sgd",
        metric="accuracy",
        loss="sparse_categorical_crossentropy",
    )
    db_session.add(model_adam)
    db_session.add(model_sgd)
    db_session.commit()

    snap_adam = capture_reproducibility_snapshot(db_session, model_adam)
    snap_sgd = capture_reproducibility_snapshot(db_session, model_sgd)

    assert snap_adam["training_config"]["learning_rate"] == 0.001
    assert snap_sgd["training_config"]["learning_rate"] == 0.01


def test_create_training_job_persists_reproducibility(db_session: Session):
    """create_training_job persists passed-in reproducibility snapshot metadata."""
    model = ModelBasic(
        model_name="job_repro_model",
        model_type=ProblemType.CLASSIFICATION,
        optimizer="adam",
        metric="accuracy",
        loss="sparse_categorical_crossentropy",
    )
    db_session.add(model)
    db_session.commit()
    db_session.refresh(model)

    snapshot = capture_reproducibility_snapshot(db_session, model, hyperparams={"epochs": 5})
    job = create_training_job(
        model_id=model.id,
        project_id=None,
        hyperparams={"epochs": 5},
        session=db_session,
        reproducibility=snapshot,
    )

    assert job.reproducibility is not None
    assert job.reproducibility["training_config"]["model_name"] == "job_repro_model"
    assert job.reproducibility["training_config"]["epochs"] == 5


def test_get_training_job_reproducibility_api(client: TestClient, db_session: Session):
    """GET /api/v1/model/training-job/{job_id}/reproducibility returns snapshot."""
    model = ModelBasic(
        model_name="api_repro_model",
        model_type=ProblemType.CLASSIFICATION,
        optimizer="adam",
        metric="accuracy",
        loss="sparse_categorical_crossentropy",
    )
    db_session.add(model)
    db_session.commit()
    db_session.refresh(model)

    snapshot = capture_reproducibility_snapshot(db_session, model, hyperparams={"epochs": 10})
    job = create_training_job(
        model_id=model.id,
        project_id=None,
        hyperparams={"epochs": 10},
        session=db_session,
        reproducibility=snapshot,
    )

    resp = client.get(f"{BASE}/training-job/{job.id}/reproducibility")
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["job_id"] == job.id
    assert data["has_snapshot"] is True
    assert data["reproducibility"]["training_config"]["model_name"] == "api_repro_model"

    # Also verify that GET /api/v1/model/training-job/{job_id} includes reproducibility
    detail_resp = client.get(f"{BASE}/training-job/{job.id}")
    assert detail_resp.status_code == 200
    detail_data = detail_resp.json()["data"]
    assert detail_data["reproducibility"] is not None


def test_get_training_job_reproducibility_legacy_fallback(client: TestClient, db_session: Session):
    """Legacy jobs without reproducibility snapshot return graceful fallback without errors."""
    model = ModelBasic(
        model_name="legacy_repro_model",
        model_type=ProblemType.CLASSIFICATION,
        optimizer="adam",
        metric="accuracy",
        loss="sparse_categorical_crossentropy",
    )
    db_session.add(model)
    db_session.commit()
    db_session.refresh(model)

    job_id = str(uuid_pkg.uuid4())
    legacy_job = TrainingJob(
        id=job_id,
        model_id=model.id,
        status=TrainingStatus.COMPLETED,
        reproducibility=None,
    )
    db_session.add(legacy_job)
    db_session.commit()

    resp = client.get(f"{BASE}/training-job/{job_id}/reproducibility")
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["job_id"] == job_id
    assert data["has_snapshot"] is False
    assert data["reproducibility"] is None


def test_get_training_job_reproducibility_not_found(client: TestClient):
    """Non-existent job ID returns 404."""
    resp = client.get(f"{BASE}/training-job/non-existent-uuid/reproducibility")
    assert resp.status_code == 404


def test_compute_file_fingerprint_skips_symlinks(tmp_path):
    """Directory fingerprinting skips symlink entries rather than hashing their targets."""
    data_dir = tmp_path / "dataset"
    data_dir.mkdir()
    (data_dir / "a.txt").write_text("hello")
    hash_without_links = compute_file_fingerprint(str(data_dir))

    secret = tmp_path / "secret.txt"
    secret.write_text("external_secret")
    try:
        # One link inside the dataset (only the islink check skips it) and one escaping it.
        os.symlink(data_dir / "a.txt", data_dir / "inside_link.txt")
        os.symlink(secret, data_dir / "outside_link.txt")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not supported on this platform")

    assert compute_file_fingerprint(str(data_dir)) == hash_without_links


def test_resolve_dataset_snapshot_blocks_traversal(db_session: Session, tmp_path, monkeypatch):
    """resolve_dataset_snapshot refuses to hash or stat files outside upload_folder."""
    from types import SimpleNamespace

    from app.models import DataFile
    from app.services.reproducibility import resolve_dataset_snapshot

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    secret = tmp_path / "secret.csv"
    secret.write_text("col1\n1\n")

    df = DataFile(
        file_name="secret.csv",
        disk_name="../secret.csv",
        file_type="csv",
        target_column="col1",
        row_count=1,
    )
    db_session.add(df)
    db_session.commit()
    db_session.refresh(df)

    monkeypatch.setattr(
        "app.services.reproducibility.get_settings",
        lambda: SimpleNamespace(upload_folder=str(upload_dir)),
    )
    snapshot = resolve_dataset_snapshot(db_session, df.id)
    assert snapshot is not None
    assert snapshot["fingerprint"] is None
    assert snapshot["file_size_bytes"] is None


def test_compute_file_fingerprint_rejects_symlink_target(tmp_path, monkeypatch):
    """Single-file fingerprinting returns None for symlinked paths."""
    import os

    from app.services.reproducibility import compute_file_fingerprint

    target = tmp_path / "data.csv"
    target.write_text("a,b\n1,2\n")
    orig_islink = os.path.islink
    monkeypatch.setattr(os.path, "islink", lambda p: str(p).endswith("data.csv") or orig_islink(p))
    assert compute_file_fingerprint(str(target)) is None


def test_resolve_dataset_snapshot_rejects_in_bounds_symlink(db_session: Session, tmp_path, monkeypatch):
    """resolve_dataset_snapshot checks islink on the unresolved path, even for in-bounds symlinks."""
    from types import SimpleNamespace

    from app.models import DataFile
    from app.services.reproducibility import resolve_dataset_snapshot

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    real_file = upload_dir / "real.csv"
    real_file.write_text("col1\n1\n")
    link_file = upload_dir / "linked.csv"
    try:
        os.symlink(real_file, link_file)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not supported on this platform")

    df = DataFile(
        file_name="linked.csv",
        disk_name="linked.csv",
        file_type="csv",
        target_column="col1",
        row_count=1,
    )
    db_session.add(df)
    db_session.commit()
    db_session.refresh(df)

    monkeypatch.setattr(
        "app.services.reproducibility.get_settings",
        lambda: SimpleNamespace(upload_folder=str(upload_dir)),
    )
    snapshot = resolve_dataset_snapshot(db_session, df.id)
    assert snapshot is not None
    assert snapshot["fingerprint"] is None
    assert snapshot["file_size_bytes"] is None


def test_compute_file_fingerprint_directory_separates_path_and_content(tmp_path):
    """Length-prefixed path and content boundaries prevent hash collisions between directory layouts."""
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "a").write_bytes(b"bc")
    (dir_b / "ab").write_bytes(b"c")

    assert compute_file_fingerprint(str(dir_a)) != compute_file_fingerprint(str(dir_b))
