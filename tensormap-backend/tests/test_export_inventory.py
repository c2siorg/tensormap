"""Tests for export artifact inventory and cleanup endpoints."""

from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob, TrainingStatus
from app.services.model_export import clear_job_export_cache, delete_job_exports, get_export_inventory


def _seed_job(db_session: Session) -> str:
    model = ModelBasic(model_name=f"inv_model_{uuid4().hex[:6]}", graph_ir={})
    db_session.add(model)
    db_session.commit()
    db_session.refresh(model)

    job_id = str(uuid4())
    job = TrainingJob(id=job_id, model_id=model.id, status=TrainingStatus.COMPLETED, hyperparams={})
    db_session.add(job)
    db_session.commit()
    return job_id


def test_get_export_inventory_lists_artifacts(tmp_path):
    job_id = str(uuid4())
    export_dir = tmp_path / "exports" / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_bytes(b"12345")
    (export_dir / "my_model.tflite").write_bytes(b"1234567890")
    (export_dir / "my_model.savedmodel.zip").write_bytes(b"zip")

    with patch("app.services.model_export.EXPORTS_BASE", tmp_path / "exports"):
        inv = get_export_inventory(job_id)

    assert inv["directory_exists"] is True
    assert inv["total_files"] == 3
    assert inv["total_size_bytes"] == 18
    formats = {a["filename"]: a["format"] for a in inv["artifacts"]}
    assert formats == {
        "model.keras": "keras",
        "my_model.tflite": "tflite",
        "my_model.savedmodel.zip": "savedmodel",
    }
    expiries = {a["filename"]: a["expires_at"] for a in inv["artifacts"]}
    assert expiries["model.keras"] is None
    assert expiries["my_model.tflite"] is not None
    assert expiries["my_model.savedmodel.zip"] is not None


def test_get_export_inventory_blocks_traversal(tmp_path):
    with (
        patch("app.services.model_export.EXPORTS_BASE", tmp_path),
        pytest.raises(ValueError, match="Invalid job_id"),
    ):
        get_export_inventory("../escape")


def test_export_inventory_and_delete_endpoints(client: TestClient, db_session: Session, tmp_path):
    job_id = _seed_job(db_session)
    exports_base = tmp_path / "exports"
    export_dir = exports_base / job_id
    export_dir.mkdir(parents=True)
    (export_dir / "model.keras").write_bytes(b"keras-data")
    (export_dir / "model.onnx").write_bytes(b"onnx-data")

    with patch("app.services.model_export.EXPORTS_BASE", exports_base):
        inv_resp = client.get(f"/api/v1/model/export/{job_id}/inventory")
        assert inv_resp.status_code == 200
        inv_data = inv_resp.json()["data"]
        assert inv_data["total_files"] == 2
        assert inv_data["total_size_bytes"] == 19

        del_resp = client.delete(f"/api/v1/model/export/{job_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["data"]["deleted"] is True
        assert (export_dir / "model.keras").exists()
        assert not (export_dir / "model.onnx").exists()

        # Original model remains in inventory after cache cleanup
        inv_after = client.get(f"/api/v1/model/export/{job_id}/inventory")
        assert inv_after.status_code == 200
        assert [a["filename"] for a in inv_after.json()["data"]["artifacts"]] == ["model.keras"]

        # Second delete returns deleted=False gracefully (no cached artifacts left)
        del_resp2 = client.delete(f"/api/v1/model/export/{job_id}")
        assert del_resp2.status_code == 200
        assert del_resp2.json()["data"]["deleted"] is False
        assert (export_dir / "model.keras").exists()


def test_export_inventory_and_delete_404_for_missing_job(client: TestClient):
    missing_id = str(uuid4())
    assert client.get(f"/api/v1/model/export/{missing_id}/inventory").status_code == 404
    assert client.delete(f"/api/v1/model/export/{missing_id}").status_code == 404


def test_export_inventory_and_delete_reject_symlinked_job_dir(tmp_path):
    exports_base = tmp_path / "exports"
    exports_base.mkdir()
    real_target = exports_base / "other-job"
    real_target.mkdir()
    (real_target / "model.keras").write_bytes(b"real-data")

    linked_id = "linked-job"
    linked_dir = exports_base / linked_id
    try:
        linked_dir.symlink_to(real_target, target_is_directory=True)
        is_real_symlink = True
    except OSError:
        is_real_symlink = False

    def _fake_is_symlink(self: Path) -> bool:
        return self == linked_dir

    with patch("app.services.model_export.EXPORTS_BASE", exports_base):
        if is_real_symlink:
            for fn in (get_export_inventory, clear_job_export_cache, delete_job_exports):
                with pytest.raises(ValueError, match="Invalid job_id"):
                    fn(linked_id)
        else:
            with patch.object(Path, "is_symlink", _fake_is_symlink):
                for fn in (get_export_inventory, clear_job_export_cache, delete_job_exports):
                    with pytest.raises(ValueError, match="Invalid job_id"):
                        fn(linked_id)

    assert (real_target / "model.keras").exists()


def test_delete_export_cache_preserves_checkpoints_and_scratch_and_blocks_active_job(
    client: TestClient, db_session: Session, tmp_path
):
    job_id = _seed_job(db_session)
    exports_base = tmp_path / "exports"
    export_dir = exports_base / job_id
    checkpoints_dir = export_dir / "checkpoints"
    scratch_dir = export_dir / ".export-inflight"
    checkpoints_dir.mkdir(parents=True)
    scratch_dir.mkdir(parents=True)
    (checkpoints_dir / "epoch_001.weights.h5").write_bytes(b"ckpt")
    (scratch_dir / "partial.onnx").write_bytes(b"tmp")
    (export_dir / "model.keras").write_bytes(b"keras-data")
    (export_dir / "model.tflite").write_bytes(b"tflite-data")

    with patch("app.services.model_export.EXPORTS_BASE", exports_base):
        resp = client.delete(f"/api/v1/model/export/{job_id}")
        assert resp.status_code == 200
        assert resp.json()["data"]["deleted"] is True
        assert not (export_dir / "model.tflite").exists()
        assert (export_dir / "model.keras").exists()
        assert (checkpoints_dir / "epoch_001.weights.h5").exists()
        assert (scratch_dir / "partial.onnx").exists()

    running_model = ModelBasic(model_name=f"active_inv_{uuid4().hex[:6]}", graph_ir={})
    db_session.add(running_model)
    db_session.commit()
    db_session.refresh(running_model)
    running_job = TrainingJob(id=str(uuid4()), model_id=running_model.id, status=TrainingStatus.RUNNING, hyperparams={})
    db_session.add(running_job)
    db_session.commit()
    assert client.delete(f"/api/v1/model/export/{running_job.id}").status_code == 409
