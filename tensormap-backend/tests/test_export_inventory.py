"""Tests for export artifact inventory and cleanup endpoints."""

from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob, TrainingStatus
from app.services.model_export import get_export_inventory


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
        assert not export_dir.exists()

        # Second delete returns deleted=False gracefully
        del_resp2 = client.delete(f"/api/v1/model/export/{job_id}")
        assert del_resp2.status_code == 200
        assert del_resp2.json()["data"]["deleted"] is False


def test_export_inventory_and_delete_404_for_missing_job(client: TestClient):
    missing_id = str(uuid4())
    assert client.get(f"/api/v1/model/export/{missing_id}/inventory").status_code == 404
    assert client.delete(f"/api/v1/model/export/{missing_id}").status_code == 404
