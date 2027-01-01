"""Tests for the numeric outlier and anomaly profiler service and endpoint."""

import uuid
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient
from sqlmodel import Session

from app.models.data import DataFile
from app.models.project import Project
from app.services.outlier_profiler import profile_dataset_outliers


def _seed_csv(db_session: Session, tmp_path, df: pd.DataFrame, file_name: str = "data.csv") -> DataFile:
    project = Project(name=f"OutlierProj-{uuid.uuid4().hex[:6]}")
    db_session.add(project)
    db_session.commit()
    db_session.refresh(project)

    disk_name = f"outlier_{uuid.uuid4().hex[:8]}.csv"
    df.to_csv(tmp_path / disk_name, index=False)

    df_rec = DataFile(
        file_name=file_name,
        file_type="csv",
        disk_name=disk_name,
        project_id=project.id,
        row_count=len(df),
    )
    db_session.add(df_rec)
    db_session.commit()
    db_session.refresh(df_rec)
    return df_rec


def test_profile_dataset_outliers_detects_iqr_and_mad(db_session: Session, tmp_path):
    df = pd.DataFrame(
        {
            "clean_col": [10.0, 11.0, 10.5, 10.2, 9.8, 10.1, 10.4, 9.9, 10.3, 10.0],
            "noisy_col": [10.0, 10.1, 9.9, 10.2, 9.8, 10.0, 10.1, 9.9, 10.0, 500.0],
            "category": ["a", "b", "a", "b", "a", "b", "a", "b", "a", "b"],
        }
    )
    rec = _seed_csv(db_session, tmp_path, df)

    with patch("app.services.outlier_profiler.get_settings", return_value=SimpleNamespace(upload_folder=str(tmp_path))):
        body, status = profile_dataset_outliers(db_session, rec.id, method="both")

    assert status == 200
    assert body["success"] is True
    data = body["data"]
    assert data["numeric_columns_count"] == 2
    assert data["columns_with_outliers"] >= 1
    noisy = next(c for c in data["columns"] if c["column"] == "noisy_col")
    assert noisy["iqr_outlier_count"] == 1
    assert noisy["mad_outlier_count"] == 1
    assert noisy["outlier_count"] == 1
    assert noisy["severity"] == "high"


def test_profile_dataset_outliers_methods_and_guards(db_session: Session, tmp_path):
    df = pd.DataFrame({"x": [1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 100.0]})
    rec = _seed_csv(db_session, tmp_path, df)

    with patch("app.services.outlier_profiler.get_settings", return_value=SimpleNamespace(upload_folder=str(tmp_path))):
        body_iqr, st_iqr = profile_dataset_outliers(db_session, rec.id, method="iqr")
        assert st_iqr == 200
        assert body_iqr["data"]["columns"][0]["outlier_count"] >= 1

        body_bad_method, st_bad = profile_dataset_outliers(db_session, rec.id, method="invalid")  # type: ignore[arg-type]
        assert st_bad == 400
        assert body_bad_method["success"] is False

    body_404, st_404 = profile_dataset_outliers(db_session, uuid.uuid4())
    assert st_404 == 404
    assert body_404["success"] is False


def test_profile_dataset_outliers_blocks_traversal_and_non_csv(db_session: Session, tmp_path):
    zip_rec = DataFile(file_name="imgs.zip", file_type="zip", disk_name="imgs.zip")
    trav_rec = DataFile(file_name="evil.csv", file_type="csv", disk_name="../../secret.csv")
    db_session.add(zip_rec)
    db_session.add(trav_rec)
    db_session.commit()
    db_session.refresh(zip_rec)
    db_session.refresh(trav_rec)

    with patch("app.services.outlier_profiler.get_settings", return_value=SimpleNamespace(upload_folder=str(tmp_path))):
        _, st_zip = profile_dataset_outliers(db_session, zip_rec.id)
        assert st_zip == 400
        _, st_trav = profile_dataset_outliers(db_session, trav_rec.id)
        assert st_trav == 400


def test_outliers_endpoint_handles_extreme_finite_values(client: TestClient, db_session: Session, tmp_path):
    rec = _seed_csv(db_session, tmp_path, pd.DataFrame({"x": [-1e308, -1e308, 1e308, 1e308]}))
    with patch("app.services.outlier_profiler.get_settings", return_value=SimpleNamespace(upload_folder=str(tmp_path))):
        resp = client.get(f"/api/v1/data/process/{rec.id}/outliers")

    assert resp.status_code == 200
    column = resp.json()["data"]["columns"][0]
    assert column["iqr"] is None
    assert column["lower_fence"] is None and column["upper_fence"] is None
    assert column["median"] == 0
    assert column["mad"] == 1e308
    assert column["outlier_count"] == 0


def test_outliers_endpoint_200_and_422(client: TestClient, db_session: Session, tmp_path):
    df = pd.DataFrame({"val": [1.0, 1.1, 0.9, 1.0, 1.2, 0.8, 1.0, 50.0]})
    rec = _seed_csv(db_session, tmp_path, df)

    with patch("app.services.outlier_profiler.get_settings", return_value=SimpleNamespace(upload_folder=str(tmp_path))):
        resp = client.get(f"/api/v1/data/process/{rec.id}/outliers?method=iqr&iqr_multiplier=1.5")
    assert resp.status_code == 200
    assert resp.json()["success"] is True
    assert resp.json()["data"]["columns"][0]["column"] == "val"

    bad_resp = client.get(f"/api/v1/data/process/{rec.id}/outliers?iqr_multiplier=0")
    assert bad_resp.status_code == 422


def test_profile_dataset_outliers_rejects_non_finite_thresholds(db_session: Session):
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        b1, s1 = profile_dataset_outliers(db_session, uuid.uuid4(), iqr_multiplier=bad_val)
        assert s1 == 400 and b1["success"] is False
        b2, s2 = profile_dataset_outliers(db_session, uuid.uuid4(), z_threshold=bad_val)
        assert s2 == 400 and b2["success"] is False


def test_profile_dataset_outliers_blocks_symlinks(db_session: Session, tmp_path, monkeypatch):
    from pathlib import Path

    rec = _seed_csv(db_session, tmp_path, pd.DataFrame({"x": [1.0, 2.0, 3.0]}))
    orig_is_symlink = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == rec.disk_name or orig_is_symlink(self))

    with patch("app.services.outlier_profiler.get_settings", return_value=SimpleNamespace(upload_folder=str(tmp_path))):
        body, status = profile_dataset_outliers(db_session, rec.id)
    assert status == 400
    assert body["success"] is False


def test_profile_dataset_outliers_tiny_scale_bounds(db_session: Session, tmp_path):
    """Tiny-scale columns report non-zero quartiles and fences."""
    df = pd.DataFrame({"x": [1e-6, 2e-6, 3e-6, 1e-6, 2e-6, 1e-6, 3e-6, 100e-6]})
    rec = _seed_csv(db_session, tmp_path, df)

    with patch("app.services.outlier_profiler.get_settings", return_value=SimpleNamespace(upload_folder=str(tmp_path))):
        body, status = profile_dataset_outliers(db_session, rec.id, method="iqr")

    assert status == 200
    col = body["data"]["columns"][0]
    assert col["q1"] == 1e-6
    assert col["median"] == 2e-6
    assert col["upper_fence"] > 3e-6
    assert col["iqr_outlier_count"] == 1
    assert col["outlier_count"] == 1
