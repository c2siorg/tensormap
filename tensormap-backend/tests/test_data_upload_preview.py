"""Tests for CSV dataset preview endpoint and service."""

from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlmodel import Session

from app.models.data import DataFile


def test_preview_csv_returns_sanitized_rows_and_bounds(client: TestClient, db_session: Session, tmp_path):
    file_id = uuid4()
    disk_name = f"{file_id}.csv"
    csv_path = tmp_path / disk_name
    csv_path.write_text("a,b,label\n1,2.5,yes\n,inf,no\n3,-inf,yes\n4,5.0,no\n", encoding="utf-8")

    db_session.add(
        DataFile(
            id=file_id,
            file_name="sample",
            file_type="csv",
            disk_name=disk_name,
            columns=["a", "b", "label"],
            row_count=4,
        )
    )
    db_session.commit()

    with patch("app.services.data_upload.get_settings") as ms:
        ms.return_value.upload_folder = str(tmp_path)
        resp = client.get(f"/api/v1/data/upload/file/{file_id}/preview?rows=2")

    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["file_name"] == "sample"
    assert data["columns"] == ["a", "b", "label"]
    assert data["total_rows"] == 4
    assert data["preview_rows"] == 2
    assert data["rows"] == [
        {"a": 1.0, "b": 2.5, "label": "yes"},
        {"a": None, "b": None, "label": "no"},
    ]


def test_preview_csv_error_cases(client: TestClient, db_session: Session, tmp_path):
    # 404 for unknown file
    assert client.get(f"/api/v1/data/upload/file/{uuid4()}/preview").status_code == 404

    # 422 for out-of-bounds rows query parameter
    assert client.get(f"/api/v1/data/upload/file/{uuid4()}/preview?rows=0").status_code == 422
    assert client.get(f"/api/v1/data/upload/file/{uuid4()}/preview?rows=101").status_code == 422

    # 400 for non-CSV (zip) dataset
    zip_id = uuid4()
    db_session.add(DataFile(id=zip_id, file_name="imgs", file_type="zip", disk_name=f"{zip_id}.zip"))
    db_session.commit()
    assert client.get(f"/api/v1/data/upload/file/{zip_id}/preview").status_code == 400

    # 400 for path traversal disk_name
    trav_id = uuid4()
    db_session.add(DataFile(id=trav_id, file_name="bad", file_type="csv", disk_name="../secret.csv"))
    db_session.commit()
    with patch("app.services.data_upload.get_settings") as ms:
        ms.return_value.upload_folder = str(tmp_path)
        assert client.get(f"/api/v1/data/upload/file/{trav_id}/preview").status_code == 400
