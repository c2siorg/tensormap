"""Tests for model rename endpoint and service."""

from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlmodel import Session

from app.models.ml import ModelBasic


def test_rename_model_updates_db_and_json_file(client: TestClient, db_session: Session, tmp_path):
    old_name = f"old_{uuid4().hex[:8]}"
    new_name = f"new_{uuid4().hex[:8]}"
    model = ModelBasic(model_name=old_name, optimizer="adam", epochs=5)
    db_session.add(model)
    db_session.commit()
    db_session.refresh(model)

    json_dir = tmp_path / "json-model"
    json_dir.mkdir()
    (json_dir / f"{old_name}.json").write_text('{"class_name": "Sequential"}', encoding="utf-8")

    with patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(json_dir)):
        resp = client.patch(f"/api/v1/model/{model.id}/rename", json={"new_name": new_name})

    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data == {"id": model.id, "old_name": old_name, "model_name": new_name}
    assert not (json_dir / f"{old_name}.json").exists()
    assert (json_dir / f"{new_name}.json").is_file()

    db_session.refresh(model)
    assert model.model_name == new_name


def test_rename_model_error_cases(client: TestClient, db_session: Session):
    m1 = ModelBasic(model_name=f"m1_{uuid4().hex[:8]}")
    m2 = ModelBasic(model_name=f"m2_{uuid4().hex[:8]}")
    db_session.add(m1)
    db_session.add(m2)
    db_session.commit()
    db_session.refresh(m1)
    db_session.refresh(m2)

    # 409 conflict when renaming to an existing model's name
    assert client.patch(f"/api/v1/model/{m1.id}/rename", json={"new_name": m2.model_name}).status_code == 409

    # 404 when model_id does not exist
    assert client.patch("/api/v1/model/9999999/rename", json={"new_name": "valid_name"}).status_code == 404

    # 400 for path traversal, 422 for blank name
    assert client.patch(f"/api/v1/model/{m1.id}/rename", json={"new_name": "../escape"}).status_code == 400
    assert client.patch(f"/api/v1/model/{m1.id}/rename", json={"new_name": "   "}).status_code == 422
