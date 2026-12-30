"""Tests for project duplication endpoint and service."""

from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlmodel import Session, select

from app.models.ml import ModelBasic
from app.models.project import Project


def test_duplicate_project_clones_metadata_models_and_json(client: TestClient, db_session: Session, tmp_path):
    project = Project(name="Original Project", description="Demo desc")
    db_session.add(project)
    db_session.commit()
    db_session.refresh(project)

    src_model_name = f"m_{uuid4().hex[:8]}"
    db_session.add(ModelBasic(model_name=src_model_name, project_id=project.id, optimizer="adam", epochs=5))
    db_session.commit()

    json_dir = tmp_path / "json-model"
    json_dir.mkdir()
    (json_dir / f"{src_model_name}.json").write_text('{"class_name": "Sequential"}', encoding="utf-8")

    with patch("app.services.project.MODEL_GENERATION_LOCATION", str(json_dir)):
        resp = client.post(f"/api/v1/project/{project.id}/duplicate", json={})

    assert resp.status_code == 201
    data = resp.json()["data"]
    assert data["name"] == "Original Project (Copy)"
    assert data["description"] == "Demo desc"
    assert data["cloned_models_count"] == 1
    assert (json_dir / f"{src_model_name}_copy.json").is_file()

    import uuid

    cloned_models = db_session.exec(select(ModelBasic).where(ModelBasic.project_id == uuid.UUID(data["id"]))).all()
    assert len(cloned_models) == 1
    assert cloned_models[0].model_name == f"{src_model_name}_copy"


def test_duplicate_project_without_models_and_error_cases(client: TestClient, db_session: Session):
    project = Project(name="No Models", description=None)
    db_session.add(project)
    db_session.commit()
    db_session.refresh(project)

    db_session.add(ModelBasic(model_name=f"skip_{uuid4().hex[:6]}", project_id=project.id))
    db_session.commit()

    resp = client.post(
        f"/api/v1/project/{project.id}/duplicate",
        json={"name": "Custom Clone", "include_models": False},
    )
    assert resp.status_code == 201
    data = resp.json()["data"]
    assert data["name"] == "Custom Clone"
    assert data["cloned_models_count"] == 0

    assert client.post(f"/api/v1/project/{uuid4()}/duplicate", json={}).status_code == 404
    assert client.post(f"/api/v1/project/{project.id}/duplicate", json={"name": "   "}).status_code == 422
