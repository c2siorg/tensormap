"""Tests for portable model template export and import endpoints."""

import json
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine
from sqlmodel.pool import StaticPool

from app.database import get_db
from app.main import app
from app.models.data import DataFile
from app.models.ml import ModelBasic
from app.models.project import Project
from app.services.deep_learning import export_model_template_service, import_model_template_service
from app.shared.enums import ProblemType


def _valid_ir() -> dict:
    return {
        "nodes": [
            {
                "id": "n1",
                "node_params": {"layer_type": "input", "shape": [4]},
                "position": {"x": 0.0, "y": 0.0},
                "input_node_ids": [],
            },
            {
                "id": "n2",
                "node_params": {"layer_type": "dense", "units": 8, "activation": "relu"},
                "position": {"x": 100.0, "y": 0.0},
                "input_node_ids": ["n1"],
            },
        ],
        "edges": [{"id": "e1", "source_id": "n1", "target_id": "n2"}],
    }


@pytest.fixture()
def db_engine():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)
    return engine


@pytest.fixture()
def seeded(db_engine):
    with Session(db_engine) as session:
        proj_a = Project(name="Source Project")
        proj_b = Project(name="Target Project")
        session.add_all([proj_a, proj_b])
        session.commit()
        session.refresh(proj_a)
        session.refresh(proj_b)

        data_file = DataFile(
            file_name="data.csv",
            disk_name=f"{uuid.uuid4()}.csv",
            file_type="csv",
            project_id=proj_a.id,
        )
        session.add(data_file)
        session.commit()
        session.refresh(data_file)

        model = ModelBasic(
            model_name="portable_mlp",
            project_id=proj_a.id,
            file_id=data_file.id,
            model_type=ProblemType.CLASSIFICATION,
            target_field="label",
            training_split=80.0,
            optimizer="adam",
            metric="accuracy",
            epochs=15,
            batch_size=32,
            loss="sparse_categorical_crossentropy",
            class_weight_mode="balanced",
            graph_json={"nodes": [{"id": "n1", "type": "input"}], "edges": []},
            graph_ir=_valid_ir(),
        )
        session.add(model)
        session.commit()
        session.refresh(model)
        return {"model_id": model.id, "proj_a_id": proj_a.id, "proj_b_id": proj_b.id}


def test_export_and_import_roundtrip_via_api(db_engine, seeded):
    """Exporting a model template strips project-specific bindings and round-trips into another project."""

    def override_get_db():
        with Session(db_engine) as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    try:
        client = TestClient(app)

        # Standard JSON envelope export
        export_resp = client.get(f"/api/v1/model/{seeded['model_id']}/export-template")
        assert export_resp.status_code == 200
        template = export_resp.json()["data"]
        assert template["schema_version"] == "1.0"
        assert template["model_name"] == "portable_mlp"
        assert template["model_type"] == ProblemType.CLASSIFICATION
        assert "file_id" not in template["training_config"]
        assert "target_field" not in template["training_config"]
        assert template["training_config"]["optimizer"] == "adam"
        assert template["training_config"]["epochs"] == 15

        # Attachment download export
        dl_resp = client.get(f"/api/v1/model/{seeded['model_id']}/export-template?download=true")
        assert dl_resp.status_code == 200
        assert 'filename="portable_mlp.tensormap.json"' in dl_resp.headers["content-disposition"]
        assert json.loads(dl_resp.content)["schema_version"] == "1.0"

        # Import into Project B under a new name
        import_resp = client.post(
            "/api/v1/model/import-template",
            json={
                "model_name": "imported_mlp",
                "project_id": str(seeded["proj_b_id"]),
                "schema_version": template["schema_version"],
                "model_type": template["model_type"],
                "graph_json": template["graph_json"],
                "graph_ir": template["graph_ir"],
                "training_config": template["training_config"],
            },
        )
        assert import_resp.status_code == 201
        created = import_resp.json()["data"]
        assert created["model_name"] == "imported_mlp"
        assert created["project_id"] == str(seeded["proj_b_id"])

        with Session(db_engine) as session:
            saved = session.get(ModelBasic, created["id"])
            assert saved is not None
            assert saved.file_id is None
            assert saved.target_field is None
            assert saved.optimizer == "adam"
            assert saved.epochs == 15
            assert saved.class_weight_mode == "balanced"
    finally:
        app.dependency_overrides.clear()


def test_export_model_template_404_when_missing(db_engine):
    with Session(db_engine) as session:
        body, status = export_model_template_service(session, 99999)
    assert status == 404
    assert body["success"] is False


def test_import_model_template_validation_errors(db_engine, seeded):
    with Session(db_engine) as session:
        _, s_ver = import_model_template_service(
            session, model_name="m_ver", schema_version="9.9", graph_ir=_valid_ir()
        )
        assert s_ver == 400

        _, s_name = import_model_template_service(session, model_name="../bad", graph_ir=_valid_ir())
        assert s_name == 400

        _, s_empty = import_model_template_service(session, model_name="m_empty")
        assert s_empty == 400

        _, s_bad_ir = import_model_template_service(session, model_name="m_bad_ir", graph_ir={"nodes": "nope"})
        assert s_bad_ir == 400

        _, s_dup = import_model_template_service(session, model_name="portable_mlp", graph_ir=_valid_ir())
        assert s_dup == 409

        _, s_proj = import_model_template_service(
            session, model_name="m_proj", project_id=uuid.uuid4(), graph_ir=_valid_ir()
        )
        assert s_proj == 404
