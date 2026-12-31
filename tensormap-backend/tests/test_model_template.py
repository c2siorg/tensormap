"""Tests for portable model template export and import endpoints."""

import json
import uuid
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine
from sqlmodel.pool import StaticPool

from app.database import get_db
from app.main import app
from app.models.data import DataFile
from app.models.ml import ModelBasic
from app.models.project import Project
from app.services.deep_learning import (
    export_model_template_service,
    get_model_graph_service,
    import_model_template_service,
)
from app.shared.enums import ProblemType


def _valid_graph_json() -> dict:
    return {
        "nodes": [
            {"id": "n1", "type": "custominput", "data": {"params": {"shape": [4]}}, "position": {"x": 0.0, "y": 0.0}},
            {
                "id": "n2",
                "type": "customdense",
                "data": {"params": {"units": 8, "activation": "relu"}},
                "position": {"x": 100.0, "y": 0.0},
            },
        ],
        "edges": [{"id": "e1", "source": "n1", "target": "n2"}],
    }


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
            graph_json=_valid_graph_json(),
            graph_ir=_valid_ir(),
        )
        session.add(model)
        session.commit()
        session.refresh(model)
        return {"model_id": model.id, "proj_a_id": proj_a.id, "proj_b_id": proj_b.id}


def test_export_and_import_roundtrip_via_api(db_engine, seeded, tmp_path):
    """Exporting a model template strips project-specific bindings and round-trips into another project."""

    def override_get_db():
        with Session(db_engine) as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    try:
        client = TestClient(app)
        with (
            patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(tmp_path) + "/"),
            patch("app.services.deep_learning.MODEL_GENERATION_TYPE", ".json"),
        ):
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

            # Keras model JSON file must be written so training can run
            model_json_path = tmp_path / "imported_mlp.json"
            assert model_json_path.is_file()
            keras_cfg = json.loads(model_json_path.read_text(encoding="utf-8"))
            assert "class_name" in keras_cfg

            with Session(db_engine) as session:
                saved = session.get(ModelBasic, created["id"])
                assert saved is not None
                assert saved.file_id is None
                assert saved.target_field is None
                assert saved.optimizer == "adam"
                assert saved.epochs == 15
                assert saved.class_weight_mode == "balanced"

                graph_body, graph_status = get_model_graph_service(session, "imported_mlp")
                assert graph_status == 200
                assert graph_body["success"] is True
    finally:
        app.dependency_overrides.clear()


def test_import_model_template_graph_ir_only_can_be_loaded(db_engine, tmp_path):
    """A graph_ir-only template synthesizes graph_json and writes Keras JSON so it can be opened."""
    with (
        Session(db_engine) as session,
        patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(tmp_path) + "/"),
        patch("app.services.deep_learning.MODEL_GENERATION_TYPE", ".json"),
    ):
        body, status = import_model_template_service(
            session,
            model_name="ir_only_mlp",
            graph_ir=_valid_ir(),
        )
        assert status == 201
        assert (tmp_path / "ir_only_mlp.json").is_file()
        graph_body, graph_status = get_model_graph_service(session, "ir_only_mlp")
        assert graph_status == 200
        assert graph_body["success"] is True
        assert len(graph_body["data"]["graph"]["nodes"]) == 2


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

        # Cyclic IR rejected by _blocking_ir_errors
        cyclic_ir = _valid_ir()
        cyclic_ir["edges"].append({"id": "e2", "source_id": "n2", "target_id": "n1"})
        cyclic_ir["nodes"][0]["input_node_ids"] = ["n2"]
        _, s_cycle = import_model_template_service(session, model_name="m_cycle", graph_ir=cyclic_ir)
        assert s_cycle == 400

        # Invalid training_config rejected by TemplateTrainingConfig
        _, s_bad_opt = import_model_template_service(
            session, model_name="m_bad_opt", graph_ir=_valid_ir(), training_config={"optimizer": "bogus"}
        )
        assert s_bad_opt == 400

        _, s_neg_ep = import_model_template_service(
            session, model_name="m_neg_ep", graph_ir=_valid_ir(), training_config={"epochs": -5}
        )
        assert s_neg_ep == 400

        # Oversized graph_json rejected with 413
        huge_graph = {"nodes": [{"id": "n1", "type": "input", "pad": "x" * (600 * 1024)}], "edges": []}
        _, s_big = import_model_template_service(session, model_name="m_big", graph_json=huge_graph)
        assert s_big == 413


def test_export_model_template_rejects_model_without_graph(db_engine):
    with Session(db_engine) as session:
        empty_model = ModelBasic(model_name="no_graph_model")
        session.add(empty_model)
        session.commit()
        session.refresh(empty_model)

        body, status = export_model_template_service(session, empty_model.id)
    assert status == 400
    assert body["success"] is False


def test_import_model_template_rejects_mismatched_graph_json_and_ir(db_engine, tmp_path):
    """When both graph_ir and graph_json are supplied, junk or mismatched graph_json is rejected."""
    with (
        Session(db_engine) as session,
        patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(tmp_path) + "/"),
        patch("app.services.deep_learning.MODEL_GENERATION_TYPE", ".json"),
    ):
        body, status = import_model_template_service(
            session,
            model_name="mismatched_tpl",
            graph_ir=_valid_ir(),
            graph_json={"foo": 1},
        )
    assert status == 400
    assert body["success"] is False


def test_import_model_template_graph_json_only_and_ir_error_passthrough(db_engine, tmp_path):
    """graph_json-only imports work; IR-only shape mismatches return the real IR error."""
    with (
        Session(db_engine) as session,
        patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(tmp_path) + "/"),
        patch("app.services.deep_learning.MODEL_GENERATION_TYPE", ".json"),
    ):
        body, status = import_model_template_service(
            session,
            model_name="json_only_mlp",
            graph_json=_valid_graph_json(),
        )
        assert status == 201
        assert (tmp_path / "json_only_mlp.json").is_file()

        bad_shape_ir = {
            "nodes": [
                {
                    "id": "n1",
                    "node_params": {"layer_type": "input", "shape": [4]},
                    "position": {"x": 0.0, "y": 0.0},
                    "input_node_ids": [],
                },
                {
                    "id": "n2",
                    "node_params": {
                        "layer_type": "conv2d",
                        "filters": 8,
                        "kernel_size": [3, 3],
                        "activation": "relu",
                    },
                    "position": {"x": 100.0, "y": 0.0},
                    "input_node_ids": ["n1"],
                },
            ],
            "edges": [{"id": "e1", "source_id": "n1", "target_id": "n2"}],
        }
        err_body, err_status = import_model_template_service(
            session,
            model_name="bad_shape_ir",
            graph_ir=bad_shape_ir,
        )
        assert err_status == 400
        assert "no input layer" not in err_body["message"].lower()
