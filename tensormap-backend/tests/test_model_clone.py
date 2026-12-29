"""Tests for model cloning service and POST /api/v1/model/{model_id}/clone."""

import json
import uuid
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine, select
from sqlmodel.pool import StaticPool

from app.database import get_db
from app.main import app
from app.models.data import DataFile
from app.models.ml import ModelBasic, ModelConfigs
from app.models.project import Project
from app.models.training_job import TrainingJob, TrainingStatus
from app.services.deep_learning import clone_model_service
from app.shared.enums import ProblemType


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
def seeded_data(db_engine):
    with Session(db_engine) as session:
        proj_a = Project(name="Project A")
        proj_b = Project(name="Project B")
        session.add_all([proj_a, proj_b])
        session.commit()
        session.refresh(proj_a)
        session.refresh(proj_b)

        data_file = DataFile(
            file_name="iris.csv",
            disk_name=f"{uuid.uuid4()}.csv",
            file_type="csv",
            project_id=proj_a.id,
        )
        session.add(data_file)
        session.commit()
        session.refresh(data_file)

        model = ModelBasic(
            model_name="baseline_mlp",
            project_id=proj_a.id,
            file_id=data_file.id,
            model_type=ProblemType.CLASSIFICATION,
            target_field="species",
            training_split=80.0,
            optimizer="adam",
            metric="accuracy",
            epochs=10,
            batch_size=32,
            loss="sparse_categorical_crossentropy",
            class_weight_mode="balanced",
            graph_json={"nodes": [{"id": "n1", "type": "input"}], "edges": []},
            graph_ir={"version": "1.0", "layers": [{"id": "n1", "type": "input"}]},
        )
        session.add(model)
        session.commit()
        session.refresh(model)

        cfg1 = ModelConfigs(parameter="nodes_0_id", value="n1", model_id=model.id)
        cfg2 = ModelConfigs(parameter="nodes_0_type", value="input", model_id=model.id)
        cfg_meta_name = ModelConfigs(parameter="model_name", value="baseline_mlp", model_id=model.id)
        cfg_code_proj = ModelConfigs(parameter="code.dataset.project_id", value=str(proj_a.id), model_id=model.id)
        cfg_code_file = ModelConfigs(parameter="code.dataset.file_id", value=str(data_file.id), model_id=model.id)
        cfg_code_epochs = ModelConfigs(parameter="code.dl_model.epochs", value="10", model_id=model.id)
        job = TrainingJob(
            id="job-source-1",
            model_id=model.id,
            status=TrainingStatus.COMPLETED,
            hyperparams={"epochs": 10},
        )
        session.add_all([cfg1, cfg2, cfg_meta_name, cfg_code_proj, cfg_code_file, cfg_code_epochs, job])
        session.commit()

        return {
            "model_id": model.id,
            "proj_a_id": proj_a.id,
            "proj_b_id": proj_b.id,
            "file_id": data_file.id,
        }


def test_clone_model_same_project_copies_config_and_file(db_engine, seeded_data, tmp_path):
    """Cloning into the same project copies metadata, ModelConfigs, and the JSON file, not jobs."""
    src_file = tmp_path / "baseline_mlp.json"
    src_file.write_text(json.dumps({"class_name": "Functional"}))

    with (
        Session(db_engine) as session,
        patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(tmp_path) + "/"),
        patch("app.services.deep_learning.MODEL_GENERATION_TYPE", ".json"),
    ):
        body, status = clone_model_service(
            session,
            model_id=seeded_data["model_id"],
            model_name="baseline_mlp_v2",
        )

        assert status == 201
        assert body["success"] is True
        data = body["data"]
        assert data["model_name"] == "baseline_mlp_v2"
        assert data["source_model_id"] == seeded_data["model_id"]
        assert data["source_model_name"] == "baseline_mlp"
        assert data["project_id"] == str(seeded_data["proj_a_id"])
        assert data["copied_configs_count"] == 3
        assert data["copied_model_file"] is True

        cloned = session.get(ModelBasic, data["id"])
        assert cloned is not None
        assert cloned.file_id == seeded_data["file_id"]
        assert cloned.target_field == "species"
        assert cloned.training_split == 80.0
        assert cloned.optimizer == "adam"
        assert cloned.metric == "accuracy"
        assert cloned.epochs == 10
        assert cloned.batch_size == 32
        assert cloned.loss == "sparse_categorical_crossentropy"
        assert cloned.class_weight_mode == "balanced"
        assert cloned.graph_json == {"nodes": [{"id": "n1", "type": "input"}], "edges": []}
        assert cloned.graph_ir == {"version": "1.0", "layers": [{"id": "n1", "type": "input"}]}

        cloned_configs = {
            c.parameter: c.value
            for c in session.exec(select(ModelConfigs).where(ModelConfigs.model_id == cloned.id)).all()
        }
        assert cloned_configs == {
            "nodes_0_id": "n1",
            "nodes_0_type": "input",
            "model_name": "baseline_mlp_v2",
        }

        cloned_jobs = session.exec(select(TrainingJob).where(TrainingJob.model_id == cloned.id)).all()
        assert cloned_jobs == []

    dst_file = tmp_path / "baseline_mlp_v2.json"
    assert dst_file.exists()
    assert json.loads(dst_file.read_text()) == {"class_name": "Functional"}


def test_clone_model_architecture_only(db_engine, seeded_data, tmp_path):
    """Cloning with include_training_config=False omits hyperparameters and dataset bindings."""
    (tmp_path / "baseline_mlp.json").write_text(json.dumps({"class_name": "Functional"}))
    with (
        Session(db_engine) as session,
        patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(tmp_path) + "/"),
        patch("app.services.deep_learning.MODEL_GENERATION_TYPE", ".json"),
    ):
        body, status = clone_model_service(
            session,
            model_id=seeded_data["model_id"],
            model_name="arch_only",
            include_training_config=False,
        )

        assert status == 201
        cloned = session.get(ModelBasic, body["data"]["id"])
        assert cloned.graph_json is not None
        assert cloned.graph_ir is not None
        assert cloned.file_id is None
        assert cloned.target_field is None
        assert cloned.training_split is None
        assert cloned.optimizer is None
        assert cloned.metric is None
        assert cloned.epochs is None
        assert cloned.batch_size is None
        assert cloned.loss is None
        assert cloned.class_weight_mode is None


def test_clone_model_cross_project_clears_dataset_binding(db_engine, seeded_data, tmp_path):
    """Cloning to another project clears file_id, target_field, and training_split."""
    (tmp_path / "baseline_mlp.json").write_text(json.dumps({"class_name": "Functional"}))
    with (
        Session(db_engine) as session,
        patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(tmp_path) + "/"),
        patch("app.services.deep_learning.MODEL_GENERATION_TYPE", ".json"),
    ):
        body, status = clone_model_service(
            session,
            model_id=seeded_data["model_id"],
            model_name="cross_proj_clone",
            project_id=seeded_data["proj_b_id"],
        )

        assert status == 201
        cloned = session.get(ModelBasic, body["data"]["id"])
        assert cloned.project_id == seeded_data["proj_b_id"]
        assert cloned.file_id is None
        assert cloned.target_field is None
        assert cloned.training_split is None
        assert cloned.optimizer == "adam"
        assert cloned.epochs == 10


def test_clone_model_error_cases(db_engine, seeded_data, tmp_path):
    """Verify 404 (missing model/project), 400 (invalid name), and 409 (duplicate name)."""
    with (
        Session(db_engine) as session,
        patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(tmp_path) + "/"),
        patch("app.services.deep_learning.MODEL_GENERATION_TYPE", ".json"),
    ):
        _, status_404 = clone_model_service(session, model_id=99999, model_name="new_name")
        assert status_404 == 404

        _, status_bad = clone_model_service(session, model_id=seeded_data["model_id"], model_name="../bad")
        assert status_bad == 400

        _, status_dup = clone_model_service(session, model_id=seeded_data["model_id"], model_name="baseline_mlp")
        assert status_dup == 409

        _, status_proj = clone_model_service(
            session,
            model_id=seeded_data["model_id"],
            model_name="valid_clone",
            project_id=uuid.uuid4(),
        )
        assert status_proj == 404


def test_clone_model_rejects_symlink_source_file(db_engine, seeded_data, tmp_path):
    """When the source model JSON path is a real symlink, cloning fails without copying or inserting a DB row."""
    real_target = tmp_path / "real_target.json"
    real_target.write_text(json.dumps({"class_name": "Functional"}))
    src_link = tmp_path / "baseline_mlp.json"
    try:
        src_link.symlink_to(real_target)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Symlink creation requires elevated privileges on Windows")
        raise

    with (
        Session(db_engine) as session,
        patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(tmp_path) + "/"),
        patch("app.services.deep_learning.MODEL_GENERATION_TYPE", ".json"),
    ):
        body, status = clone_model_service(
            session,
            model_id=seeded_data["model_id"],
            model_name="symlink_safe",
        )
        assert session.exec(select(ModelBasic).where(ModelBasic.model_name == "symlink_safe")).first() is None

    assert status == 400
    assert body["success"] is False
    assert "symbolic link" in body["message"].lower()
    assert not (tmp_path / "symlink_safe.json").exists()


def test_clone_model_fails_when_source_json_missing(db_engine, seeded_data, tmp_path):
    """Missing source model JSON fails with 404 and does not create a DB row."""
    with (
        Session(db_engine) as session,
        patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(tmp_path) + "/"),
        patch("app.services.deep_learning.MODEL_GENERATION_TYPE", ".json"),
    ):
        body, status = clone_model_service(
            session,
            model_id=seeded_data["model_id"],
            model_name="missing_src_clone",
        )
        assert session.exec(select(ModelBasic).where(ModelBasic.model_name == "missing_src_clone")).first() is None

    assert status == 404
    assert body["success"] is False
    assert not (tmp_path / "missing_src_clone.json").exists()


def test_clone_model_fails_when_json_write_fails(db_engine, seeded_data, tmp_path):
    """Failure staging/writing the cloned JSON fails the request and leaves no DB row."""
    (tmp_path / "baseline_mlp.json").write_text(json.dumps({"class_name": "Functional"}))
    with (
        Session(db_engine) as session,
        patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(tmp_path) + "/"),
        patch("app.services.deep_learning.MODEL_GENERATION_TYPE", ".json"),
        patch("app.services.deep_learning.tempfile.NamedTemporaryFile", side_effect=OSError("disk full")),
    ):
        body, status = clone_model_service(
            session,
            model_id=seeded_data["model_id"],
            model_name="write_fail_clone",
        )
        assert session.exec(select(ModelBasic).where(ModelBasic.model_name == "write_fail_clone")).first() is None

    assert status == 400
    assert body["success"] is False
    assert not (tmp_path / "write_fail_clone.json").exists()


def test_clone_model_endpoint_via_client(db_engine, seeded_data, tmp_path):
    """POST /api/v1/model/{model_id}/clone creates a clone and returns 201."""
    (tmp_path / "baseline_mlp.json").write_text(json.dumps({"class_name": "Functional"}))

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
            resp = client.post(
                f"/api/v1/model/{seeded_data['model_id']}/clone",
                json={"model_name": "api_cloned_model"},
            )

        assert resp.status_code == 201
        payload = resp.json()
        assert payload["success"] is True
        assert payload["data"]["model_name"] == "api_cloned_model"
        assert payload["data"]["source_model_id"] == seeded_data["model_id"]
    finally:
        app.dependency_overrides.clear()
