"""Tests for the learning rate saved on a model's training configuration."""

import pytest
from sqlmodel import Session

from app.models.data import DataFile
from app.models.ml import ModelBasic
from app.models.project import Project
from app.services.deep_learning import update_training_config_service
from app.services.reproducibility import capture_reproducibility_snapshot
from app.shared.enums import ProblemType

URL = "/api/v1/model/training-config"


def _seed(session: Session, learning_rate: float | None = None) -> tuple[ModelBasic, DataFile]:
    project = Project(name="proj")
    session.add(project)
    session.commit()
    session.refresh(project)

    data_file = DataFile(
        file_name="d.csv",
        file_type="csv",
        disk_name="d.csv",
        project_id=project.id,
        columns=["feature", "label"],
    )
    session.add(data_file)
    session.commit()
    session.refresh(data_file)

    model = ModelBasic(model_name="lr_model", project_id=project.id, learning_rate=learning_rate)
    session.add(model)
    session.commit()
    session.refresh(model)
    return model, data_file


def _config(data_file: DataFile, **overrides) -> dict:
    config = {
        "model_name": "lr_model",
        "file_id": str(data_file.id),
        "target_field": "label",
        "training_split": 80,
        "problem_type_id": ProblemType.CLASSIFICATION,
        "optimizer": "adam",
        "metric": "accuracy",
        "epochs": 5,
    }
    config.update(overrides)
    return config


def test_training_config_saves_learning_rate(client, db_session):
    model, data_file = _seed(db_session)

    resp = client.patch(URL, json=_config(data_file, learning_rate=0.003))

    assert resp.status_code == 200
    db_session.refresh(model)
    assert model.learning_rate == 0.003


def test_training_config_without_learning_rate_keeps_saved_value(client, db_session):
    model, data_file = _seed(db_session, learning_rate=0.003)

    resp = client.patch(URL, json=_config(data_file, epochs=7))

    assert resp.status_code == 200
    db_session.refresh(model)
    assert model.epochs == 7
    assert model.learning_rate == 0.003


def test_training_config_null_learning_rate_clears_saved_value(client, db_session):
    model, data_file = _seed(db_session, learning_rate=0.003)

    resp = client.patch(URL, json=_config(data_file, learning_rate=None))

    assert resp.status_code == 200
    db_session.refresh(model)
    assert model.learning_rate is None


@pytest.mark.parametrize("bad_value", [0, -0.01, "fast"])
def test_training_config_rejects_invalid_learning_rate(client, db_session, bad_value):
    model, data_file = _seed(db_session, learning_rate=0.003)

    resp = client.patch(URL, json=_config(data_file, learning_rate=bad_value))

    assert resp.status_code == 422
    db_session.refresh(model)
    assert model.learning_rate == 0.003


@pytest.mark.parametrize("bad_value", [float("inf"), float("nan"), 0, -1, True, "fast"])
def test_service_rejects_invalid_learning_rate(db_session, bad_value):
    model, data_file = _seed(db_session, learning_rate=0.003)
    config = _config(data_file, learning_rate=bad_value)
    config["file_id"] = data_file.id

    body, status = update_training_config_service(db_session, "lr_model", config)

    assert status == 400
    assert "learning_rate" in body["message"]
    db_session.refresh(model)
    assert model.learning_rate == 0.003


def test_reproducibility_snapshot_uses_saved_learning_rate(db_session):
    model, _ = _seed(db_session, learning_rate=0.0125)
    model.optimizer = "adam"

    snapshot = capture_reproducibility_snapshot(session=db_session, model=model, hyperparams={})

    assert snapshot["training_config"]["learning_rate"] == 0.0125


def test_reproducibility_snapshot_prefers_run_learning_rate(db_session):
    model, _ = _seed(db_session, learning_rate=0.0125)
    model.optimizer = "adam"

    snapshot = capture_reproducibility_snapshot(session=db_session, model=model, hyperparams={"lr": 0.5})

    assert snapshot["training_config"]["learning_rate"] == 0.5
