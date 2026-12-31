import ast
import csv
import json
import os
import subprocess
import sys
import uuid
from io import BytesIO
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from app.auth import APIKeyMiddleware
from app.models import DataFile, ModelBasic, Project
from app.shared.enums import ProblemType

EXPORT_URL = "/api/v1/model/training-project"


@pytest.fixture
def saved_classifier(db_session, monkeypatch, tmp_path):
    model_dir = tmp_path / "server-models"
    model_dir.mkdir()
    monkeypatch.setattr("app.services.code_generation.MODEL_GENERATION_LOCATION", str(model_dir))
    monkeypatch.setattr("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(model_dir))
    project = Project(id=uuid.uuid4(), name="Classification project")
    data_file = DataFile(
        id=uuid.uuid4(),
        project_id=project.id,
        file_name="original",
        file_type="csv",
        disk_name="private-server-file.csv",
    )
    model = ModelBasic(
        model_name="classifier",
        project_id=project.id,
        file_id=data_file.id,
        model_type=ProblemType.CLASSIFICATION,
        target_field="class",
        optimizer="adam",
        metric="accuracy",
        loss="binary_crossentropy",
        training_split=75,
        epochs=1,
        batch_size=4,
    )
    db_session.add(project)
    db_session.add(data_file)
    db_session.add(model)
    db_session.commit()
    return model, model_dir / "classifier.json"


def test_archive_and_original_python_download(client, saved_classifier, tmp_path):
    model, architecture = saved_classifier
    architecture.write_text('{"class_name":"Sequential","config":{"layers":[]}}', encoding="utf-8")
    request = {"model_name": model.model_name, "project_id": str(model.project_id)}
    response = client.post(EXPORT_URL, json=request)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "application/zip"
    assert response.headers["content-disposition"] == 'attachment; filename="training-project.zip"'
    extracted = tmp_path / "local"
    with ZipFile(BytesIO(response.content)) as archive:
        assert set(archive.namelist()) == {"train.py", "model.json", "README.md", "requirements.txt"}
        assert archive.read("model.json") == architecture.read_bytes()
        assert archive.read("requirements.txt").decode().splitlines() == [
            "tensorflow==2.16.2",
            "keras==3.15.1",
            "numpy==1.26.4",
            "pandas==3.0.6",
            "protobuf==4.25.9",
        ]
        script = archive.read("train.py").decode()
        ast.parse(script)
        assert "private-server-file.csv" not in script
        assert str(architecture.parent) not in script
        archive.extractall(extracted)

    missing = subprocess.run(
        [sys.executable, "-I", str(extracted / "train.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert missing.returncode == 2
    assert "Place dataset.csv next to train.py or pass --data PATH" in missing.stderr

    original = client.post("/api/v1/model/code", json=request)
    assert original.status_code == 200, original.text
    assert original.headers["content-disposition"] == 'attachment; filename="classifier.py"'
    assert 'pd.read_csv("original.csv")' in original.text
    assert 'open("classifier.json")' in original.text
    assert "trained_model.keras" not in original.text


def test_export_rejects_wrong_project_or_missing_architecture(client, saved_classifier):
    model, _ = saved_classifier
    response = client.post(EXPORT_URL, json={"model_name": model.model_name})
    assert response.status_code == 422

    response = client.post(EXPORT_URL, json={"model_name": model.model_name, "project_id": str(uuid.uuid4())})
    assert response.status_code == 404
    assert response.json()["message"] == "Model not found in this project"

    response = client.post(EXPORT_URL, json={"model_name": model.model_name, "project_id": str(model.project_id)})
    assert response.status_code == 404
    assert "Model architecture is unavailable" in response.json()["message"]


def test_export_requires_the_configured_api_key(client, saved_classifier):
    model, architecture = saved_classifier
    architecture.write_text('{"class_name":"Sequential","config":{"layers":[]}}', encoding="utf-8")
    guarded = TestClient(APIKeyMiddleware(client.app, api_key="export-test-key"))
    request = {"model_name": model.model_name, "project_id": str(model.project_id)}

    assert guarded.post(EXPORT_URL, json=request).status_code == 401
    response = guarded.post(EXPORT_URL, json=request, headers={"X-API-Key": "export-test-key"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"


def test_export_requires_valid_saved_configuration(client, db_session, saved_classifier):
    model, architecture = saved_classifier
    architecture.write_text('{"class_name":"Sequential","config":{"layers":[]}}', encoding="utf-8")
    model.optimizer = "unknown_optimizer"
    db_session.commit()

    response = client.post(EXPORT_URL, json={"model_name": model.model_name, "project_id": str(model.project_id)})
    assert response.status_code == 400
    assert "Save a valid training configuration" in response.json()["message"]


def test_training_history_reports_export_eligibility(client, db_session, saved_classifier):
    model, _ = saved_classifier
    db_session.add(ModelBasic(model_name="unconfigured", project_id=model.project_id))
    db_session.commit()

    response = client.get("/api/v1/model/training-history", params={"project_id": str(model.project_id)})
    assert response.status_code == 200, response.text
    assert {row["model_name"]: row["training_project_available"] for row in response.json()["data"]} == {
        "classifier": True,
        "unconfigured": False,
    }


def test_export_and_clone_refuse_ambiguous_architecture_names(client, db_session, saved_classifier):
    model, architecture = saved_classifier
    architecture.write_text('{"class_name":"Sequential","config":{"layers":[]}}', encoding="utf-8")
    other_project = Project(id=uuid.uuid4(), name="Other project")
    db_session.add(other_project)
    db_session.add(ModelBasic(model_name="Classifier", project_id=other_project.id))
    db_session.commit()

    response = client.post(EXPORT_URL, json={"model_name": model.model_name, "project_id": str(model.project_id)})
    assert response.status_code == 409
    assert "conflicts with another saved model" in response.json()["message"]

    clone = client.post(f"/api/v1/model/{model.id}/clone", json={"model_name": "classifier-copy"})
    assert clone.status_code == 409
    assert not architecture.with_name("classifier-copy.json").exists()


def test_export_of_same_project_clone_preserves_architecture(client, saved_classifier):
    model, architecture = saved_classifier
    config = {"class_name": "Sequential", "config": {"layers": []}}
    architecture.write_text(json.dumps(config), encoding="utf-8")

    clone = client.post(f"/api/v1/model/{model.id}/clone", json={"model_name": "classifier-copy"})
    assert clone.status_code == 201, clone.text

    response = client.post(
        EXPORT_URL, json={"model_name": clone.json()["data"]["model_name"], "project_id": str(model.project_id)}
    )
    assert response.status_code == 200, response.text
    with ZipFile(BytesIO(response.content)) as archive:
        assert json.loads(archive.read("model.json")) == config


def test_export_refuses_linked_architecture(client, saved_classifier):
    model, architecture = saved_classifier
    target = architecture.with_name("another-model.json")
    target.write_text('{"class_name":"Sequential","config":{"layers":[]}}', encoding="utf-8")
    try:
        architecture.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"Cannot create symlinks in this test environment: {exc}")

    response = client.post(EXPORT_URL, json={"model_name": model.model_name, "project_id": str(model.project_id)})
    assert response.status_code == 404
    assert "Model architecture is unavailable" in response.json()["message"]


def run_downloaded_project(client, saved_classifier, tmp_path, classifier, rows):
    model, architecture = saved_classifier
    architecture.write_text(classifier.to_json(), encoding="utf-8")
    response = client.post(EXPORT_URL, json={"model_name": model.model_name, "project_id": str(model.project_id)})
    assert response.status_code == 200, response.text
    extracted = tmp_path / "extracted project"
    with ZipFile(BytesIO(response.content)) as archive:
        archive.extractall(extracted)
    csv_file = tmp_path / "user data.csv"
    with csv_file.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerow(("x", "y", model.target_field))
        stream.write(rows)

    result = subprocess.run(
        [sys.executable, "-I", str(extracted / "train.py"), "--data", str(csv_file)],
        cwd=tmp_path,
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "-1",
            "TF_NUM_INTEROP_THREADS": "1",
            "TF_NUM_INTRAOP_THREADS": "1",
        },
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    return result, extracted / "trained_model.keras"


@pytest.mark.slow
@pytest.mark.parametrize("sparse", [False, True], ids=["binary", "sparse-text-zero-features"])
def test_downloaded_project_trains_on_cpu_from_another_directory(
    client, db_session, saved_classifier, tmp_path, sparse
):
    import numpy as np
    import tensorflow as tf

    model, _ = saved_classifier
    if sparse:
        model.loss = None  # The default loss for a saved classifier.
        model.target_field = r' class "label" \ key '
        db_session.commit()
        rows = "0,0,cat\n0,0,dog\n" * 4
        outputs, activation = 2, "softmax"
    else:
        rows = "1,2,0\n2,1,1\n3,4,0\n4,3,1\n5,6,0\n6,5,1\n7,8,0\n8,7,1\n"
        outputs, activation = 1, "sigmoid"
    classifier = tf.keras.Sequential(
        [tf.keras.Input(shape=(2,)), tf.keras.layers.Dense(outputs, activation=activation)]
    )
    result, path = run_downloaded_project(client, saved_classifier, tmp_path, classifier, rows)

    assert result.returncode == 0, result.stdout + result.stderr
    trained = tf.keras.models.load_model(path)
    assert trained.output_shape == (None, outputs)
    assert int(trained.optimizer.iterations.numpy()) > 0
    assert all(np.isfinite(weight).all() for weight in trained.get_weights())


@pytest.mark.slow
def test_downloaded_project_refuses_to_save_nonfinite_model(client, saved_classifier, tmp_path):
    import tensorflow as tf

    large = tf.keras.initializers.Constant(1e30)
    classifier = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(2,)),
            tf.keras.layers.Dense(2, kernel_initializer=large),
            tf.keras.layers.Dense(1, kernel_initializer=large),
        ]
    )
    result, path = run_downloaded_project(client, saved_classifier, tmp_path, classifier, "1,2,0\n2,1,1\n" * 4)

    assert result.returncode == 1, result.stdout + result.stderr
    assert "Training produced non-finite results" in result.stderr
    assert not path.exists()
