import io
import uuid
from unittest.mock import MagicMock, mock_open, patch

import pytest
from fastapi.testclient import TestClient

CSV_BYTES = b"col1,col2\nval1,val2\nval3,val4\n"


def _create_project(client: TestClient, name: str = "TestProject") -> dict:
    resp = client.post("/api/v1/project", json={"name": name})
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_create_project_valid(client: TestClient):
    resp = client.post("/api/v1/project", json={"name": "MyProj"})
    assert resp.status_code == 201
    body = resp.json()
    assert body["success"] is True
    assert body["data"]["name"] == "MyProj"
    assert "id" in body["data"]


def test_create_project_missing_name(client: TestClient):
    resp = client.post("/api/v1/project", json={})
    assert resp.status_code == 422


@pytest.mark.parametrize("name", ["", "   "])
def test_create_project_blank_name(client: TestClient, name: str):
    resp = client.post("/api/v1/project", json={"name": name})
    assert resp.status_code == 422


def test_create_project_strips_name(client: TestClient):
    created = _create_project(client, name="  MyProj  ")
    assert created["data"]["name"] == "MyProj"

    resp = client.get(f"/api/v1/project/{created['data']['id']}")
    assert resp.json()["data"]["name"] == "MyProj"


@pytest.mark.parametrize("name", ["", "   ", None])
def test_update_project_rejects_blank_or_null_name(client: TestClient, name):
    created = _create_project(client, name="Original")
    project_id = created["data"]["id"]

    resp = client.patch(f"/api/v1/project/{project_id}", json={"name": name})
    assert resp.status_code == 422

    resp = client.get(f"/api/v1/project/{project_id}")
    assert resp.json()["data"]["name"] == "Original"


def test_update_project_description_only_keeps_name(client: TestClient):
    created = _create_project(client, name="Original")
    project_id = created["data"]["id"]

    resp = client.patch(f"/api/v1/project/{project_id}", json={"description": "New description"})
    assert resp.status_code == 200
    assert resp.json()["data"]["name"] == "Original"
    assert resp.json()["data"]["description"] == "New description"


def test_update_project_null_description_clears_it(client: TestClient):
    resp = client.post("/api/v1/project", json={"name": "Original", "description": "Old description"})
    assert resp.status_code == 201
    project_id = resp.json()["data"]["id"]

    resp = client.patch(f"/api/v1/project/{project_id}", json={"description": None})
    assert resp.status_code == 200
    assert resp.json()["data"]["name"] == "Original"
    assert resp.json()["data"]["description"] is None


def test_list_projects_empty(client: TestClient):
    resp = client.get("/api/v1/project")
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["data"] == []
    assert "pagination" in body
    assert body["pagination"]["total"] == 0


def test_get_project_by_id(client: TestClient):
    created = _create_project(client, name="FetchMe")
    project_id = created["data"]["id"]

    resp = client.get(f"/api/v1/project/{project_id}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["data"]["id"] == project_id
    assert body["data"]["name"] == "FetchMe"


def test_get_project_not_found(client: TestClient):
    random_id = str(uuid.uuid4())
    resp = client.get(f"/api/v1/project/{random_id}")
    assert resp.status_code == 404
    body = resp.json()
    assert body["success"] is False


def test_delete_project(client: TestClient):
    created = _create_project(client, name="DeleteMe")
    project_id = created["data"]["id"]

    resp = client.delete(f"/api/v1/project/{project_id}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True

    resp2 = client.get(f"/api/v1/project/{project_id}")
    assert resp2.status_code == 404


def test_upload_valid_csv(client: TestClient):
    resp = client.post(
        "/api/v1/data/upload/file",
        files={"data": ("test.csv", io.BytesIO(CSV_BYTES), "text/csv")},
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["success"] is True


def test_upload_csv_with_non_existent_project_id_returns_404(client: TestClient):
    random_project_id = str(uuid.uuid4())
    resp = client.post(
        "/api/v1/data/upload/file",
        data={"project_id": random_project_id},
        files={"data": ("test_missing_proj.csv", io.BytesIO(CSV_BYTES), "text/csv")},
    )
    assert resp.status_code == 404
    body = resp.json()
    assert body["success"] is False
    assert body["message"] == "Project not found"


def test_upload_csv_with_valid_project_id_associates_project(client: TestClient):
    created = _create_project(client, name="UploadProj")
    project_id = created["data"]["id"]

    resp = client.post(
        "/api/v1/data/upload/file",
        data={"project_id": project_id},
        files={"data": ("test_valid_proj.csv", io.BytesIO(CSV_BYTES), "text/csv")},
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["success"] is True

    # List files scoped to project
    list_resp = client.get(f"/api/v1/data/upload/file?project_id={project_id}")
    assert list_resp.status_code == 200
    list_body = list_resp.json()
    assert list_body["success"] is True
    assert list_body["pagination"]["total"] >= 1


def test_list_files_with_non_existent_project_id_returns_404(client: TestClient):
    random_project_id = str(uuid.uuid4())
    resp = client.get(f"/api/v1/data/upload/file?project_id={random_project_id}")
    assert resp.status_code == 404
    body = resp.json()
    assert body["success"] is False
    assert body["message"] == "Project not found"


def test_upload_non_csv_extension(client: TestClient):
    resp = client.post(
        "/api/v1/data/upload/file",
        files={"data": ("test.txt", io.BytesIO(b"some text"), "text/plain")},
    )
    assert resp.status_code == 400
    body = resp.json()
    assert body["success"] is False


def test_upload_no_filename(client: TestClient):
    resp = client.post(
        "/api/v1/data/upload/file",
        files={"data": ("", io.BytesIO(b""), "text/csv")},
    )
    assert resp.status_code in (400, 422)


def test_list_files_empty(client: TestClient):
    resp = client.get("/api/v1/data/upload/file")
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["data"] == []
    assert "pagination" in body


def test_model_list_empty(client: TestClient):
    resp = client.get("/api/v1/model/model-list")
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["data"] == []
    assert "pagination" in body


def test_validate_model_missing_body(client: TestClient):
    resp = client.post("/api/v1/model/validate", json={})
    assert resp.status_code == 422


def test_validate_model_valid(client: TestClient, db_session):
    # Create a data file first to satisfy the foreign key constraint
    from app.models.data import DataFile

    file_id = uuid.uuid4()
    data_file = DataFile(
        id=file_id,
        file_name="test_data.csv",
        disk_name="test_disk_12345.csv",
        file_type="csv",
        columns=["col1", "col2"],
    )
    db_session.add(data_file)
    db_session.commit()

    payload = {
        "model": {
            "nodes": [{"id": "input-1", "type": "custominput", "data": {"params": {"dim-1": 4}}}],
            "edges": [],
            "model_name": "ValidModel",
        },
        "code": {
            "dataset": {
                "file_id": str(file_id),
                "target_field": "col1",
                "training_split": 80,
            },
            "dl_model": {
                "model_name": "ValidModel",
                "optimizer": "adam",
                "metric": "mse",
                "epochs": 10,
            },
            "problem_type_id": 1,
        },
    }
    with (
        patch("app.services.deep_learning.model_generation", return_value={}),
        patch("app.services.deep_learning.tf") as mock_tf,
        patch("app.services.deep_learning.open", mock_open()),
    ):
        mock_tf.keras.models.model_from_json.return_value = MagicMock()
        resp = client.post("/api/v1/model/validate", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True


def test_long_target_column_can_be_saved_and_used_for_training(client: TestClient, db_session):
    from app.models.data import DataFile
    from app.models.ml import ModelBasic

    target = "How satisfied are you with the overall quality of our service?"
    data_file = DataFile(file_name="survey", file_type="csv", disk_name="survey.csv", columns=["age", target])
    model = ModelBasic(model_name="survey_model")
    db_session.add_all([data_file, model])
    db_session.commit()
    file_id = str(data_file.id)

    resp = client.post("/api/v1/data/process/target", json={"file_id": file_id, "target": target})
    assert resp.status_code == 201, resp.text

    resp = client.patch(
        "/api/v1/model/training-config",
        json={
            "model_name": "survey_model",
            "file_id": file_id,
            "target_field": target,
            "training_split": 80,
            "problem_type_id": 1,
            "optimizer": "adam",
            "metric": "accuracy",
            "epochs": 1,
        },
    )
    assert resp.status_code == 200, resp.text
    db_session.refresh(model)
    assert model.target_field == target
