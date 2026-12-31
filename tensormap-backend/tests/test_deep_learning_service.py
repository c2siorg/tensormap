"""Unit tests for the deep_learning service — delete_model_service.

All database interactions use MagicMock — no running DB required.
File-system interactions are patched via unittest.mock.patch.
TensorFlow is stubbed out via sys.modules so the tests run without it installed.
"""

import sys
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy.exc import IntegrityError

# Stub heavy third-party modules that deep_learning.py imports at module level
# so the tests can run without TensorFlow / flatten_json installed.
_tf_stub = MagicMock()
sys.modules.setdefault("tensorflow", _tf_stub)
sys.modules.setdefault("flatten_json", MagicMock())

from app.models.ml import ModelBasic  # noqa: E402
from app.services.deep_learning import (  # noqa: E402
    _persist_model_record_and_json,
    check_model_name_service,
    delete_model_service,
    get_model_count_service,
    model_validate_service,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def mock_db():
    return MagicMock()


@pytest.fixture()
def sample_model():
    m = MagicMock(spec=ModelBasic)
    m.id = 1
    m.model_name = "my_model"
    return m


# ---------------------------------------------------------------------------
# delete_model_service
# ---------------------------------------------------------------------------


class TestDeleteModelService:
    def test_success_deletes_model_and_file(self, mock_db, sample_model, tmp_path):
        """Deleting an existing model removes the DB row and the JSON file."""
        mock_db.get.return_value = sample_model

        model_file = tmp_path / "my_model.json"
        model_file.write_text("{}")

        with (
            patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(tmp_path) + "/"),
            patch("app.services.deep_learning.MODEL_GENERATION_TYPE", ".json"),
        ):
            body, status_code = delete_model_service(mock_db, model_id=1)

        assert status_code == 200
        assert body["success"] is True
        mock_db.delete.assert_called_once_with(sample_model)
        mock_db.commit.assert_called_once()
        assert not model_file.exists()

    def test_model_not_found_returns_404(self, mock_db):
        """Returns 404 when no model with the given ID exists."""
        mock_db.get.return_value = None

        body, status_code = delete_model_service(mock_db, model_id=999)

        assert status_code == 404
        assert body["success"] is False
        assert "not found" in body["message"].lower()
        mock_db.delete.assert_not_called()

    def test_success_when_json_file_missing(self, mock_db, sample_model, tmp_path):
        """Deletion succeeds even when the model JSON file is already absent."""
        mock_db.get.return_value = sample_model

        # Do NOT create the file — it is intentionally absent

        with (
            patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(tmp_path) + "/"),
            patch("app.services.deep_learning.MODEL_GENERATION_TYPE", ".json"),
        ):
            body, status_code = delete_model_service(mock_db, model_id=1)

        assert status_code == 200
        assert body["success"] is True
        mock_db.delete.assert_called_once_with(sample_model)

    def test_db_error_rolls_back(self, mock_db, sample_model):
        """A database IntegrityError triggers a rollback and returns 500."""
        from sqlalchemy.exc import IntegrityError

        mock_db.get.return_value = sample_model
        mock_db.commit.side_effect = IntegrityError("stmt", {}, Exception("DB failure"))

        body, status_code = delete_model_service(mock_db, model_id=1)

        assert status_code == 500
        assert body["success"] is False
        mock_db.rollback.assert_called_once()

    def test_get_called_with_correct_id(self, mock_db, sample_model, tmp_path):
        """db.get is called with ModelBasic and the provided model_id."""
        mock_db.get.return_value = sample_model

        with (
            patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(tmp_path) + "/"),
            patch("app.services.deep_learning.MODEL_GENERATION_TYPE", ".json"),
        ):
            delete_model_service(mock_db, model_id=42)

        mock_db.get.assert_called_once_with(ModelBasic, 42)


# ---------------------------------------------------------------------------
# check_model_name_service
# ---------------------------------------------------------------------------


class TestCheckModelNameService:
    def test_returns_available_when_name_not_taken(self, mock_db):
        """A model name that doesn't exist should be reported as available."""
        mock_db.exec.return_value.first.return_value = None
        body, status_code = check_model_name_service(mock_db, "new_model")
        assert status_code == 200
        assert body["success"] is True
        assert body["data"]["available"] is True

    def test_returns_unavailable_when_name_taken(self, mock_db):
        """A model name that already exists should be reported as unavailable."""
        mock_db.exec.return_value.first.return_value = MagicMock()
        body, status_code = check_model_name_service(mock_db, "existing_model")
        assert status_code == 200
        assert body["success"] is False
        assert body["data"]["available"] is False

    def test_rejects_invalid_name(self, mock_db):
        """A model name with invalid characters should return 400."""
        body, status_code = check_model_name_service(mock_db, "invalid name!")
        assert status_code == 400
        assert body["success"] is False

    def test_strips_whitespace(self, mock_db):
        """Leading/trailing whitespace should be stripped before checking."""
        mock_db.exec.return_value.first.return_value = None
        body, status_code = check_model_name_service(mock_db, "  my_model  ")
        assert status_code == 200
        assert body["data"]["available"] is True


# ---------------------------------------------------------------------------
# get_model_count_service
# ---------------------------------------------------------------------------


class TestGetModelCountService:
    def test_returns_zero_when_no_models(self, mock_db):
        """Count should be 0 when no models exist."""
        mock_db.exec.return_value.one.return_value = 0
        body, status_code = get_model_count_service(mock_db)
        assert status_code == 200
        assert body["data"]["count"] == 0

    def test_returns_correct_count(self, mock_db):
        """Count should match the number of models in the database."""
        mock_db.exec.return_value.one.return_value = 5
        body, status_code = get_model_count_service(mock_db)
        assert status_code == 200
        assert body["data"]["count"] == 5

    def test_filters_by_project_id(self, mock_db):
        """When project_id is provided, the query should include it."""
        mock_db.exec.return_value.one.return_value = 2
        get_model_count_service(mock_db, project_id="proj-1")
        call_stmt = mock_db.exec.call_args[0][0]
        assert "project_id" in str(call_stmt)


# ---------------------------------------------------------------------------
# model_validate_service
# ---------------------------------------------------------------------------


class TestModelValidateService:
    def test_creates_parent_directory_if_not_exists(self, mock_db, tmp_path):
        """model_validate_service creates the parent directory if it does not exist."""
        mock_db.exec.return_value.first.return_value = None

        mock_keras = MagicMock()
        mock_keras.layers = []
        mock_keras.count_params.return_value = 0
        mock_keras.trainable_weights = []
        mock_keras.to_json.return_value = "{}"

        payload = {
            "model": {
                "nodes": [
                    {
                        "id": "node-1",
                        "type": "custominput",
                        "data": {"name": "Input", "params": {"shape": "784"}},
                        "position": {"x": 100, "y": 100},
                    },
                    {
                        "id": "node-2",
                        "type": "customdense",
                        "data": {"name": "Dense", "params": {"units": "128", "activation": "relu"}},
                        "position": {"x": 300, "y": 100},
                    },
                ],
                "edges": [{"id": "edge-1", "source": "node-1", "target": "node-2"}],
            },
            "code": {
                "dl_model": {
                    "model_name": "test_validate_model",
                    "optimizer": "adam",
                    "metric": "accuracy",
                    "epochs": 10,
                },
                "dataset": {
                    "file_id": "00000000-0000-4000-a000-000000000001",
                    "target_field": "target",
                    "training_split": 80.0,
                },
                "problem_type_id": 1,
            },
        }

        nested_dir = tmp_path / "nested" / "model_dir"
        assert not nested_dir.exists()

        with (
            patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(nested_dir) + "/"),
            patch("app.services.deep_learning.MODEL_GENERATION_TYPE", ".json"),
            patch("app.services.deep_learning.model_generation", return_value={"class_name": "Functional"}),
            patch("app.services.deep_learning._get_tensorflow") as mock_get_tf,
        ):
            mock_get_tf.return_value.keras.models.model_from_json.return_value = mock_keras
            body, status_code = model_validate_service(mock_db, payload)

        assert status_code == 200
        assert body["success"] is True
        assert nested_dir.exists()
        assert (nested_dir / "test_validate_model.json").exists()


# ---------------------------------------------------------------------------
# get_training_history_service
# ---------------------------------------------------------------------------


class TestGetTrainingHistoryService:
    def test_training_history_includes_batch_size(self, mock_db):
        from app.services.deep_learning import get_training_history_service

        mock_model = MagicMock()
        mock_model.id = 1
        mock_model.model_name = "test_clf"
        mock_model.created_on = None
        mock_model.epochs = 10
        mock_model.optimizer = "adam"
        mock_model.metric = "accuracy"
        mock_model.loss = "categorical_crossentropy"
        mock_model.training_split = 80.0
        mock_model.batch_size = 64

        mock_db.exec.return_value.one.return_value = 1
        mock_db.exec.return_value.all.return_value = [(mock_model, None)]

        body, status_code = get_training_history_service(mock_db)
        assert status_code == 200
        assert body["success"] is True
        assert len(body["data"]) == 1
        assert body["data"][0]["batch_size"] == 64

    def test_get_code_sanitizes_content_disposition_filename(self, client):
        malicious = {"content": "print('ok')", "file_name": '../../evil"\r\nX-Injected: 1.py'}
        with patch("app.routers.deep_learning.get_code_service", return_value=(malicious, 200)):
            resp = client.post("/api/v1/model/code", json={"model_name": "test_model"})
        assert resp.status_code == 200
        disp = resp.headers["content-disposition"]
        assert "\r" not in disp and "\n" not in disp
        assert ".." not in disp and "/" not in disp
        assert disp.startswith('attachment; filename="')

    def test_pagination_bounds_rejected(self, mock_db):
        from app.services.deep_learning import get_available_model_list, get_training_history_service

        for offset, limit in [(-1, 10), (0, 0), (0, 201)]:
            b1, s1 = get_available_model_list(mock_db, offset=offset, limit=limit)
            assert s1 == 400 and b1["success"] is False
            b2, s2 = get_training_history_service(mock_db, offset=offset, limit=limit)
            assert s2 == 400 and b2["success"] is False

    def test_validate_model_path_blocks_traversal_and_root(self, tmp_path):
        from app.services.deep_learning import _validate_model_path

        with (
            patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(tmp_path)),
            patch("app.services.deep_learning.MODEL_GENERATION_TYPE", ""),
            pytest.raises(ValueError, match="Invalid model path"),
        ):
            _validate_model_path(".")
        with (
            patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(tmp_path)),
            pytest.raises(ValueError, match="Invalid model path"),
        ):
            _validate_model_path("../escape")


class TestPersistModelRecordAndJson:
    def test_file_collision_after_flush_preserves_existing_model_json(self, mock_db, tmp_path):
        existing = tmp_path / "dup_model.json"
        existing.write_text('{"owner": "existing"}', encoding="utf-8")
        model = ModelBasic(id=2, model_name="dup_model")

        with patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(tmp_path)):
            status = _persist_model_record_and_json(mock_db, model, [], model.model_name, {"owner": "other"})

        assert status is not None and status[1] == 400
        mock_db.flush.assert_called()
        mock_db.rollback.assert_called_once()
        mock_db.commit.assert_not_called()
        assert existing.read_text(encoding="utf-8") == '{"owner": "existing"}'
        assert list(tmp_path.iterdir()) == [existing]

    def test_replace_failure_cleans_up_reservation_and_staged_json(self, mock_db, tmp_path):
        model = ModelBasic(id=2, model_name="new_model")
        with (
            patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(tmp_path)),
            patch("app.services.deep_learning.os.replace", side_effect=OSError("Replace failed")),
        ):
            status = _persist_model_record_and_json(mock_db, model, [], model.model_name, {"layers": []})

        assert status is not None and status[1] == 500
        mock_db.rollback.assert_called_once()
        mock_db.commit.assert_not_called()
        assert list(tmp_path.iterdir()) == []

    def test_integrity_error_on_flush_preserves_existing_model_json(self, mock_db, tmp_path):
        """A concurrent IntegrityError must not delete an already-committed model JSON."""
        existing_file = tmp_path / "dup_model.json"
        existing_file.write_text('{"owner": "request_A"}\n', encoding="utf-8")

        model = MagicMock(spec=ModelBasic)
        model.id = 1
        mock_db.flush.side_effect = IntegrityError("INSERT", {}, Exception("UNIQUE constraint failed"))

        with (
            patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(tmp_path)),
            patch("app.services.deep_learning.MODEL_GENERATION_TYPE", ".json"),
        ):
            err = _persist_model_record_and_json(mock_db, model, [], "dup_model", {"owner": "request_B"})

        assert err is not None
        assert err[1] == 400
        assert err[0]["success"] is False
        mock_db.rollback.assert_called_once()
        assert existing_file.read_text(encoding="utf-8") == '{"owner": "request_A"}\n'
        assert list(tmp_path.glob("*.json.tmp")) == []

    def test_success_writes_model_json_atomically(self, mock_db, tmp_path):
        """Successful persist writes the target JSON and leaves no temp files behind."""
        model = MagicMock(spec=ModelBasic)
        model.id = 42

        with (
            patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(tmp_path)),
            patch("app.services.deep_learning.MODEL_GENERATION_TYPE", ".json"),
        ):
            err = _persist_model_record_and_json(mock_db, model, [], "clean_model", {"layers": [1]})

        assert err is None
        mock_db.commit.assert_called_once()
        target_file = tmp_path / "clean_model.json"
        assert target_file.read_text(encoding="utf-8") == '{"layers": [1]}\n'
        assert list(tmp_path.glob("*.json.tmp")) == []
