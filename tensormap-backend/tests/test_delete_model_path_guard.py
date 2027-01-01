"""Tests for safe JSON cleanup in delete_model_service."""

from pathlib import Path
from unittest.mock import MagicMock, patch

from app.models.ml import ModelBasic
from app.services.deep_learning import delete_model_service


def test_delete_model_service_handles_unsafe_model_name_without_500(tmp_path):
    model = ModelBasic(id=42, model_name="../../escape_target")
    db = MagicMock()
    db.get.return_value = model
    db.exec.return_value.all.return_value = []

    with (
        patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(tmp_path)),
        patch("app.services.model_export.delete_exports_for_job_ids", return_value=0),
    ):
        body, status = delete_model_service(db, model_id=42)

    assert status == 200
    assert body["success"] is True
    db.delete.assert_called_once_with(model)
    db.commit.assert_called_once()


def test_delete_model_service_skips_symlinked_json_file(tmp_path):
    outside = tmp_path / "outside.json"
    outside.write_text('{"keep": true}', encoding="utf-8")
    model_dir = tmp_path / "json-model"
    model_dir.mkdir()
    raw_link = model_dir / "linked_model.json"

    model = ModelBasic(id=43, model_name="linked_model")
    db = MagicMock()
    db.get.return_value = model
    db.exec.return_value.all.return_value = []

    with (
        patch("app.services.deep_learning.MODEL_GENERATION_LOCATION", str(model_dir)),
        patch("app.services.model_export.delete_exports_for_job_ids", return_value=0),
        patch("app.services.deep_learning.os.path.islink", side_effect=lambda p: Path(p) == raw_link),
        patch("app.services.deep_learning.os.remove") as mock_remove,
    ):
        body, status = delete_model_service(db, model_id=43)

    assert status == 200
    assert body["success"] is True
    mock_remove.assert_not_called()
    assert outside.exists()
