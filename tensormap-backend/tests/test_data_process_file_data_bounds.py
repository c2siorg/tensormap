"""Tests for pagination bounds and path-containment handling in get_file_data."""

from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from app.models.data import DataFile
from app.services.data_process import get_file_data


@pytest.mark.parametrize(
    ("page", "page_size"),
    [(0, 50), (-1, 50), (1, 0), (1, -5), (1, 1001)],
)
def test_get_file_data_rejects_invalid_pagination_bounds(page: int, page_size: int):
    db = MagicMock()
    body, status = get_file_data(db, uuid4(), page=page, page_size=page_size)
    assert status == 400
    assert body["success"] is False
    assert "pagination" in body["message"].lower()


def test_get_file_data_returns_400_on_path_traversal(tmp_path):
    file_id = uuid4()
    df = DataFile(id=file_id, file_name="evil", file_type="csv", disk_name="../../etc/passwd")
    db = MagicMock()
    db.exec.return_value.first.return_value = df

    with patch("app.services.data_process.get_settings") as ms:
        ms.return_value.upload_folder = str(tmp_path)
        body, status = get_file_data(db, file_id, page=1, page_size=10)

    assert status == 400
    assert body["success"] is False
    assert "traversal" in body["message"].lower()
