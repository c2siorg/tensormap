"""Tests for blank target rejection and rollback behavior in add_target_service."""

from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from sqlalchemy.exc import SQLAlchemyError

from app.models.data import DataFile
from app.services.data_process import add_target_service


@pytest.mark.parametrize("blank_target", ["", "   ", "\t\n"])
def test_add_target_service_rejects_blank_target(blank_target: str):
    db = MagicMock()
    body, status = add_target_service(db, uuid4(), blank_target)
    assert status == 400
    assert body["success"] is False
    assert "empty" in body["message"].lower()
    db.commit.assert_not_called()


def test_add_target_service_rolls_back_on_commit_error():
    file_id = uuid4()
    db = MagicMock()
    db.exec.return_value.first.side_effect = [
        DataFile(id=file_id, file_name="data", file_type="csv", disk_name="data.csv", columns=["a", "target"]),
        None,
    ]
    db.commit.side_effect = SQLAlchemyError("db failure")

    body, status = add_target_service(db, file_id, "target")
    assert status == 500
    assert body["success"] is False
    db.rollback.assert_called_once()
