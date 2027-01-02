"""Malformed CSVs must produce clean 400s, not 500s leaking parser internals."""

import uuid
from unittest.mock import MagicMock, patch

from app.services.data_process import (
    get_column_stats_service,
    get_correlation_matrix,
    get_data_metrics,
    get_feature_distribution_service,
    get_vif_metrics,
)

# unclosed quote — triggers the pandas C tokenizer "EOF inside string" error
MALFORMED_CSV = 'a,b,target\n1,2,0\n3,4,1\n5,6,"unclosed\n'

SERVICES = [
    get_data_metrics,
    get_column_stats_service,
    get_feature_distribution_service,
    get_correlation_matrix,
    get_vif_metrics,
]


def _run(service, tmp_path):
    (tmp_path / "malformed.csv").write_text(MALFORMED_CSV)
    fake_file = MagicMock()
    fake_file.file_name = "malformed"
    fake_file.file_type = "csv"
    fake_file.disk_name = "malformed.csv"
    db = MagicMock()
    db.exec.return_value.first.return_value = fake_file
    db.get.return_value = fake_file

    with patch("app.services.data_process.get_settings") as mock_cfg:
        mock_cfg.return_value.upload_folder = str(tmp_path)
        return service(db, uuid.uuid4())


def test_malformed_csv_returns_400_with_clean_message(tmp_path):
    for service in SERVICES:
        body, status = _run(service, tmp_path)
        assert status == 400, f"{service.__name__} returned {status}: {body.get('message')}"
        assert body["success"] is False
        assert "tokenizing" not in body["message"]
        assert "C error" not in body["message"]
        assert "valid" in body["message"].lower()
