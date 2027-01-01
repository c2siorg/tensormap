"""Unit tests for the get_correlation_matrix service function.

Strategy
--------
* The database and file-system are both mocked so the suite is fast and
  self-contained (no postgres, no real CSV files required).
* We patch ``app.services.data_process._get_file_path`` to skip disk I/O
  and ``app.services.data_process.read_csv_cached`` to return fabricated DataFrames.
* Patching ``_get_file_path`` (rather than ``get_settings``) avoids the
  ``@lru_cache`` complication and the need for a valid ``.env`` file.
"""

import json
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from starlette.responses import JSONResponse

from app.services.data_process import get_correlation_matrix, get_data_metrics

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_db(file_obj):
    """Return a mock Session whose .exec().first() returns *file_obj*."""
    db = MagicMock()
    db.exec.return_value.first.return_value = file_obj
    return db


def _fake_file(name="test", ftype="csv"):
    return SimpleNamespace(file_name=name, file_type=ftype)


FILE_ID = uuid.uuid4()

_FILE_PATH_PATCH = "app.services.data_process._get_file_path"
_FAKE_PATH = "/tmp/fake_dataset.csv"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestGetCorrelationMatrix:
    """Unit tests for get_correlation_matrix()."""

    def test_rejects_non_csv_file(self):
        db = _make_db(_fake_file("images.zip", "zip"))
        body, status = get_correlation_matrix(db, FILE_ID)
        assert status == 400
        assert body["success"] is False
        assert "CSV" in body["message"]

    def test_file_not_found_in_db(self):
        """Returns 400 when the file_id is not in the database."""
        db = _make_db(None)
        body, status = get_correlation_matrix(db, file_id=FILE_ID)
        assert status == 400
        assert body["success"] is False

    @patch(_FILE_PATH_PATCH, return_value=_FAKE_PATH)
    @patch("app.services.data_process.read_csv_cached")
    def test_happy_path_returns_200(self, mock_read_csv, _mock_path):
        """Returns 200 with columns and matrix for a valid numeric CSV."""
        mock_read_csv.return_value = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        db = _make_db(_fake_file())

        body, status = get_correlation_matrix(db, file_id=FILE_ID)

        assert status == 200
        assert body["success"] is True
        assert body["data"]["columns"] == ["a", "b"]
        assert len(body["data"]["matrix"]) == 2
        assert len(body["data"]["matrix"][0]) == 2

    @patch(_FILE_PATH_PATCH, return_value=_FAKE_PATH)
    @patch("app.services.data_process.read_csv_cached")
    def test_diagonal_is_one(self, mock_read_csv, _mock_path):
        """Diagonal values of the correlation matrix must equal 1.0."""
        mock_read_csv.return_value = pd.DataFrame({"x": [1, 2, 3], "y": [3, 1, 2]})
        db = _make_db(_fake_file())

        body, _ = get_correlation_matrix(db, file_id=FILE_ID)
        matrix = body["data"]["matrix"]

        for i in range(len(matrix)):
            assert matrix[i][i] == pytest.approx(1.0)

    @patch(_FILE_PATH_PATCH, return_value=_FAKE_PATH)
    @patch("app.services.data_process.read_csv_cached")
    def test_values_clamped_in_range(self, mock_read_csv, _mock_path):
        """All non-null matrix values must be in [-1, 1]."""
        mock_read_csv.return_value = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 4, 6, 8], "c": [8, 6, 4, 2]})
        db = _make_db(_fake_file())

        body, _ = get_correlation_matrix(db, file_id=FILE_ID)
        matrix = body["data"]["matrix"]

        for row in matrix:
            for val in row:
                if val is not None:
                    assert -1.0 <= val <= 1.0

    @patch(_FILE_PATH_PATCH, return_value=_FAKE_PATH)
    @patch("app.services.data_process.read_csv_cached")
    def test_no_numeric_columns_returns_empty(self, mock_read_csv, _mock_path):
        """A CSV with only string columns returns empty columns and matrix."""
        mock_read_csv.return_value = pd.DataFrame({"name": ["alice", "bob"], "city": ["NY", "LA"]})
        db = _make_db(_fake_file())

        body, status = get_correlation_matrix(db, file_id=FILE_ID)

        assert status == 200
        assert body["data"]["columns"] == []
        assert body["data"]["matrix"] == []

    @patch(_FILE_PATH_PATCH, return_value=_FAKE_PATH)
    @patch("app.services.data_process.read_csv_cached")
    def test_non_numeric_columns_excluded(self, mock_read_csv, _mock_path):
        """String columns must not appear in the output."""
        mock_read_csv.return_value = pd.DataFrame(
            {"label": ["a", "b", "c"], "score": [1.0, 2.0, 3.0], "rank": [3, 2, 1]}
        )
        db = _make_db(_fake_file())

        body, _ = get_correlation_matrix(db, file_id=FILE_ID)
        columns = body["data"]["columns"]

        assert "label" not in columns
        assert "score" in columns
        assert "rank" in columns

    @patch(_FILE_PATH_PATCH, return_value=_FAKE_PATH)
    @patch("app.services.data_process.read_csv_cached")
    def test_nan_serialised_as_none(self, mock_read_csv, _mock_path):
        """NaN correlation values (e.g. constant column) are serialised as None."""
        mock_read_csv.return_value = pd.DataFrame({"constant": [5, 5, 5], "varying": [1, 2, 3]})
        db = _make_db(_fake_file())

        body, _ = get_correlation_matrix(db, file_id=FILE_ID)
        matrix = body["data"]["matrix"]
        columns = body["data"]["columns"]

        constant_idx = columns.index("constant")
        varying_idx = columns.index("varying")

        assert matrix[constant_idx][varying_idx] is None
        assert matrix[varying_idx][constant_idx] is None

    @patch(_FILE_PATH_PATCH, return_value=_FAKE_PATH)
    @patch("app.services.data_process.read_csv_cached", side_effect=FileNotFoundError("missing"))
    def test_file_not_found_on_disk(self, _mock_csv, _mock_path):
        """Returns 500 when the CSV file does not exist on disk."""
        db = _make_db(_fake_file())

        body, status = get_correlation_matrix(db, file_id=FILE_ID)

        assert status == 500
        assert body["success"] is False

    @patch(_FILE_PATH_PATCH, return_value=_FAKE_PATH)
    @patch("app.services.data_process.read_csv_cached")
    def test_values_rounded_to_six_decimal_places(self, mock_read_csv, _mock_path):
        """Numeric values are rounded to at most 6 decimal places."""
        mock_read_csv.return_value = pd.DataFrame({"p": [1, 2, 3, 4, 5], "q": [2, 3, 5, 4, 6]})
        db = _make_db(_fake_file())

        body, _ = get_correlation_matrix(db, file_id=FILE_ID)
        matrix = body["data"]["matrix"]

        for row in matrix:
            for val in row:
                if val is not None:
                    assert val == round(val, 6)

    @patch(_FILE_PATH_PATCH, return_value=_FAKE_PATH)
    @patch("app.services.data_process.read_csv_cached")
    def test_matrix_is_symmetric(self, mock_read_csv, _mock_path):
        """Correlation matrix must be symmetric: matrix[i][j] == matrix[j][i]."""
        mock_read_csv.return_value = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, 5, 3]})
        db = _make_db(_fake_file())

        body, _ = get_correlation_matrix(db, file_id=FILE_ID)
        matrix = body["data"]["matrix"]
        n = len(matrix)

        for i in range(n):
            for j in range(n):
                vi, vj = matrix[i][j], matrix[j][i]
                if vi is None and vj is None:
                    continue
                assert vi == pytest.approx(vj)

    @patch(_FILE_PATH_PATCH, return_value=_FAKE_PATH)
    @patch("app.services.data_process.read_csv_cached")
    def test_non_finite_values_serialised_as_none_and_json_compliant(self, mock_read_csv, _mock_path):
        """Infinite or non-finite correlation values are coerced to None and pass strict JSON serialization."""
        # Column "a" is constant once the infinite value is treated as
        # missing, so its correlations are undefined and serialise as None.
        mock_read_csv.return_value = pd.DataFrame(
            {
                "a": [1.0, float("inf"), 1.0],
                "b": [2.0, 4.0, 6.0],
            }
        )
        db = _make_db(_fake_file())

        body, status = get_correlation_matrix(db, file_id=FILE_ID)
        assert status == 200
        assert body["success"] is True
        matrix = body["data"]["matrix"]
        assert matrix[0][0] is None
        assert matrix[0][1] is None
        assert matrix[1][0] is None
        assert matrix[1][1] == 1.0

        # Must not raise ValueError when serialized with allow_nan=False
        dumped = json.dumps(body, allow_nan=False)
        assert "null" in dumped
        rendered = JSONResponse(content=body).render(body)
        assert isinstance(rendered, bytes)

    @pytest.mark.parametrize("scale", [1e200, 1e-200])
    @patch(_FILE_PATH_PATCH, return_value=_FAKE_PATH)
    @patch("app.services.data_process.read_csv_cached")
    def test_extreme_scale_columns_still_correlate(self, mock_read_csv, _mock_path, scale):
        """Columns at extreme scales must not come back as an all-null matrix.

        Squaring the deviations overflows around 1e200 and underflows
        around 1e-200, so the unscaled correlation is NaN everywhere,
        including the diagonal. The expected value is the correlation of
        the same columns at unit scale.
        """
        mock_read_csv.return_value = pd.DataFrame(
            {
                "x": [value * scale for value in (1, 2, 3, 4)],
                "y": [value * scale for value in (2, 4, 5, 8)],
            }
        )
        db = _make_db(_fake_file())

        body, status = get_correlation_matrix(db, file_id=FILE_ID)

        assert status == 200
        matrix = body["data"]["matrix"]
        assert matrix[0][0] == pytest.approx(1.0)
        assert matrix[1][1] == pytest.approx(1.0)
        assert matrix[0][1] == pytest.approx(0.981156, abs=1e-6)
        assert matrix[1][0] == pytest.approx(0.981156, abs=1e-6)

    @patch(_FILE_PATH_PATCH, return_value=_FAKE_PATH)
    @patch("app.services.data_process.read_csv_cached")
    def test_mixed_scale_columns_still_correlate(self, mock_read_csv, _mock_path):
        """One extreme-scale column must not zero out its correlation with an ordinary one."""
        mock_read_csv.return_value = pd.DataFrame(
            {
                "x": [1e200, 2e200, 3e200, 4e200],
                "y": [2, 4, 5, 8],
            }
        )
        db = _make_db(_fake_file())

        body, status = get_correlation_matrix(db, file_id=FILE_ID)

        assert status == 200
        matrix = body["data"]["matrix"]
        assert matrix[0][0] == pytest.approx(1.0)
        assert matrix[0][1] == pytest.approx(0.981156, abs=1e-6)

    @patch(_FILE_PATH_PATCH, return_value=_FAKE_PATH)
    @patch("app.services.data_process.read_csv_cached")
    def test_data_metrics_correlation_extreme_scale(self, mock_read_csv, _mock_path):
        """The metrics endpoint shares the correlation computation and the same fix."""
        mock_read_csv.return_value = pd.DataFrame(
            {
                "x": [1e-200, 2e-200, 3e-200, 4e-200],
                "y": [2e-200, 4e-200, 5e-200, 8e-200],
            }
        )
        db = _make_db(_fake_file())

        body, status = get_data_metrics(db, file_id=FILE_ID)

        assert status == 200
        corr = body["data"]["correlation_matrix"]
        assert float(corr["x"]["x"]) == pytest.approx(1.0)
        assert float(corr["y"]["x"]) == pytest.approx(0.981156, abs=1e-6)
