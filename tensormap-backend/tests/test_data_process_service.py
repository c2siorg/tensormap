"""Unit tests for the data_process service.

All database interactions use MagicMock — no running DB required.
CSV-based tests use pytest's tmp_path fixture for realistic temp files.
"""

import json
import uuid
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from starlette.responses import JSONResponse

from app.models.data import DataFile, DataProcess
from app.services.data_process import (
    add_target_service,
    delete_one_target_by_id_service,
    get_all_targets_service,
    get_data_metrics,
    get_file_data,
    get_one_target_by_id_service,
    preprocess_data,
)
from app.services.data_upload import get_all_files_service

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def file_id():
    return uuid.uuid4()


@pytest.fixture()
def mock_db():
    return MagicMock()


@pytest.fixture()
def sample_file(file_id):
    """A DataFile-shaped mock."""
    f = MagicMock(spec=DataFile)
    f.id = file_id
    f.file_name = "iris"
    f.file_type = "csv"
    f.disk_name = "iris.csv"
    f.row_count = None
    f.columns = None
    return f


@pytest.fixture()
def sample_target(file_id):
    """A DataProcess-shaped mock."""
    t = MagicMock(spec=DataProcess)
    t.id = 1
    t.file_id = file_id
    t.target = "species"
    return t


@pytest.fixture()
def classification_csv(tmp_path):
    """Create a small classification CSV and return the directory."""
    df = pd.DataFrame(
        {
            "sepal_length": [5.1, 4.9, 7.0, 6.3],
            "sepal_width": [3.5, 3.0, 3.2, 3.3],
            "species": ["setosa", "setosa", "versicolor", "virginica"],
        }
    )
    df.to_csv(tmp_path / "iris.csv", index=False)
    return tmp_path


@pytest.fixture()
def regression_csv(tmp_path):
    """Create a small regression CSV and return the directory."""
    df = pd.DataFrame(
        {
            "size": [1500, 2000, 2500, 3000],
            "bedrooms": [3, 4, 4, 5],
            "price": [300000, 400000, 500000, 600000],
        }
    )
    df.to_csv(tmp_path / "housing.csv", index=False)
    return tmp_path


# ---------------------------------------------------------------------------
# add_target_service
# ---------------------------------------------------------------------------


class TestAddTargetService:
    def test_creates_new_target(self, mock_db, file_id, sample_file):
        # First exec returns file, second returns None (no existing target)
        mock_db.exec.side_effect = [
            MagicMock(first=MagicMock(return_value=sample_file)),
            MagicMock(first=MagicMock(return_value=None)),
        ]

        body, status = add_target_service(mock_db, file_id, "species")

        assert status == 201
        assert body["success"] is True
        mock_db.add.assert_called_once()
        mock_db.commit.assert_called_once()

    def test_updates_existing_target(self, mock_db, file_id, sample_file, sample_target):
        # First exec returns file, second returns the existing target record
        mock_db.exec.side_effect = [
            MagicMock(first=MagicMock(return_value=sample_file)),
            MagicMock(first=MagicMock(return_value=sample_target)),
        ]

        body, status = add_target_service(mock_db, file_id, "new_target")

        assert status == 201
        assert body["success"] is True
        # The existing mock was updated in-place
        assert sample_target.target == "new_target"
        # No new record was added
        mock_db.add.assert_not_called()
        mock_db.commit.assert_called_once()

    def test_file_not_found(self, mock_db, file_id):
        mock_db.exec.return_value.first.return_value = None

        body, status = add_target_service(mock_db, file_id, "species")

        assert status == 400
        assert body["success"] is False
        assert "doesn't exist" in body["message"]

    def test_rejects_non_csv_file(self, mock_db, file_id):
        zip_file = MagicMock(spec=DataFile)
        zip_file.id = file_id
        zip_file.file_type = "zip"
        mock_db.exec.return_value.first.return_value = zip_file

        body, status = add_target_service(mock_db, file_id, "species")

        assert status == 400
        assert body["success"] is False
        assert "CSV" in body["message"]

    def test_rejects_column_not_in_dataset(self, mock_db, file_id):
        csv_file = MagicMock(spec=DataFile)
        csv_file.id = file_id
        csv_file.file_type = "csv"
        csv_file.columns = ["sepal_length", "sepal_width", "species"]
        mock_db.exec.return_value.first.return_value = csv_file

        body, status = add_target_service(mock_db, file_id, "nonexistent_column")

        assert status == 400
        assert body["success"] is False
        assert "not found" in body["message"]

    def test_accepts_column_in_dataset(self, mock_db, file_id):
        csv_file = MagicMock(spec=DataFile)
        csv_file.id = file_id
        csv_file.file_type = "csv"
        csv_file.columns = ["sepal_length", "sepal_width", "species"]
        # First exec returns file, second returns None (no existing target)
        mock_db.exec.side_effect = [
            MagicMock(first=MagicMock(return_value=csv_file)),
            MagicMock(first=MagicMock(return_value=None)),
        ]

        body, status = add_target_service(mock_db, file_id, "species")

        assert status == 201
        assert body["success"] is True
        mock_db.add.assert_called_once()
        mock_db.commit.assert_called_once()


# ---------------------------------------------------------------------------
# get_one_target_by_id_service
# ---------------------------------------------------------------------------


class TestGetOneTargetByIdService:
    def test_success(self, mock_db, file_id, sample_file, sample_target):
        mock_db.exec.side_effect = [
            MagicMock(first=MagicMock(return_value=sample_file)),
            MagicMock(first=MagicMock(return_value=sample_target)),
        ]

        body, status = get_one_target_by_id_service(mock_db, file_id)

        assert status == 200
        assert body["success"] is True
        assert body["data"]["target_field"] == "species"
        assert body["data"]["file_name"] == "iris"

    def test_file_not_found(self, mock_db, file_id):
        mock_db.exec.return_value.first.return_value = None

        body, status = get_one_target_by_id_service(mock_db, file_id)

        assert status == 400
        assert body["success"] is False

    def test_target_not_found(self, mock_db, file_id, sample_file):
        mock_db.exec.side_effect = [
            MagicMock(first=MagicMock(return_value=sample_file)),
            MagicMock(first=MagicMock(return_value=None)),
        ]

        body, status = get_one_target_by_id_service(mock_db, file_id)

        assert status == 400
        assert "doesn't exist" in body["message"]


# ---------------------------------------------------------------------------
# delete_one_target_by_id_service
# ---------------------------------------------------------------------------


class TestDeleteOneTargetByIdService:
    def test_success(self, mock_db, file_id, sample_file, sample_target):
        mock_db.exec.side_effect = [
            MagicMock(first=MagicMock(return_value=sample_file)),
            MagicMock(first=MagicMock(return_value=sample_target)),
        ]

        body, status = delete_one_target_by_id_service(mock_db, file_id)

        assert status == 200
        assert body["success"] is True
        mock_db.delete.assert_called_once_with(sample_target)
        mock_db.commit.assert_called_once()

    def test_file_not_found(self, mock_db, file_id):
        mock_db.exec.return_value.first.return_value = None

        body, status = delete_one_target_by_id_service(mock_db, file_id)

        assert status == 400
        assert body["success"] is False

    def test_target_not_found(self, mock_db, file_id, sample_file):
        mock_db.exec.side_effect = [
            MagicMock(first=MagicMock(return_value=sample_file)),
            MagicMock(first=MagicMock(return_value=None)),
        ]

        body, status = delete_one_target_by_id_service(mock_db, file_id)

        assert status == 400
        assert "doesn't exist" in body["message"]


# ---------------------------------------------------------------------------
# get_all_targets_service
# ---------------------------------------------------------------------------


class TestGetAllTargetsService:
    def test_success(self, mock_db, file_id):
        row = MagicMock()
        row.file_id = file_id
        row.file_name = "iris"
        row.file_type = "csv"
        row.target = "species"

        mock_db.exec.side_effect = [
            MagicMock(one=MagicMock(return_value=1)),
            MagicMock(all=MagicMock(return_value=[row])),
        ]

        body, status = get_all_targets_service(mock_db)

        assert status == 200
        assert body["success"] is True
        assert len(body["data"]) == 1
        assert body["data"][0]["target_field"] == "species"
        assert body["pagination"]["total"] == 1

    def test_empty(self, mock_db):
        mock_db.exec.side_effect = [
            MagicMock(one=MagicMock(return_value=0)),
            MagicMock(all=MagicMock(return_value=[])),
        ]

        body, status = get_all_targets_service(mock_db)

        assert status == 200
        assert body["data"] == []
        assert body["pagination"]["total"] == 0


# ---------------------------------------------------------------------------
# get_data_metrics
# ---------------------------------------------------------------------------


class TestGetDataMetrics:
    def test_rejects_non_csv_file(self, mock_db, file_id):
        zip_file = MagicMock(spec=DataFile)
        zip_file.id = file_id
        zip_file.file_name = "dataset.zip"
        zip_file.file_type = "zip"
        mock_db.exec.return_value.first.return_value = zip_file

        body, status = get_data_metrics(mock_db, file_id)

        assert status == 400
        assert body["success"] is False
        assert "CSV" in body["message"]

    @patch("app.services.data_process.get_settings")
    def test_classification_csv(self, mock_settings, mock_db, file_id, sample_file, classification_csv):
        mock_settings.return_value.upload_folder = str(classification_csv)
        mock_db.exec.return_value.first.return_value = sample_file

        body, status = get_data_metrics(mock_db, file_id)

        assert status == 200
        assert body["success"] is True
        data = body["data"]
        assert "data_types" in data
        assert "correlation_matrix" in data
        assert "metric" in data
        assert "sepal_length" in data["data_types"]

    @patch("app.services.data_process.get_settings")
    def test_regression_csv(self, mock_settings, mock_db, file_id, regression_csv):
        reg_file = MagicMock(spec=DataFile)
        reg_file.id = file_id
        reg_file.file_name = "housing"
        reg_file.file_type = "csv"
        reg_file.disk_name = "housing.csv"

        mock_settings.return_value.upload_folder = str(regression_csv)
        mock_db.exec.return_value.first.return_value = reg_file

        body, status = get_data_metrics(mock_db, file_id)

        assert status == 200
        assert "size" in body["data"]["correlation_matrix"]
        assert "price" in body["data"]["metric"]

    @patch("app.services.data_process.get_settings")
    def test_metrics_handles_infinite_values_json_compliant(self, mock_settings, mock_db, file_id, tmp_path):
        """Verify that get_data_metrics sanitizes non-finite floats for JSON compliance."""
        inf_csv_path = tmp_path / "inf_dataset.csv"
        inf_csv_path.write_text("x,y\n1.0,2.0\ninf,4.0\n3.0,6.0\n", encoding="utf-8")

        reg_file = MagicMock(spec=DataFile)
        reg_file.id = file_id
        reg_file.file_name = "inf_dataset"
        reg_file.file_type = "csv"
        reg_file.disk_name = "inf_dataset.csv"

        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = reg_file

        body, status = get_data_metrics(mock_db, file_id)
        assert status == 200
        assert body["success"] is True

        # Non-finite float max becomes None (not JSON 'Infinity')
        assert body["data"]["metric"]["x"]["max"] is None

        # Check JSON compliance
        dumped = json.dumps(body, allow_nan=False)
        assert isinstance(dumped, str)
        rendered = JSONResponse(content=body).render(body)
        assert isinstance(rendered, bytes)

    def test_file_not_in_db(self, mock_db, file_id):
        mock_db.exec.return_value.first.return_value = None

        body, status = get_data_metrics(mock_db, file_id)

        assert status == 400
        assert body["success"] is False

    @patch("app.services.data_process.get_settings")
    def test_file_not_on_disk(self, mock_settings, mock_db, file_id, sample_file, tmp_path):
        mock_settings.return_value.upload_folder = str(tmp_path / "nonexistent")
        mock_db.exec.return_value.first.return_value = sample_file

        body, status = get_data_metrics(mock_db, file_id)

        assert status == 500
        assert body["success"] is False

    @patch("app.services.data_process.get_settings")
    def test_empty_csv(self, mock_settings, mock_db, file_id, tmp_path):
        """Metrics on a CSV with headers but no data rows."""
        pd.DataFrame(columns=["a", "b"]).to_csv(tmp_path / "empty.csv", index=False)

        empty_file = MagicMock(spec=DataFile)
        empty_file.file_name = "empty"
        empty_file.file_type = "csv"
        empty_file.disk_name = "empty.csv"

        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = empty_file

        body, status = get_data_metrics(mock_db, file_id)

        assert status == 200
        assert body["data"]["metric"]["a"]["count"] == "0"

    @patch("app.services.data_process.get_settings")
    def test_nan_correlation_serializes_to_none(self, mock_settings, mock_db, file_id, tmp_path):
        """Constant column produces NaN in correlation matrix, which must serialize to None (null)."""
        # Column 'const' has variance 0, so corr produces NaN
        pd.DataFrame({"const": [5, 5, 5], "val": [1, 2, 3]}).to_csv(tmp_path / "const.csv", index=False)

        const_file = MagicMock(spec=DataFile)
        const_file.file_name = "const"
        const_file.file_type = "csv"
        const_file.disk_name = "const.csv"

        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = const_file

        body, status = get_data_metrics(mock_db, file_id)

        assert status == 200
        corr_matrix = body["data"]["correlation_matrix"]
        assert corr_matrix["const"]["val"] is None, "NaN correlation should serialize to None/null"
        assert corr_matrix["val"]["const"] is None, "NaN correlation should serialize to None/null"


# ---------------------------------------------------------------------------
# get_file_data
# ---------------------------------------------------------------------------


class TestGetFileData:
    @patch("app.services.data_process.get_settings")
    def test_page_two_after_multiline_record(self, mock_settings, mock_db, file_id, tmp_path):
        content = 'a,b\n1,"line one\nline two"\n2,x\n3,y\n4,z\n'
        (tmp_path / "rows.csv").write_text(content)
        rows_file = MagicMock(spec=DataFile)
        rows_file.file_name = "rows"
        rows_file.file_type = "csv"
        rows_file.disk_name = "rows.csv"

        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = rows_file

        body, status = get_file_data(mock_db, file_id, page=2, page_size=2)

        assert status == 200
        assert body["pagination"]["total_rows"] == 4
        assert body["pagination"]["total_pages"] == 2
        assert len(body["data"]) == 2
        assert [row["a"] for row in body["data"]] == [3, 4]
        assert [row["b"] for row in body["data"]] == ["y", "z"]

    @patch("app.services.data_process.get_settings")
    def test_multiline_record_on_page_two(self, mock_settings, mock_db, file_id, tmp_path):
        (tmp_path / "rows.csv").write_text('a,b\n1,x\n2,y\n3,"hello\nworld"\n4,z\n')
        rows_file = MagicMock(spec=DataFile)
        rows_file.file_name = "rows"
        rows_file.file_type = "csv"
        rows_file.disk_name = "rows.csv"
        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = rows_file

        body, status = get_file_data(mock_db, file_id, page=2, page_size=2)

        assert status == 200
        assert [row["a"] for row in body["data"]] == [3, 4]
        assert [row["b"] for row in body["data"]] == ["hello\nworld", "z"]
        assert body["pagination"]["total_rows"] == 4
        assert body["pagination"]["total_pages"] == 2

    @pytest.mark.parametrize(
        ("content", "page", "page_size", "expected_a", "expected_b", "total_rows", "total_pages"),
        [
            (
                'a,b\n1,"line one\nline two"\n2,x\n3,y\n4,z\n',
                1,
                2,
                [1, 2],
                ["line one\nline two", "x"],
                4,
                2,
            ),
            (
                'a,b\n1,x\n2,"first\nsecond\nthird"\n3,y\n4,z\n',
                2,
                2,
                [3, 4],
                ["y", "z"],
                4,
                2,
            ),
            ("a,b\n1,x\n2,y\n3,z\n", 1, 2, [1, 2], ["x", "y"], 3, 2),
            ("a,b\n1,x\n2,y\n3,z\n", 2, 2, [3], ["z"], 3, 2),
            ("a,b\n1,x\n2,y\n\n3,z\n", 2, 2, [3], ["z"], 3, 2),
        ],
        ids=["page1-multiline", "multiline-before-boundary", "ordinary", "partial-last-page", "blank-line"],
    )
    @patch("app.services.data_process.get_settings")
    def test_pages_return_logical_records_and_metadata(
        self,
        mock_settings,
        mock_db,
        file_id,
        tmp_path,
        content,
        page,
        page_size,
        expected_a,
        expected_b,
        total_rows,
        total_pages,
    ):
        (tmp_path / "rows.csv").write_text(content)
        rows_file = MagicMock(spec=DataFile)
        rows_file.file_name = "rows"
        rows_file.file_type = "csv"
        rows_file.disk_name = "rows.csv"
        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = rows_file

        body, status = get_file_data(mock_db, file_id, page=page, page_size=page_size)

        assert status == 200
        assert body["pagination"] == {
            "page": page,
            "page_size": page_size,
            "total_rows": total_rows,
            "total_pages": total_pages,
        }
        assert [row["a"] for row in body["data"]] == expected_a
        assert [row["b"] for row in body["data"]] == expected_b

    @patch("app.services.data_process.get_settings")
    def test_header_only_csv_returns_empty_page(self, mock_settings, mock_db, file_id, tmp_path):
        (tmp_path / "header.csv").write_text("a,b\n")
        header_file = MagicMock(spec=DataFile)
        header_file.file_name = "header"
        header_file.file_type = "csv"
        header_file.disk_name = "header.csv"
        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = header_file

        body, status = get_file_data(mock_db, file_id, page=1, page_size=2)

        assert status == 200
        assert body["data"] == []
        assert body["pagination"]["total_rows"] == 0
        assert body["pagination"]["total_pages"] == 0

    @patch("app.services.data_process.get_settings")
    def test_header_only_csv_out_of_range_page_keeps_empty_response(self, mock_settings, mock_db, file_id, tmp_path):
        (tmp_path / "header.csv").write_text("a,b\n")
        header_file = MagicMock(spec=DataFile)
        header_file.file_name = "header"
        header_file.file_type = "csv"
        header_file.disk_name = "header.csv"
        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = header_file

        body, status = get_file_data(mock_db, file_id, page=3, page_size=2)

        assert status == 200
        assert body["data"] == []
        assert body["pagination"] == {"page": 3, "page_size": 2, "total_rows": 0, "total_pages": 0}

    @patch("app.services.data_process.get_settings")
    def test_zero_byte_csv_returns_empty_page(self, mock_settings, mock_db, file_id, tmp_path):
        (tmp_path / "empty.csv").write_text("")
        empty_file = MagicMock(spec=DataFile)
        empty_file.file_name = "empty"
        empty_file.file_type = "csv"
        empty_file.disk_name = "empty.csv"
        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = empty_file

        body, status = get_file_data(mock_db, file_id, page=1, page_size=2)

        assert status == 200
        assert body["data"] == []
        assert body["pagination"]["total_rows"] == 0
        assert body["pagination"]["total_pages"] == 0

    @patch("app.services.data_process.get_settings")
    def test_malformed_csv_returns_parser_error_response(self, mock_settings, mock_db, file_id, tmp_path):
        (tmp_path / "malformed.csv").write_text("a,b\n1,x\n2,y,z\n")
        malformed_file = MagicMock(spec=DataFile)
        malformed_file.file_name = "malformed"
        malformed_file.file_type = "csv"
        malformed_file.disk_name = "malformed.csv"
        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = malformed_file

        body, status = get_file_data(mock_db, file_id, page=1, page_size=2)

        assert status == 500
        assert body["success"] is False
        assert body["message"].startswith("Error reading CSV:")

    @patch("app.services.data_process.get_settings")
    def test_duplicate_headers_keep_pandas_names_and_missing_values(self, mock_settings, mock_db, file_id, tmp_path):
        (tmp_path / "duplicates.csv").write_text("a,a\n1,\n2,3\n")
        duplicate_file = MagicMock(spec=DataFile)
        duplicate_file.file_name = "duplicates"
        duplicate_file.file_type = "csv"
        duplicate_file.disk_name = "duplicates.csv"
        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = duplicate_file

        body, status = get_file_data(mock_db, file_id, page=1, page_size=2)

        assert status == 200
        assert body["data"] == [{"a": 1, "a.1": None}, {"a": 2, "a.1": 3}]

    def test_rejects_non_csv_file(self, mock_db, file_id):
        zip_file = MagicMock(spec=DataFile)
        zip_file.id = file_id
        zip_file.file_name = "dataset.zip"
        zip_file.file_type = "zip"
        mock_db.exec.return_value.first.return_value = zip_file

        body, status = get_file_data(mock_db, file_id)

        assert status == 400
        assert body["success"] is False
        assert "CSV" in body["message"]

    @patch("app.services.data_process.get_settings")
    def test_get_file_data_page1(self, mock_settings, mock_db, file_id, sample_file, classification_csv):
        mock_settings.return_value.upload_folder = str(classification_csv)
        mock_db.exec.return_value.first.return_value = sample_file

        body, status = get_file_data(mock_db, file_id, page=1, page_size=3)

        assert status == 200
        assert body["success"] is True
        assert body["pagination"]["page"] == 1
        assert body["pagination"]["total_rows"] == 4
        assert body["pagination"]["total_pages"] == 2
        assert len(body["data"]) == 3

    @patch("app.services.data_process.get_settings")
    def test_get_file_data_last_page_partial(self, mock_settings, mock_db, file_id, sample_file, classification_csv):
        mock_settings.return_value.upload_folder = str(classification_csv)
        mock_db.exec.return_value.first.return_value = sample_file

        body, status = get_file_data(mock_db, file_id, page=2, page_size=3)

        assert status == 200
        assert body["success"] is True
        assert body["pagination"]["page"] == 2
        assert len(body["data"]) == 1

    @patch("app.services.data_process.get_settings")
    def test_get_file_data_out_of_range_page(self, mock_settings, mock_db, file_id, sample_file, classification_csv):
        mock_settings.return_value.upload_folder = str(classification_csv)
        mock_db.exec.return_value.first.return_value = sample_file

        body, status = get_file_data(mock_db, file_id, page=999, page_size=2)

        assert status == 400
        assert body["success"] is False
        assert "exceeds total pages" in body["message"]

    @patch("app.services.data_process.get_settings")
    def test_page_beyond_last_available_page(self, mock_settings, mock_db, file_id, tmp_path):
        pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}).to_csv(tmp_path / "rows.csv", index=False)
        rows_file = MagicMock(spec=DataFile)
        rows_file.file_name = "rows"
        rows_file.file_type = "csv"
        rows_file.disk_name = "rows.csv"
        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = rows_file

        body, status = get_file_data(mock_db, file_id, page=3, page_size=2)

        assert status == 400
        assert body["success"] is False
        assert body["message"] == "Page 3 exceeds total pages (2)"

    @patch("app.services.data_process.get_settings")
    def test_get_file_data_empty_file(self, mock_settings, mock_db, file_id, tmp_path):
        pd.DataFrame(columns=["a", "b"]).to_csv(tmp_path / "empty.csv", index=False)

        empty_file = MagicMock(spec=DataFile)
        empty_file.file_name = "empty"
        empty_file.file_type = "csv"
        empty_file.disk_name = "empty.csv"
        empty_file.row_count = None

        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = empty_file

        body, status = get_file_data(mock_db, file_id, page=1, page_size=50)

        assert status == 200
        assert body["pagination"]["total_rows"] == 0
        assert body["pagination"]["total_pages"] == 0
        assert len(body["data"]) == 0

    @pytest.mark.parametrize(
        ("content", "expected_rows"),
        [
            ('a,b\n1,"line one\nline two"\n2,x\n3,y\n4,z\n', 4),
            ("a,b\n1,x\n2,y\n\n\n", 2),
        ],
        ids=["quoted_line_break", "trailing_blank_lines"],
    )
    @patch("app.services.data_process.get_settings")
    def test_get_file_data_counts_records_not_lines(
        self, mock_settings, mock_db, file_id, tmp_path, content, expected_rows
    ):
        (tmp_path / "rows.csv").write_text(content)

        rows_file = MagicMock(spec=DataFile)
        rows_file.file_name = "rows"
        rows_file.file_type = "csv"
        rows_file.disk_name = "rows.csv"
        rows_file.row_count = None

        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = rows_file

        body, status = get_file_data(mock_db, file_id, page=1, page_size=2)

        assert status == 200
        assert body["pagination"]["total_rows"] == expected_rows
        assert body["pagination"]["total_pages"] == (expected_rows + 1) // 2
        assert len(body["data"]) == 2

    def test_file_not_in_db(self, mock_db, file_id):
        mock_db.exec.return_value.first.return_value = None

        body, status = get_file_data(mock_db, file_id)

        assert status == 400
        assert body["success"] is False

    @patch("app.services.data_process.get_settings")
    def test_file_missing_on_disk(self, mock_settings, mock_db, file_id, sample_file, tmp_path):
        mock_settings.return_value.upload_folder = str(tmp_path / "missing")
        mock_db.exec.return_value.first.return_value = sample_file

        body, status = get_file_data(mock_db, file_id)

        assert status == 500
        assert body["success"] is False


# ---------------------------------------------------------------------------
# preprocess_data
# ---------------------------------------------------------------------------


class TestPreprocessData:
    def test_rejects_non_csv_file(self, mock_db, file_id):
        zip_file = MagicMock(spec=DataFile)
        zip_file.id = file_id
        zip_file.file_name = "dataset.zip"
        zip_file.file_type = "zip"
        mock_db.exec.return_value.first.return_value = zip_file

        body, status = preprocess_data(mock_db, file_id, [])

        assert status == 400
        assert body["success"] is False
        assert "CSV" in body["message"]

    @patch("app.services.data_process.get_settings")
    def test_drop_column(self, mock_settings, mock_db, file_id, sample_file, classification_csv):
        mock_settings.return_value.upload_folder = str(classification_csv)
        mock_db.exec.return_value.first.return_value = sample_file

        t = MagicMock()
        t.transformation = "Drop Column"
        t.feature = "species"

        body, status = preprocess_data(mock_db, file_id, [t])

        assert status == 200
        df = pd.read_csv(classification_csv / "iris.csv")
        assert "species" not in df.columns

    @patch("app.services.data_upload.get_settings")
    @patch("app.services.data_process.get_settings")
    def test_drop_column_refreshes_the_columns_cache(
        self, mock_settings, mock_upload_settings, mock_db, file_id, sample_file, classification_csv
    ):
        """A transformation that changes the header must not leave
        DataFile.columns (and therefore the file-list response) describing
        the pre-transform file (#119)."""
        mock_settings.return_value.upload_folder = str(classification_csv)
        mock_upload_settings.return_value.upload_folder = str(classification_csv)
        sample_file.columns = ["sepal_length", "sepal_width", "species"]
        sample_file.row_count = 4
        mock_db.exec.return_value.first.return_value = sample_file

        t = MagicMock()
        t.transformation = "Drop Column"
        t.feature = "species"

        body, status = preprocess_data(mock_db, file_id, [t])

        assert status == 200
        # The cache on the DataFile row itself is refreshed...
        assert sample_file.columns == ["sepal_length", "sepal_width"]
        assert sample_file.row_count == 4

        # ...and get_all_files_service reports it, not the stale cache.
        mock_db.exec.side_effect = [
            MagicMock(one=MagicMock(return_value=1)),
            MagicMock(all=MagicMock(return_value=[sample_file])),
        ]
        list_body, list_status = get_all_files_service(mock_db)

        assert list_status == 200
        assert list_body["data"][0]["fields"] == ["sepal_length", "sepal_width"]

    @pytest.mark.parametrize(
        "features",
        [["species"], ["sepal_length", "sepal_width", "species"]],
        ids=["last_column", "all_columns"],
    )
    @patch("app.services.data_process.get_settings")
    def test_drop_column_rejects_removing_every_column(
        self, mock_settings, mock_db, file_id, sample_file, tmp_path, features
    ):
        """Dropping every remaining column returns 422 and leaves the file untouched."""
        csv = tmp_path / "iris.csv"
        pd.DataFrame({name: [1.0, 2.0] for name in features}).to_csv(csv, index=False)
        original = csv.read_bytes()
        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = sample_file

        transformations = []
        for feature in features:
            t = MagicMock()
            t.transformation = "Drop Column"
            t.feature = feature
            transformations.append(t)

        body, status = preprocess_data(mock_db, file_id, transformations)

        assert status == 422
        assert body["success"] is False
        assert "no columns" in body["message"]
        assert csv.read_bytes() == original
        assert not (tmp_path / "iris.csv.bak").exists()
        mock_db.commit.assert_not_called()

    @patch("app.services.data_process.get_settings")
    def test_untouched_columns_keep_their_original_text(self, mock_settings, mock_db, file_id, sample_file, tmp_path):
        """Scaling one column and dropping rows on another must not rewrite any other value."""
        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = sample_file
        (tmp_path / "iris.csv").write_text(
            "customer_id,country,children,order_id,income\n"
            "000001,NA,3,890571324751830420,10\n"
            ",US,1,890636646553588911,20\n"
            "000003,None,,,30\n"
        )
        drop_missing = MagicMock(transformation="Drop Missing Rows", feature="customer_id")
        scale = MagicMock(transformation="Min-Max Normalization", feature="income")

        _, status = preprocess_data(mock_db, file_id, [drop_missing, scale])

        assert status == 200
        assert (tmp_path / "iris.csv").read_text().splitlines() == [
            "customer_id,country,children,order_id,income",
            "000001,NA,3,890571324751830420,0.0",
            "000003,None,,,1.0",
        ]

    @patch("app.services.data_process.get_settings")
    def test_categorical_to_numerical(self, mock_settings, mock_db, file_id, sample_file, classification_csv):
        mock_settings.return_value.upload_folder = str(classification_csv)
        mock_db.exec.return_value.first.return_value = sample_file

        t = MagicMock()
        t.transformation = "Categorical to Numerical"
        t.feature = "species"

        body, status = preprocess_data(mock_db, file_id, [t])

        assert status == 200
        df = pd.read_csv(classification_csv / "iris.csv")
        assert pd.api.types.is_integer_dtype(df["species"])

    @patch("app.services.data_process.get_settings")
    def test_one_hot_encoding(self, mock_settings, mock_db, file_id, sample_file, classification_csv):
        mock_settings.return_value.upload_folder = str(classification_csv)
        mock_db.exec.return_value.first.return_value = sample_file

        t = MagicMock()
        t.transformation = "One Hot Encoding"
        t.feature = "species"

        body, status = preprocess_data(mock_db, file_id, [t])

        assert status == 200
        df = pd.read_csv(classification_csv / "iris.csv")
        assert "species" not in df.columns
        assert any("species" in col for col in df.columns)

    @patch("app.services.data_process.get_settings")
    def test_one_hot_encoding_rejects_existing_column_name(
        self, mock_settings, mock_db, file_id, sample_file, tmp_path
    ):
        """A dummy column named like an existing column must not produce duplicate headers."""
        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = sample_file
        sample_file.columns = ["a", "a_x"]
        original = "a,a_x\nx,5\ny,6\n"
        (tmp_path / "iris.csv").write_text(original)

        t = MagicMock()
        t.transformation = "One Hot Encoding"
        t.feature = "a"

        body, status = preprocess_data(mock_db, file_id, [t])

        assert status == 422
        assert body["success"] is False
        assert "'a_x'" in body["message"]
        assert (tmp_path / "iris.csv").read_text() == original
        assert not (tmp_path / "iris.csv.bak").exists()
        assert sample_file.columns == ["a", "a_x"]
        mock_db.commit.assert_not_called()

    @patch("app.services.data_process.get_settings")
    def test_one_hot_encoding_rejects_column_from_earlier_step(
        self, mock_settings, mock_db, file_id, sample_file, tmp_path
    ):
        """A dummy column created earlier in the same request counts as existing."""
        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = sample_file
        original = "a,a_b,c\nb_x,x,1\nq,y,2\n"
        (tmp_path / "iris.csv").write_text(original)

        first = MagicMock()
        first.transformation = "One Hot Encoding"
        first.feature = "a"
        second = MagicMock()
        second.transformation = "One Hot Encoding"
        second.feature = "a_b"

        body, status = preprocess_data(mock_db, file_id, [first, second])

        assert status == 422
        assert "'a_b_x'" in body["message"]
        assert (tmp_path / "iris.csv").read_text() == original

    @patch("app.services.data_process.get_settings")
    def test_one_hot_encoding_without_collision(self, mock_settings, mock_db, file_id, sample_file, tmp_path):
        """Columns that share a prefix but not a name are left alone."""
        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = sample_file
        (tmp_path / "iris.csv").write_text("a,a_z\nx,5\ny,6\n")

        t = MagicMock()
        t.transformation = "One Hot Encoding"
        t.feature = "a"

        body, status = preprocess_data(mock_db, file_id, [t])

        assert status == 200
        assert (tmp_path / "iris.csv").read_text().splitlines()[0] == "a_z,a_x,a_y"

    @patch("app.services.data_process.get_settings")
    def test_one_hot_encoding_rejects_all_missing_column(self, mock_settings, mock_db, file_id, sample_file, tmp_path):
        """An all-missing column has no categories, so encoding must not silently delete it."""
        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = sample_file
        original = "city,age\n,10\n,20\n"
        (tmp_path / "iris.csv").write_text(original)

        t = MagicMock()
        t.transformation = "One Hot Encoding"
        t.feature = "city"
        t.params = None

        body, status = preprocess_data(mock_db, file_id, [t])

        assert status == 422
        assert body["success"] is False
        assert "only missing values" in body["message"]
        assert (tmp_path / "iris.csv").read_text() == original

    @patch("app.services.data_process.get_settings")
    def test_empty_transformations_rejected_without_touching_file(
        self, mock_settings, mock_db, file_id, sample_file, tmp_path
    ):
        """An empty transformation list must not rewrite the CSV or its backup."""
        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = sample_file
        original = "id,code,val\n001,NA,1.50\n002,yes,2.00\n"
        (tmp_path / "iris.csv").write_text(original)

        body, status = preprocess_data(mock_db, file_id, [])

        assert status == 422
        assert body["success"] is False
        assert (tmp_path / "iris.csv").read_text() == original
        assert not (tmp_path / "iris.csv.bak").exists()

    def test_empty_transformations_rejected_by_schema(self):
        from pydantic import ValidationError

        from app.schemas.data_process import PreprocessRequest

        with pytest.raises(ValidationError):
            PreprocessRequest(transformations=[])

    def test_file_not_in_db(self, mock_db, file_id):
        mock_db.exec.return_value.first.return_value = None

        body, status = preprocess_data(mock_db, file_id, [])

        assert status == 400
        assert body["success"] is False

    @patch("app.services.data_process.get_settings")
    def test_missing_column(self, mock_settings, mock_db, file_id, sample_file, classification_csv):
        """Dropping a column that doesn't exist returns a 422 error."""
        mock_settings.return_value.upload_folder = str(classification_csv)
        mock_db.exec.return_value.first.return_value = sample_file

        t = MagicMock()
        t.transformation = "Drop Column"
        t.feature = "nonexistent_column"

        body, status = preprocess_data(mock_db, file_id, [t])

        assert status == 422
        assert body["success"] is False

    @pytest.mark.parametrize(
        ("transformation", "params"),
        [
            ("Min-Max Normalization", None),
            ("Z-score Standardization", None),
            ("Clip Outliers", {"method": "iqr"}),
            ("Clip Outliers", {"method": "zscore"}),
            ("Clip Outliers", {"method": "percentile"}),
        ],
    )
    @patch("app.services.data_process.get_settings")
    def test_rejects_infinite_values_in_statistical_transforms(
        self, mock_settings, mock_db, file_id, tmp_path, transformation, params
    ):
        """inf/-inf make min/max/mean/std/quantiles non-finite, so these
        transforms must reject the column instead of silently corrupting it."""
        csv_path = tmp_path / "inf_scale.csv"
        csv_path.write_text("x\n10.0\n20.0\ninf\n", encoding="utf-8")

        inf_file = MagicMock(spec=DataFile)
        inf_file.id = file_id
        inf_file.file_name = "inf_scale"
        inf_file.file_type = "csv"
        inf_file.disk_name = "inf_scale.csv"

        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = inf_file

        t = MagicMock()
        t.transformation = transformation
        t.feature = "x"
        t.params = params

        body, status = preprocess_data(mock_db, file_id, [t])

        assert status == 422
        assert body["success"] is False
        assert "non-finite" in body["message"]
        # The request fails before writing, so the dataset is left intact.
        assert pd.read_csv(csv_path)["x"].tolist() == [10.0, 20.0, float("inf")]

    @patch("app.services.data_process.get_settings")
    def test_min_max_still_allows_missing_values(self, mock_settings, mock_db, file_id, tmp_path):
        """NaN is not non-finite: it must stay allowed and be ignored by the stats."""
        csv_path = tmp_path / "nan_scale.csv"
        csv_path.write_text("x\n10.0\nNaN\n20.0\n", encoding="utf-8")

        nan_file = MagicMock(spec=DataFile)
        nan_file.id = file_id
        nan_file.file_name = "nan_scale"
        nan_file.file_type = "csv"
        nan_file.disk_name = "nan_scale.csv"

        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.return_value = nan_file

        t = MagicMock()
        t.transformation = "Min-Max Normalization"
        t.feature = "x"
        t.params = None

        body, status = preprocess_data(mock_db, file_id, [t])

        assert status == 200
        saved = pd.read_csv(csv_path)["x"].tolist()
        assert saved[0] == 0.0
        assert pd.isna(saved[1])
        assert saved[2] == 1.0

    @patch("app.services.data_process.get_settings")
    def test_fill_missing_mode_preserves_leading_zeros(self, mock_settings, mock_db, file_id, sample_file, tmp_path):
        """Fill Missing Values (mode) must not strip leading zeros from values like ZIP codes."""
        csv_path = tmp_path / "zips.csv"
        csv_path.write_text("customer,zip\nAsha,02139\nBen,\nCara,00501\nDev,02139\n", encoding="utf-8")
        sample_file.disk_name = "zips.csv"
        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.side_effect = [sample_file, None]

        t = MagicMock()
        t.transformation = "Fill Missing Values"
        t.feature = "zip"
        t.params = {"strategy": "mode"}

        body, status = preprocess_data(mock_db, file_id, [t])

        assert status == 200
        assert body["success"] is True
        result = pd.read_csv(csv_path, dtype=str)
        assert list(result["zip"]) == ["02139", "02139", "00501", "02139"]

    @patch("app.services.data_process.get_settings")
    def test_fill_missing_constant_preserves_leading_zeros(
        self, mock_settings, mock_db, file_id, sample_file, tmp_path
    ):
        """Fill Missing Values (constant='00000') must preserve leading zeros in the filled CSV."""
        csv_path = tmp_path / "zips.csv"
        csv_path.write_text("customer,zip\nAsha,02139\nBen,\nCara,00501\n", encoding="utf-8")
        sample_file.disk_name = "zips.csv"
        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.side_effect = [sample_file, None]

        t = MagicMock()
        t.transformation = "Fill Missing Values"
        t.feature = "zip"
        t.params = {"strategy": "constant", "fill_value": "00000"}

        body, status = preprocess_data(mock_db, file_id, [t])

        assert status == 200
        assert body["success"] is True
        result = pd.read_csv(csv_path, dtype=str)
        assert list(result["zip"]) == ["02139", "00000", "00501"]

    @patch("app.services.data_process.get_settings")
    def test_fill_missing_preserves_numeric_for_auto_and_chained_transforms(
        self, mock_settings, mock_db, file_id, sample_file, tmp_path
    ):
        """Auto strategy and chained numeric transforms must keep numeric dtype."""
        csv_path = tmp_path / "nums.csv"
        csv_path.write_text("id,val\na,05\nb,\nc,07\n", encoding="utf-8")
        sample_file.disk_name = "nums.csv"
        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.side_effect = [sample_file, None]

        t_fill = MagicMock()
        t_fill.transformation = "Fill Missing Values"
        t_fill.feature = "val"
        t_fill.params = {"strategy": "auto"}

        t_scale = MagicMock()
        t_scale.transformation = "Min-Max Normalization"
        t_scale.feature = "val"
        t_scale.params = None

        body, status = preprocess_data(mock_db, file_id, [t_fill, t_scale])

        assert status == 200
        assert body["success"] is True
        result = pd.read_csv(csv_path)
        assert list(result["val"]) == pytest.approx([0.0, 0.5, 1.0])

    @patch("app.services.data_process.get_settings")
    def test_fill_missing_decimal_zero_prefix_stays_numeric(
        self, mock_settings, mock_db, file_id, sample_file, tmp_path
    ):
        """Decimals like '00.5' must not be misclassified as zero-padded identifiers."""
        csv_path = tmp_path / "dec.csv"
        csv_path.write_text("id,rate\na,00.5\nb,\nc,05.25\n", encoding="utf-8")
        sample_file.disk_name = "dec.csv"
        mock_settings.return_value.upload_folder = str(tmp_path)
        mock_db.exec.return_value.first.side_effect = [sample_file, None]

        t = MagicMock()
        t.transformation = "Fill Missing Values"
        t.feature = "rate"
        t.params = {"strategy": "mode"}

        body, status = preprocess_data(mock_db, file_id, [t])

        assert status == 200
        assert body["success"] is True
        result = pd.read_csv(csv_path)
        assert pd.api.types.is_numeric_dtype(result["rate"])


class TestDataProcessPathAndPaginationGuards:
    def test_get_file_path_rejects_upload_root_and_traversal(self, tmp_path):
        from app.services.data_process import _get_file_path

        with patch("app.services.data_process.get_settings") as mock_settings:
            mock_settings.return_value.upload_folder = str(tmp_path)
            for bad_name in ("", ".", "../escape.csv"):
                f = MagicMock()
                f.disk_name = bad_name
                with pytest.raises(ValueError, match="Path traversal detected"):
                    _get_file_path(f)

    def test_get_all_targets_rejects_invalid_pagination(self, mock_db):
        for offset, limit in [(-1, 10), (0, 0), (0, 201)]:
            body, status = get_all_targets_service(mock_db, offset=offset, limit=limit)
            assert status == 400
            assert body["success"] is False
