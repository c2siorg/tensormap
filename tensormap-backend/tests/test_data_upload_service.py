import os
import uuid
import zipfile
import zlib
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from sqlalchemy.exc import SQLAlchemyError

from app.models.data import DataFile, DataProcess, ImageProperties
from app.models.project import Project
from app.services.data_upload import (
    add_file_service,
    delete_one_file_by_id_service,
    get_all_files_service,
)


@pytest.fixture()
def file_id():
    return uuid.uuid4()


@pytest.fixture()
def mock_db():
    return MagicMock()


@pytest.fixture()
def sample_file(file_id):
    f = MagicMock(spec=DataFile)
    f.id = file_id
    f.disk_name = "some_file.csv"
    f.file_type = "csv"
    return f


class TestDeleteOneFileById:
    def test_returns_400_when_file_not_found(self, mock_db, file_id):
        mock_db.exec.return_value.first.return_value = None
        body, status = delete_one_file_by_id_service(mock_db, file_id)
        assert status == 400
        assert body["success"] is False

    def test_happy_path_deletes_db_and_disk(self, mock_db, file_id, sample_file):
        r1, r2, r3 = MagicMock(), MagicMock(), MagicMock()
        r1.first.return_value = sample_file
        r2.all.return_value = []
        r3.all.return_value = []
        mock_db.exec.side_effect = [r1, r2, r3]

        with (
            patch("app.services.data_upload.os.remove") as mock_remove,
            patch("app.services.data_upload.get_settings") as mock_settings,
        ):
            mock_settings.return_value.upload_folder = "/tmp"
            body, status = delete_one_file_by_id_service(mock_db, file_id)

        assert status == 200
        assert body["success"] is True
        mock_db.delete.assert_called_once_with(sample_file)
        mock_db.commit.assert_called_once()
        mock_remove.assert_called_once()

    def test_disk_removed_after_db_commit(self, mock_db, file_id, sample_file):
        r1, r2, r3 = MagicMock(), MagicMock(), MagicMock()
        r1.first.return_value = sample_file
        r2.all.return_value = []
        r3.all.return_value = []
        mock_db.exec.side_effect = [r1, r2, r3]

        call_order = []
        mock_db.commit.side_effect = lambda: call_order.append("commit")

        with (
            patch("app.services.data_upload.os.remove", side_effect=lambda p: call_order.append("remove")),
            patch("app.services.data_upload.get_settings") as mock_settings,
        ):
            mock_settings.return_value.upload_folder = "/tmp"
            delete_one_file_by_id_service(mock_db, file_id)

        assert call_order == ["commit", "remove"], f"Expected commit before remove, got {call_order}"

    def test_db_delete_failure_does_not_remove_disk(self, mock_db, file_id, sample_file):
        """If db.commit() raises, the disk file must NOT be removed."""
        r1, r2, r3 = MagicMock(), MagicMock(), MagicMock()
        r1.first.return_value = sample_file
        r2.all.return_value = []
        r3.all.return_value = []
        mock_db.exec.side_effect = [r1, r2, r3]
        mock_db.commit.side_effect = SQLAlchemyError("DB commit failed")

        removed = []

        with (
            patch("app.services.data_upload.os.remove", side_effect=lambda p: removed.append(p)),
            patch("app.services.data_upload.get_settings") as mock_settings,
        ):
            mock_settings.return_value.upload_folder = "/tmp"
            body, status = delete_one_file_by_id_service(mock_db, file_id)

        assert status == 500
        assert len(removed) == 0, f"os.remove was called despite commit failure: {removed}"

    def test_nulls_all_model_basic_file_ids(self, mock_db, file_id, sample_file):
        mb1, mb2 = MagicMock(), MagicMock()
        mb1.file_id = file_id
        mb2.file_id = file_id
        r1, r2, r3 = MagicMock(), MagicMock(), MagicMock()
        r1.first.return_value = sample_file
        r2.all.return_value = [mb1, mb2]
        r3.all.return_value = []
        mock_db.exec.side_effect = [r1, r2, r3]

        with (
            patch("app.services.data_upload.os.remove"),
            patch("app.services.data_upload.get_settings") as mock_settings,
        ):
            mock_settings.return_value.upload_folder = "/tmp"
            delete_one_file_by_id_service(mock_db, file_id)

        assert mb1.file_id is None
        assert mb2.file_id is None
        assert mock_db.add.call_count >= 2

    def test_deletes_data_process_record_for_csv_file(self, mock_db, file_id, sample_file):
        dp = MagicMock()
        r1, r2, r3 = MagicMock(), MagicMock(), MagicMock()
        r1.first.return_value = sample_file
        r2.all.return_value = []
        r3.all.return_value = [dp]
        mock_db.exec.side_effect = [r1, r2, r3]

        with (
            patch("app.services.data_upload.os.remove"),
            patch("app.services.data_upload.get_settings") as mock_settings,
        ):
            mock_settings.return_value.upload_folder = "/tmp"
            body, status = delete_one_file_by_id_service(mock_db, file_id)

        assert status == 200
        assert body["success"] is True
        mock_db.delete.assert_any_call(dp)
        mock_db.delete.assert_any_call(sample_file)
        mock_db.commit.assert_called_once()

    def test_deletes_image_properties_record_for_zip_file(self, mock_db, file_id):
        zip_file = MagicMock(spec=DataFile)
        zip_file.id = file_id
        zip_file.disk_name = "dataset_12345678.zip"
        zip_file.file_type = "zip"

        img_props = MagicMock()
        r1, r2, r3, r4 = MagicMock(), MagicMock(), MagicMock(), MagicMock()
        r1.first.return_value = zip_file
        r2.all.return_value = []
        r3.all.return_value = []
        r4.first.return_value = img_props
        mock_db.exec.side_effect = [r1, r2, r3, r4]

        with (
            patch("app.services.data_upload.os.remove"),
            patch("app.services.data_upload.shutil.rmtree"),
            patch("app.services.data_upload.get_settings") as mock_settings,
        ):
            mock_settings.return_value.upload_folder = "/tmp"
            body, status = delete_one_file_by_id_service(mock_db, file_id)

        assert status == 200
        assert body["success"] is True
        mock_db.delete.assert_any_call(img_props)
        mock_db.delete.assert_any_call(zip_file)
        mock_db.commit.assert_called_once()

    def test_zip_file_deletion_succeeds_with_foreign_keys(self, tmp_path):
        from sqlalchemy import create_engine, event
        from sqlmodel import Session, SQLModel, select

        engine = create_engine("sqlite:///:memory:")

        @event.listens_for(engine, "connect")
        def set_sqlite_pragma(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        SQLModel.metadata.create_all(engine)

        test_file_id = uuid.uuid4()
        with Session(engine) as session:
            df = DataFile(
                id=test_file_id,
                file_name="images",
                file_type="zip",
                disk_name="images_test.zip",
            )
            props = ImageProperties(
                id=test_file_id,
                image_size=224,
                batch_size=32,
                color_mode="rgb",
                label_mode="int",
            )
            session.add(df)
            session.add(props)
            session.commit()

        with (
            Session(engine) as session,
            patch("app.services.data_upload.get_settings") as mock_settings,
            patch("app.services.data_upload.os.remove"),
            patch("app.services.data_upload.shutil.rmtree"),
        ):
            mock_settings.return_value.upload_folder = str(tmp_path)
            body, status = delete_one_file_by_id_service(session, test_file_id)

        assert status == 200
        assert body["success"] is True

        with Session(engine) as session:
            assert session.exec(select(DataFile).where(DataFile.id == test_file_id)).first() is None
            assert session.exec(select(ImageProperties).where(ImageProperties.id == test_file_id)).first() is None

    def test_csv_file_with_target_deletion_succeeds_with_foreign_keys(self, tmp_path):
        from sqlalchemy import create_engine, event
        from sqlmodel import Session, SQLModel, select

        engine = create_engine("sqlite:///:memory:")

        @event.listens_for(engine, "connect")
        def set_sqlite_pragma(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        SQLModel.metadata.create_all(engine)

        test_file_id = uuid.uuid4()
        with Session(engine) as session:
            df = DataFile(
                id=test_file_id,
                file_name="iris.csv",
                file_type="csv",
                disk_name="iris_test.csv",
            )
            dp = DataProcess(
                file_id=test_file_id,
                target="species",
            )
            session.add(df)
            session.add(dp)
            session.commit()

        with (
            Session(engine) as session,
            patch("app.services.data_upload.get_settings") as mock_settings,
            patch("app.services.data_upload.os.remove"),
        ):
            mock_settings.return_value.upload_folder = str(tmp_path)
            body, status = delete_one_file_by_id_service(session, test_file_id)

        assert status == 200
        assert body["success"] is True

        with Session(engine) as session:
            assert session.exec(select(DataFile).where(DataFile.id == test_file_id)).first() is None
            assert session.exec(select(DataProcess).where(DataProcess.file_id == test_file_id)).first() is None

    def test_data_process_fk_has_ondelete_cascade(self):
        from sqlalchemy import create_engine, delete, event
        from sqlmodel import Session, SQLModel, select

        fks = [fk for fk in DataProcess.__table__.foreign_keys if fk.parent.name == "file_id"]
        assert len(fks) == 1
        assert fks[0].ondelete == "CASCADE"

        engine = create_engine("sqlite:///:memory:")

        @event.listens_for(engine, "connect")
        def set_sqlite_pragma(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        SQLModel.metadata.create_all(engine)

        test_file_id = uuid.uuid4()
        with Session(engine) as session:
            session.add(DataFile(id=test_file_id, file_name="iris.csv", file_type="csv", disk_name="iris_fk.csv"))
            session.add(DataProcess(file_id=test_file_id, target="species"))
            session.commit()

        with Session(engine) as session:
            session.exec(delete(DataFile).where(DataFile.id == test_file_id))
            session.commit()

        with Session(engine) as session:
            assert session.exec(select(DataProcess).where(DataProcess.file_id == test_file_id)).first() is None


class TestAddFileService:
    @staticmethod
    def _write_file(path, contents):
        with open(path, "w", encoding="utf-8") as uploaded_file:
            uploaded_file.write(contents)

    def _make_fw(self, filename: str, size: int = 100) -> MagicMock:
        fw = MagicMock()
        fw.filename = filename
        fw.file.seek = MagicMock()
        fw.file.tell = MagicMock(return_value=size)
        return fw

    def test_rejects_oversized_file(self):
        db = MagicMock()
        fw = self._make_fw("data.csv", size=300 * 1024 * 1024)
        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = "/tmp/tm_test"
            body, status = add_file_service(db, fw)
        assert status == 413
        assert body["success"] is False

    def test_rejects_when_file_size_unreadable(self):
        db = MagicMock()
        fw = self._make_fw("data.csv")
        fw.file.seek.side_effect = OSError("seek failed")
        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = "/tmp/tm_test"
            body, status = add_file_service(db, fw)
        assert status == 413
        assert body["success"] is False

    def test_csv_happy_path_creates_db_record(self, tmp_path):
        db = MagicMock()
        fw = MagicMock()
        fw.filename = "iris.csv"
        fw.file.seek = MagicMock()
        fw.file.tell = MagicMock(return_value=100)
        fw.save = MagicMock(side_effect=lambda path: self._write_file(path, "a,b\n1,2\n"))

        with (
            patch("app.services.data_upload.get_settings") as ms,
            patch("app.services.data_upload.os.makedirs"),
            patch(
                "app.services.data_upload.pd.read_csv",
                side_effect=[
                    pd.DataFrame(columns=["a", "b"]),
                    pd.DataFrame({"a": [1, 2], "b": [3, 4]}),
                ],
            ),
        ):
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = str(tmp_path)
            body, status = add_file_service(db, fw)

        assert status == 201
        assert body["success"] is True
        db.add.assert_called_once()
        db.commit.assert_called_once()

    @pytest.mark.parametrize("contents", ["a,a\n1,2\n", "a, a \n1,2\n"])
    def test_rejects_duplicate_csv_headers_and_removes_saved_file(self, tmp_path, contents):
        db = MagicMock()
        fw = MagicMock()
        fw.filename = "duplicate.csv"
        fw.file.seek = MagicMock()
        fw.file.tell = MagicMock(return_value=len(contents))
        fw.save = MagicMock(side_effect=lambda path: self._write_file(path, contents))

        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = str(tmp_path)
            body, status = add_file_service(db, fw)

        assert status == 400
        assert body["success"] is False
        assert "duplicate column" in body["message"].lower()
        assert "a" in body["message"]
        assert list(tmp_path.iterdir()) == []
        db.add.assert_not_called()
        db.commit.assert_not_called()

    def test_rejects_csv_when_header_cannot_be_read_and_removes_saved_file(self, tmp_path):
        db = MagicMock()
        fw = MagicMock()
        fw.filename = "unreadable.csv"
        fw.file.seek = MagicMock()
        fw.file.tell = MagicMock(return_value=10)
        fw.save = MagicMock(side_effect=lambda path: self._write_file(path, "a,b\n1,2\n"))

        with (
            patch("app.services.data_upload.get_settings") as ms,
            patch("app.services.data_upload.csv.reader", side_effect=OSError("read failed")),
        ):
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = str(tmp_path)
            body, status = add_file_service(db, fw)

        assert status == 400
        assert body["success"] is False
        assert "could not read csv column names" in body["message"].lower()
        assert list(tmp_path.iterdir()) == []
        db.add.assert_not_called()
        db.commit.assert_not_called()

    @pytest.mark.parametrize(
        "contents",
        [
            b"id,name,price\n1,apple,2.5\n2,pear, large,3.0\n",
            b'id,name,price\n1,"apple,2.5\n2,pear,3.0\n',
            # A Windows-1252 byte after the first 8 KB passes the header check.
            b"id,name,price\n" + b"1,item,1.5\n" * 1000 + "2,caf\xe9,4.0\n".encode("cp1252"),
            # A chunked read does not report this row.
            b"id,name,price\n" + b"1,item,1.5\n" * 10_000 + b"2,pear,large,3.0\n",
        ],
        ids=["extra_field", "unclosed_quote", "late_non_utf8_byte", "extra_field_at_chunk_boundary"],
    )
    def test_rejects_csv_that_pandas_cannot_parse_and_removes_saved_file(self, tmp_path, contents):
        db = MagicMock()
        fw = self._make_fw("broken.csv", size=len(contents))

        def save(path):
            with open(path, "wb") as uploaded_file:
                uploaded_file.write(contents)

        fw.save = MagicMock(side_effect=save)

        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = str(tmp_path)
            body, status = add_file_service(db, fw)

        assert status == 400
        assert body["success"] is False
        assert "could not parse csv file" in body["message"].lower()
        assert list(tmp_path.iterdir()) == []
        db.add.assert_not_called()
        db.commit.assert_not_called()

    @pytest.mark.parametrize("error", [MemoryError, OSError])
    def test_row_count_resource_error_does_not_reject_the_upload(self, tmp_path, error):
        db = MagicMock()
        fw = self._make_fw("wide.csv", size=8)
        fw.save = MagicMock(side_effect=lambda path: self._write_file(path, "a,b\n1,2\n"))

        with (
            patch("app.services.data_upload.get_settings") as ms,
            patch("app.services.data_upload.read_csv_columns", return_value=["a", "b"]),
            patch("app.services.data_upload.pd.read_csv", side_effect=error),
        ):
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = str(tmp_path)
            body, status = add_file_service(db, fw)

        assert status == 201, body
        assert db.add.call_args.args[0].row_count is None

    @pytest.mark.parametrize("error", [MemoryError, OSError])
    def test_header_and_row_count_resource_errors_do_not_reject_the_upload(self, tmp_path, error):
        db = MagicMock()
        fw = self._make_fw("wide.csv", size=8)
        fw.save = MagicMock(side_effect=lambda path: self._write_file(path, "a,b\n1,2\n"))

        with (
            patch("app.services.data_upload.get_settings") as ms,
            patch("app.shared.csv_columns.pd.read_csv", side_effect=error),
        ):
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = str(tmp_path)
            body, status = add_file_service(db, fw)

        assert status == 201, body
        record = db.add.call_args.args[0]
        assert record.columns is None
        assert record.row_count is None

    def test_header_only_csv_is_still_accepted(self, tmp_path):
        db = MagicMock()
        fw = self._make_fw("header_only.csv", size=6)
        fw.save = MagicMock(side_effect=lambda path: self._write_file(path, "a,b,c\n"))

        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = str(tmp_path)
            body, status = add_file_service(db, fw)

        assert status == 201, body
        record = db.add.call_args.args[0]
        assert record.columns == ["a", "b", "c"]
        assert record.row_count == 0

    def test_valid_csv_is_saved_and_recorded(self, tmp_path):
        db = MagicMock()
        fw = MagicMock()
        fw.filename = "valid.csv"
        fw.file.seek = MagicMock()
        fw.file.tell = MagicMock(return_value=20)
        fw.save = MagicMock(side_effect=lambda path: self._write_file(path, "a,b\n1,2\n"))

        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = str(tmp_path)
            body, status = add_file_service(db, fw)

        assert status == 201
        assert body["success"] is True
        assert len(list(tmp_path.iterdir())) == 1
        db.add.assert_called_once()
        db.commit.assert_called_once()

    def test_filename_with_path_is_saved_inside_upload_folder(self, tmp_path):
        db = MagicMock()
        fw = MagicMock()
        fw.filename = "../../escaped.csv"
        fw.file.seek = MagicMock()
        fw.file.tell = MagicMock(return_value=100)
        saved = []

        def save(path):
            saved.append(path)
            self._write_file(path, "a,b\n1,2\n")

        fw.save = MagicMock(side_effect=save)

        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = str(tmp_path)
            body, status = add_file_service(db, fw)

        assert status == 201
        assert os.path.dirname(saved[0]) == str(tmp_path)
        record = db.add.call_args.args[0]
        assert record.disk_name.startswith("escaped_")

    @pytest.mark.parametrize("bad_filename", ["data.csv/../../evil", "notes.txt", "archive.tar.gz"])
    def test_rejects_disallowed_or_traversal_extension(self, tmp_path, bad_filename):
        db = MagicMock()
        fw = MagicMock()
        fw.filename = bad_filename
        fw.file.seek = MagicMock()
        fw.file.tell = MagicMock(return_value=100)
        fw.save = MagicMock()

        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = str(tmp_path)
            body, status = add_file_service(db, fw)

        assert status == 400
        assert body["success"] is False
        assert "Only CSV and ZIP" in body["message"]
        fw.save.assert_not_called()
        db.add.assert_not_called()

    def test_zip_happy_path_creates_db_record_and_image_properties(self, tmp_path):
        db = MagicMock()
        fw = MagicMock()
        fw.filename = "dataset.zip"
        fw.file.seek = MagicMock()
        fw.file.tell = MagicMock(return_value=500)
        fw.save = MagicMock(side_effect=lambda p: None)

        with (
            patch("app.services.data_upload.get_settings") as ms,
            patch("app.services.data_upload.os.makedirs"),
            patch("app.services.data_upload.zipfile.ZipFile") as mzf,
        ):
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = str(tmp_path)

            mock_zf = MagicMock()
            mock_zf.__enter__ = MagicMock(return_value=mock_zf)
            mock_zf.__exit__ = MagicMock(return_value=False)
            mock_zf.namelist.return_value = ["img/cat.png"]
            mock_info = MagicMock()
            mock_info.file_size = 500
            mock_zf.getinfo.return_value = mock_info
            mzf.return_value = mock_zf

            body, status = add_file_service(db, fw)

        assert status == 201
        assert body["success"] is True
        assert db.add.call_count == 2
        db.flush.assert_called_once()
        db.commit.assert_called_once()

    def test_zip_path_traversal_rejected(self, tmp_path):
        db = MagicMock()
        fw = MagicMock()
        fw.filename = "evil.zip"
        fw.file.seek = MagicMock()
        fw.file.tell = MagicMock(return_value=100)
        fw.save = MagicMock()

        with (
            patch("app.services.data_upload.get_settings") as ms,
            patch("app.services.data_upload.os.makedirs"),
            patch("app.services.data_upload.zipfile.ZipFile") as mzf,
            patch("app.services.data_upload.os.remove"),
            patch("app.services.data_upload.shutil.rmtree"),
        ):
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = str(tmp_path)

            mock_zf = MagicMock()
            mock_zf.__enter__ = MagicMock(return_value=mock_zf)
            mock_zf.__exit__ = MagicMock(return_value=False)
            mock_zf.namelist.return_value = ["../../../etc/passwd"]
            mock_info = MagicMock()
            mock_info.file_size = 50
            mock_zf.getinfo.return_value = mock_info
            mzf.return_value = mock_zf

            body, status = add_file_service(db, fw)

        assert status == 400
        assert body["success"] is False
        assert "traversal" in body["message"].lower()

    def test_rejects_when_project_id_not_found(self):
        db = MagicMock()
        db.get.return_value = None
        fw = self._make_fw("data.csv")
        non_existent_id = uuid.uuid4()

        body, status = add_file_service(db, fw, project_id=non_existent_id)

        assert status == 404
        assert body["success"] is False
        assert body["message"] == "Project not found"
        db.get.assert_called_once_with(Project, non_existent_id)
        fw.file.tell.assert_not_called()

    def test_valid_project_id_persisted_to_data_file(self, tmp_path):
        db = MagicMock()
        project_id = uuid.uuid4()
        db.get.return_value = MagicMock(spec=Project, id=project_id)
        fw = self._make_fw("iris.csv", size=100)
        fw.save = MagicMock(side_effect=lambda path: self._write_file(path, "a,b\n1,2\n"))

        with (
            patch("app.services.data_upload.get_settings") as ms,
            patch("app.services.data_upload.os.makedirs"),
            patch("app.services.data_upload.read_csv_columns", return_value=["a", "b"]),
            patch("app.services.data_upload.pd.read_csv", return_value=[pd.DataFrame({"a": [1], "b": [2]})]),
        ):
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = str(tmp_path)
            body, status = add_file_service(db, fw, project_id=project_id)

        assert status == 201
        assert body["success"] is True
        record = db.add.call_args.args[0]
        assert record.project_id == project_id

    def test_csv_db_commit_failure_cleans_up_disk_file_and_rolls_back(self, tmp_path):
        db = MagicMock()
        db.commit.side_effect = SQLAlchemyError("DB commit failed")
        fw = self._make_fw("sample.csv", size=100)
        fw.save = MagicMock(side_effect=lambda path: self._write_file(path, "col1\n1\n"))

        with (
            patch("app.services.data_upload.get_settings") as ms,
            patch("app.services.data_upload.os.makedirs"),
            patch("app.services.data_upload.os.remove") as mock_remove,
            patch("app.services.data_upload.read_csv_columns", return_value=["col1"]),
            patch("app.services.data_upload.pd.read_csv", return_value=[pd.DataFrame({"col1": [1]})]),
        ):
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = str(tmp_path)
            body, status = add_file_service(db, fw)

        assert status == 500
        assert body["success"] is False
        assert "database error" in body["message"].lower()
        db.rollback.assert_called_once()
        mock_remove.assert_called_once()

    def test_zip_db_commit_failure_cleans_up_disk_file_and_extracted_folder(self, tmp_path):
        db = MagicMock()
        db.commit.side_effect = SQLAlchemyError("DB commit failed")
        fw = self._make_fw("dataset.zip", size=500)
        fw.save = MagicMock()

        with (
            patch("app.services.data_upload.get_settings") as ms,
            patch("app.services.data_upload.os.makedirs"),
            patch("app.services.data_upload.os.remove") as mock_remove,
            patch("app.services.data_upload.shutil.rmtree") as mock_rmtree,
            patch("app.services.data_upload.zipfile.ZipFile") as mzf,
        ):
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = str(tmp_path)

            mock_zf = MagicMock()
            mock_zf.__enter__ = MagicMock(return_value=mock_zf)
            mock_zf.__exit__ = MagicMock(return_value=False)
            mock_zf.namelist.return_value = ["img/cat.png"]
            mock_info = MagicMock()
            mock_info.file_size = 500
            mock_zf.getinfo.return_value = mock_info
            mzf.return_value = mock_zf

            body, status = add_file_service(db, fw)

        assert status == 500
        assert body["success"] is False
        assert "database error" in body["message"].lower()
        db.rollback.assert_called_once()
        mock_remove.assert_called_once()
        mock_rmtree.assert_called_once()

    def test_zip_corrupted_archive_real_file_cleaned_up(self, tmp_path):
        db = MagicMock()
        fw = self._make_fw("real_corrupted.zip", size=30)
        fw.save = MagicMock(side_effect=lambda path: self._write_file(path, "this is definitely not a zip file"))

        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = str(tmp_path)

            body, status = add_file_service(db, fw)

        assert status == 400
        assert body["success"] is False
        assert "corrupted or not a valid zip" in body["message"].lower()
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize(
        "exc",
        [
            zipfile.BadZipFile("File is not a zip file"),
            zlib.error("Error -3 while decompressing data"),
            EOFError("Compressed file ended before end-of-stream marker"),
            RuntimeError("Unexpected archive runtime error"),
            NotImplementedError("That compression method is not supported"),
        ],
    )
    def test_zip_invalid_or_corrupted_archive_exceptions_rejected(self, tmp_path, exc):
        db = MagicMock()
        fw = self._make_fw("corrupt_archive.zip", size=500)
        fw.save = MagicMock(side_effect=lambda path: self._write_file(path, "dummy archive data"))

        def _fake_extractall(target_dir, members=None):
            os.makedirs(target_dir, exist_ok=True)
            with open(os.path.join(target_dir, "partial.txt"), "w") as f:
                f.write("partial content")
            raise exc

        mock_zf = MagicMock()
        mock_zf.__enter__ = MagicMock(return_value=mock_zf)
        mock_zf.__exit__ = MagicMock(return_value=False)
        mock_zf.namelist.return_value = ["img.png"]
        mock_info = MagicMock()
        mock_info.file_size = 100
        mock_zf.getinfo.return_value = mock_info
        mock_zf.extractall.side_effect = _fake_extractall

        with (
            patch("app.services.data_upload.get_settings") as ms,
            patch("app.services.data_upload.zipfile.ZipFile", return_value=mock_zf),
        ):
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = str(tmp_path)

            body, status = add_file_service(db, fw)

        assert status == 400
        assert body["success"] is False
        assert "corrupted or not a valid zip" in body["message"].lower()
        assert list(tmp_path.iterdir()) == []

    def test_zip_mid_extraction_os_error_cleans_up_partial_directory(self, tmp_path):
        db = MagicMock()
        fw = self._make_fw("dataset.zip", size=500)
        fw.save = MagicMock(side_effect=lambda path: self._write_file(path, "dummy zip bytes"))

        def _fake_extractall(target_dir, members=None):
            os.makedirs(target_dir, exist_ok=True)
            with open(os.path.join(target_dir, "partial.txt"), "w") as f:
                f.write("partial content")
            raise OSError("Disk I/O error during extraction")

        mock_zf = MagicMock()
        mock_zf.__enter__ = MagicMock(return_value=mock_zf)
        mock_zf.__exit__ = MagicMock(return_value=False)
        mock_zf.namelist.return_value = ["img.png"]
        mock_info = MagicMock()
        mock_info.file_size = 100
        mock_zf.getinfo.return_value = mock_info
        mock_zf.extractall.side_effect = _fake_extractall

        with (
            patch("app.services.data_upload.get_settings") as ms,
            patch("app.services.data_upload.zipfile.ZipFile", return_value=mock_zf),
        ):
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = str(tmp_path)

            body, status = add_file_service(db, fw)

        assert status == 500
        assert body["success"] is False
        assert body["message"] == "Error extracting ZIP archive."
        assert list(tmp_path.iterdir()) == []

    def test_zip_os_error_during_directory_creation_cleans_up_uploaded_file(self, tmp_path):
        db = MagicMock()
        fw = self._make_fw("dataset.zip", size=500)
        fw.save = MagicMock(side_effect=lambda path: self._write_file(path, "dummy zip bytes"))

        orig_makedirs = os.makedirs

        def _fake_makedirs(path, *args, **kwargs):
            if str(path) != str(tmp_path):
                raise OSError("Permission denied")
            return orig_makedirs(path, *args, **kwargs)

        with (
            patch("app.services.data_upload.get_settings") as ms,
            patch("app.services.data_upload.os.makedirs", side_effect=_fake_makedirs),
        ):
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = str(tmp_path)

            body, status = add_file_service(db, fw)

        assert status == 500
        assert body["success"] is False
        assert body["message"] == "Error extracting ZIP archive."
        assert list(tmp_path.iterdir()) == []

    def test_zip_encrypted_archive_returns_distinct_message_and_cleans_up(self, tmp_path):
        db = MagicMock()
        fw = self._make_fw("encrypted.zip", size=500)
        fw.save = MagicMock(side_effect=lambda path: self._write_file(path, "dummy archive data"))

        mock_zf = MagicMock()
        mock_zf.__enter__ = MagicMock(return_value=mock_zf)
        mock_zf.__exit__ = MagicMock(return_value=False)
        mock_zf.namelist.return_value = ["img.png"]
        mock_info = MagicMock()
        mock_info.file_size = 100
        mock_zf.getinfo.return_value = mock_info
        mock_zf.extractall.side_effect = RuntimeError("File 'img.png' is encrypted, password required for extraction")

        with (
            patch("app.services.data_upload.get_settings") as ms,
            patch("app.services.data_upload.zipfile.ZipFile", return_value=mock_zf),
        ):
            ms.return_value.max_content_length = 200 * 1024 * 1024
            ms.return_value.upload_folder = str(tmp_path)

            body, status = add_file_service(db, fw)

        assert status == 400
        assert body["success"] is False
        assert "encrypted" in body["message"].lower()
        assert "corrupted" not in body["message"].lower()
        assert list(tmp_path.iterdir()) == []


class TestGetAllFilesService:
    def test_returns_paginated_files(self):
        db = MagicMock()
        f = MagicMock()
        f.id = uuid.uuid4()
        f.file_name = "train"
        f.file_type = "csv"
        f.disk_name = "train_abc.csv"
        f.columns = ["x", "y"]
        f.row_count = 10

        db.exec.side_effect = [
            MagicMock(one=MagicMock(return_value=1)),
            MagicMock(all=MagicMock(return_value=[f])),
        ]

        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.upload_folder = "/tmp"
            body, status = get_all_files_service(db)

        assert status == 200
        assert body["success"] is True
        assert len(body["data"]) == 1
        assert body["data"][0]["fields"] == ["x", "y"]
        assert body["data"][0]["row_count"] == 10
        assert "pagination" in body

    def test_backfills_columns_for_csv_with_no_cache(self, tmp_path):
        csv_path = tmp_path / "data.csv"
        pd.DataFrame({"a": [1], "b": [2]}).to_csv(csv_path, index=False)

        db = MagicMock()
        f = MagicMock()
        f.id = uuid.uuid4()
        f.file_name = "data"
        f.file_type = "csv"
        f.disk_name = "data.csv"
        f.columns = None
        f.row_count = None

        db.exec.side_effect = [
            MagicMock(one=MagicMock(return_value=1)),
            MagicMock(all=MagicMock(return_value=[f])),
        ]

        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.upload_folder = str(tmp_path)
            body, status = get_all_files_service(db)

        assert status == 200
        assert body["data"][0]["fields"] == ["a", "b"]
        assert body["data"][0]["row_count"] == 1
        db.add.assert_called_once_with(f)
        db.commit.assert_called_once()

    def test_zip_file_has_no_fields(self):
        db = MagicMock()
        f = MagicMock()
        f.id = uuid.uuid4()
        f.file_name = "images"
        f.file_type = "zip"
        f.disk_name = "images.zip"
        f.columns = None
        f.row_count = None

        db.exec.side_effect = [
            MagicMock(one=MagicMock(return_value=1)),
            MagicMock(all=MagicMock(return_value=[f])),
        ]

        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.upload_folder = "/tmp"
            body, status = get_all_files_service(db)

        assert status == 200
        assert body["data"][0]["fields"] == []
        assert body["data"][0]["row_count"] == 0
        assert body["data"][0]["error"] is False

    def test_csv_with_empty_fields_has_error_flag(self):
        db = MagicMock()
        f = MagicMock()
        f.id = uuid.uuid4()
        f.file_name = "corrupt"
        f.file_type = "csv"
        f.disk_name = "corrupt.csv"
        f.columns = []
        f.row_count = 0

        db.exec.side_effect = [
            MagicMock(one=MagicMock(return_value=1)),
            MagicMock(all=MagicMock(return_value=[f])),
        ]

        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.upload_folder = "/tmp"
            body, status = get_all_files_service(db)

        assert status == 200
        assert body["data"][0]["fields"] == []
        assert body["data"][0]["error"] is True

    def test_empty_result_set(self):
        db = MagicMock()
        db.exec.side_effect = [
            MagicMock(one=MagicMock(return_value=0)),
            MagicMock(all=MagicMock(return_value=[])),
        ]

        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.upload_folder = "/tmp"
            body, status = get_all_files_service(db)

        assert status == 200
        assert body["data"] == []
        assert body["pagination"]["total"] == 0

    def test_returns_404_when_project_not_found(self):
        db = MagicMock()
        db.get.return_value = None
        non_existent_id = uuid.uuid4()

        body, status = get_all_files_service(db, project_id=non_existent_id)

        assert status == 404
        assert body["success"] is False
        assert body["message"] == "Project not found"
        db.get.assert_called_once_with(Project, non_existent_id)


class TestDataUploadSecurityAndZipEdges:
    def test_rejects_filename_without_extension(self, tmp_path):
        db = MagicMock()
        fw = MagicMock()
        fw.filename = "no_extension_file"
        fw.file.tell.return_value = 10

        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.upload_folder = str(tmp_path)
            ms.return_value.max_content_length = 1024 * 1024
            body, status = add_file_service(db, fw)

        assert status == 400
        assert body["success"] is False
        assert "missing file extension" in body["message"]

    def test_zip_skips_hidden_entries_and_macosx_metadata(self, tmp_path):
        import io
        import zipfile
        from pathlib import Path

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("cats/real.png", b"pngbytes")
            zf.writestr("cats/._real.png", b"junk")
            zf.writestr("cats/.thumbnails/thumb.png", b"junk")
            zf.writestr(".hidden_cls/ignored.png", b"junk")
            zf.writestr("__MACOSX/cats/._real.png", b"junk")
            zf.writestr(".DS_Store", b"junk")
        zip_bytes = buf.getvalue()

        fw = MagicMock()
        fw.filename = "images.zip"
        fw.file = io.BytesIO(zip_bytes)
        fw.save = lambda p: Path(p).write_bytes(zip_bytes)

        db = MagicMock()
        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.upload_folder = str(tmp_path)
            ms.return_value.max_content_length = 10 * 1024 * 1024
            body, status = add_file_service(db, fw)

        assert status == 201
        assert body["success"] is True

        extract_dirs = [p for p in tmp_path.iterdir() if p.is_dir()]
        assert len(extract_dirs) == 1
        extracted_files = sorted(
            str(p.relative_to(extract_dirs[0]).as_posix()) for p in extract_dirs[0].rglob("*") if p.is_file()
        )
        assert extracted_files == ["cats/real.png"]

    @staticmethod
    def _upload_zip(tmp_path, members):
        import io
        from pathlib import Path

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for member in members:
                zf.writestr(member, b"pngbytes")
        zip_bytes = buf.getvalue()

        fw = MagicMock()
        fw.filename = "images.zip"
        fw.file = io.BytesIO(zip_bytes)
        fw.save = lambda p: Path(p).write_bytes(zip_bytes)

        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.upload_folder = str(tmp_path)
            ms.return_value.max_content_length = 10 * 1024 * 1024
            return add_file_service(MagicMock(), fw)

    @pytest.mark.parametrize(
        ("members", "expected"),
        [
            pytest.param(["pets/cats/1.png", "pets/dogs/1.png"], ["cats/1.png", "dogs/1.png"], id="one-parent"),
            pytest.param(["a/pets/cats/1.png", "a/pets/dogs/1.png"], ["cats/1.png", "dogs/1.png"], id="two-parents"),
            pytest.param(
                ["pets/", "pets/.DS_Store", "pets/cats/1.png", "pets/dogs/1.png", "__MACOSX/pets/cats/._1.png"],
                ["cats/1.png", "dogs/1.png"],
                id="macos-archive",
            ),
            pytest.param(
                ["pets/pets/1.png", "pets/dogs/1.png"], ["dogs/1.png", "pets/1.png"], id="class-named-as-parent"
            ),
            pytest.param(
                ["README.md", "docs/a.txt", "pets/cats/1.png", "pets/dogs/1.png"],
                ["cats/1.png", "dogs/1.png"],
                id="other-files-beside-parent",
            ),
            pytest.param(["cats/1.png", "dogs/1.png"], ["cats/1.png", "dogs/1.png"], id="no-parent"),
            pytest.param(["pets/cats/1.png"], ["pets/cats/1.png"], id="single-class"),
            pytest.param(["pets/1.png", "pets/cats/2.png"], ["pets/1.png", "pets/cats/2.png"], id="images-in-parent"),
            pytest.param(["cats/a/1.png", "dogs/b/1.png"], ["cats/a/1.png", "dogs/b/1.png"], id="nested-classes"),
            pytest.param(
                ["pets/train/cats/1.png", "pets/test/cats/1.png"],
                ["pets/test/cats/1.png", "pets/train/cats/1.png"],
                id="train-test-splits",
            ),
        ],
    )
    def test_zip_class_folders_are_moved_out_of_parent_folders(self, tmp_path, members, expected):
        body, status = self._upload_zip(tmp_path, members)

        assert status == 201, body
        extract_dirs = [p for p in tmp_path.iterdir() if p.is_dir()]
        assert len(extract_dirs) == 1
        root = extract_dirs[0]
        assert sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()) == expected

    def test_zip_failure_while_moving_class_folders_leaves_nothing_behind(self, tmp_path):
        with patch("app.services.data_upload.os.rename", side_effect=OSError("disk error")):
            body, status = self._upload_zip(tmp_path, ["pets/cats/1.png", "pets/dogs/1.png"])

        assert status == 500
        assert body["success"] is False
        assert list(tmp_path.iterdir()) == []

    def test_zip_allows_root_directory_entry(self, tmp_path):
        import io
        import zipfile
        from pathlib import Path

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("./", "")
            zf.writestr("class_a/img.png", b"pngbytes")
        zip_bytes = buf.getvalue()

        fw = MagicMock()
        fw.filename = "images.zip"
        fw.file = io.BytesIO(zip_bytes)
        fw.save = lambda p: Path(p).write_bytes(zip_bytes)

        db = MagicMock()
        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.upload_folder = str(tmp_path)
            ms.return_value.max_content_length = 10 * 1024 * 1024
            body, status = add_file_service(db, fw)

        assert status == 201
        assert body["success"] is True

    def test_zip_rejects_symlink_member(self, tmp_path):
        import io
        import zipfile
        from pathlib import Path

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            info = zipfile.ZipInfo("link.txt")
            info.external_attr = 0o120777 << 16
            zf.writestr(info, "/etc/passwd")
        zip_bytes = buf.getvalue()

        fw = MagicMock()
        fw.filename = "symlink.zip"
        fw.file = io.BytesIO(zip_bytes)
        fw.save = lambda p: Path(p).write_bytes(zip_bytes)

        db = MagicMock()
        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.upload_folder = str(tmp_path)
            ms.return_value.max_content_length = 10 * 1024 * 1024
            body, status = add_file_service(db, fw)

        assert status == 400
        assert body["success"] is False
        assert "symbolic links" in body["message"]

    def test_delete_rejects_path_traversal_disk_name(self, tmp_path):
        db = MagicMock()
        fake_file = MagicMock()
        fake_file.disk_name = "../outside.csv"
        db.exec.return_value.first.return_value = fake_file

        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.upload_folder = str(tmp_path)
            body, status = delete_one_file_by_id_service(db, uuid.uuid4())

        assert status == 400
        assert body["success"] is False
        assert "escapes upload directory" in body["message"]

    def test_get_all_files_rejects_invalid_pagination(self):
        db = MagicMock()
        for offset, limit in [(-1, 10), (0, 0), (0, 101)]:
            body, status = get_all_files_service(db, offset=offset, limit=limit)
            assert status == 400
            assert body["success"] is False

    def test_add_file_service_empty_csv_does_not_crash(self, tmp_path):
        import io
        from pathlib import Path

        fw = MagicMock()
        fw.filename = "empty.csv"
        fw.file = io.BytesIO(b"")
        fw.save = lambda p: Path(p).write_bytes(b"")

        db = MagicMock()
        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.upload_folder = str(tmp_path)
            ms.return_value.max_content_length = 10 * 1024 * 1024
            body, status = add_file_service(db, fw)

        assert status == 400
        assert body["success"] is False
        assert list(tmp_path.iterdir()) == []

    def test_get_all_files_backfill_blocks_traversal_and_handles_empty_csv(self, tmp_path):
        upload_dir = tmp_path / "uploads"
        upload_dir.mkdir()
        (tmp_path / "secret.csv").write_text("secret\n1\n")
        (upload_dir / "empty.csv").write_text("")

        trav_file = MagicMock()
        trav_file.id = uuid.uuid4()
        trav_file.file_name = "secret.csv"
        trav_file.file_type = "csv"
        trav_file.disk_name = "../secret.csv"
        trav_file.columns = None
        trav_file.row_count = None

        empty_file = MagicMock()
        empty_file.id = uuid.uuid4()
        empty_file.file_name = "empty.csv"
        empty_file.file_type = "csv"
        empty_file.disk_name = "empty.csv"
        empty_file.columns = None
        empty_file.row_count = None

        db = MagicMock()
        db.exec.side_effect = [
            MagicMock(one=MagicMock(return_value=2)),
            MagicMock(all=MagicMock(return_value=[trav_file, empty_file])),
        ]

        with patch("app.services.data_upload.get_settings") as ms:
            ms.return_value.upload_folder = str(upload_dir)
            body, status = get_all_files_service(db)

        assert status == 200
        assert body["data"][0]["fields"] == []
        assert body["data"][1]["fields"] == []
