import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime
from threading import Event, current_thread
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session, SQLModel, create_engine

from app.models.data import DataFile
from app.models.ml import ModelBasic
from app.models.project import Project
from app.schemas.project import ProjectCreateRequest, ProjectUpdateRequest
from app.services.project import (
    create_project_service,
    delete_project_service,
    get_all_projects_service,
    get_project_by_id_service,
    update_project_service,
)


@pytest.fixture()
def project_id():
    return uuid.uuid4()


@pytest.fixture()
def mock_db():
    return MagicMock()


@pytest.fixture()
def sample_project(project_id):
    p = MagicMock(spec=Project)
    p.id = project_id
    p.name = "test-project"
    return p


@pytest.fixture()
def sample_csv_file():
    f = MagicMock(spec=DataFile)
    f.disk_name = "data.csv"
    f.file_type = "csv"
    return f


@pytest.fixture()
def sample_zip_file():
    f = MagicMock(spec=DataFile)
    f.disk_name = "images.zip"
    f.file_type = "zip"
    return f


@pytest.fixture()
def sample_model():
    m = MagicMock(spec=ModelBasic)
    m.model_name = "my_model"
    return m


class TestDeleteProjectService:
    def test_returns_404_when_not_found(self, mock_db, project_id):
        mock_db.get.return_value = None
        body, status = delete_project_service(mock_db, project_id)
        assert status == 404
        assert body["success"] is False

    def test_deletes_db_and_removes_files(
        self, mock_db, project_id, sample_project, sample_csv_file, sample_model, tmp_path
    ):
        mock_db.get.return_value = sample_project
        mock_db.exec.return_value.all.side_effect = [
            [sample_csv_file],
            [sample_model],
            [],
        ]

        csv_path = tmp_path / "data.csv"
        csv_path.write_text("col1,col2\n1,2")

        json_path = tmp_path / "my_model.json"
        json_path.write_text("{}")

        with (
            patch("app.services.project.get_settings") as mock_settings,
            patch("app.services.project.MODEL_GENERATION_LOCATION", str(tmp_path)),
            patch("app.services.project.MODEL_GENERATION_TYPE", ".json"),
        ):
            mock_settings.return_value.upload_folder = str(tmp_path)
            body, status = delete_project_service(mock_db, project_id)

        assert status == 200
        assert body["success"] is True
        mock_db.delete.assert_called_once_with(sample_project)
        mock_db.commit.assert_called_once()
        assert not csv_path.exists()
        assert not json_path.exists()

    def test_delete_project_waits_for_preprocess_before_dataset_cleanup(self, tmp_path, monkeypatch):
        """Project cleanup waits for preprocessing, then removes all dataset artifacts."""
        from app.models.data import DataFile
        from app.models.project import Project
        from app.services import data_process as data_process_module
        from app.services import project as project_module
        from app.services.data_process import preprocess_data
        from app.shared.dataset_lock import dataset_operation_lock

        engine = create_engine(
            f"sqlite:///{tmp_path / 'project-delete-race.db'}",
            connect_args={"check_same_thread": False},
        )
        SQLModel.metadata.create_all(engine)
        disk_name = "project-data.csv"
        file_path = tmp_path / disk_name
        pd.DataFrame({"value": [1.0, 2.0, 3.0]}).to_csv(file_path, index=False)
        with Session(engine) as db:
            project = Project(name="delete-race-project")
            db.add(project)
            db.commit()
            db.refresh(project)
            file = DataFile(
                file_name="project-data",
                file_type="csv",
                disk_name=disk_name,
                project_id=project.id,
            )
            db.add(file)
            db.commit()
            db.refresh(file)
            project_id, file_id = project.id, file.id

        preprocess_at_replace = Event()
        release_preprocess = Event()
        project_lock_requested = Event()
        project_lock_acquired = Event()

        @contextmanager
        def observe_project_lock(requested_file_id):
            is_project_worker = current_thread().name.startswith("project-delete")
            if is_project_worker:
                project_lock_requested.set()
            with dataset_operation_lock(requested_file_id):
                if is_project_worker:
                    project_lock_acquired.set()
                yield

        monkeypatch.setattr(project_module, "dataset_operation_lock", observe_project_lock)
        monkeypatch.setattr(
            data_process_module,
            "get_settings",
            lambda: SimpleNamespace(upload_folder=str(tmp_path)),
        )
        monkeypatch.setattr(
            project_module,
            "get_settings",
            lambda: SimpleNamespace(upload_folder=str(tmp_path)),
        )
        monkeypatch.setattr(project_module, "MODEL_GENERATION_LOCATION", str(tmp_path))
        real_replace = os.replace

        def pause_preprocess_replace(source, destination):
            if os.fspath(destination) == os.fspath(file_path):
                preprocess_at_replace.set()
                if not release_preprocess.wait(timeout=5):
                    raise TimeoutError("test did not release preprocessing replacement")
            return real_replace(source, destination)

        monkeypatch.setattr(data_process_module.os, "replace", pause_preprocess_replace)

        def run_preprocess():
            with Session(engine) as db:
                transform = SimpleNamespace(transformation="Min-Max Normalization", feature="value", params=None)
                return preprocess_data(db, file_id, [transform])

        def run_project_delete():
            with Session(engine) as db:
                return delete_project_service(db, project_id)

        try:
            with (
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="preprocess-service") as preprocess_pool,
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="project-delete") as project_pool,
            ):
                preprocess_future = preprocess_pool.submit(run_preprocess)
                assert preprocess_at_replace.wait(timeout=3)
                project_future = project_pool.submit(run_project_delete)
                try:
                    assert project_lock_requested.wait(timeout=3)
                    assert not project_lock_acquired.is_set()
                finally:
                    release_preprocess.set()

                # Project DB deletion commits before its disk cleanup acquires the
                # dataset lock, so preprocessing may report its stale-row commit
                # failure. The project cleanup must still remove its final output.
                assert preprocess_future.result(timeout=5)[1] == 500
                assert project_future.result(timeout=5)[1] == 200

            with Session(engine) as db:
                assert db.get(Project, project_id) is None
                assert db.get(DataFile, file_id) is None
            assert not file_path.exists()
            assert not (tmp_path / f"{disk_name}.bak").exists()
            assert not (tmp_path / f"{disk_name}.tmp").exists()
        finally:
            release_preprocess.set()
            engine.dispose()

    def test_path_traversal_blocked_on_disk_name(self, mock_db, project_id, sample_project, tmp_path):
        malicious = MagicMock(spec=DataFile)
        malicious.disk_name = "../../etc/passwd"
        malicious.file_type = "csv"

        mock_db.get.return_value = sample_project
        mock_db.exec.return_value.all.side_effect = [
            [malicious],
            [],
        ]

        targeted = tmp_path / "etc" / "passwd"
        targeted.parent.mkdir(parents=True)
        targeted.write_text("root:x:0:0:")

        with (
            patch("app.services.project.get_settings") as mock_settings,
            patch("app.services.project.os.remove") as mock_remove,
        ):
            mock_settings.return_value.upload_folder = str(tmp_path)
            delete_project_service(mock_db, project_id)

        mock_remove.assert_not_called()

    def test_path_traversal_blocked_on_model_name(self, mock_db, project_id, sample_project, tmp_path):
        malicious = MagicMock(spec=ModelBasic)
        malicious.model_name = "../../etc/bad"

        mock_db.get.return_value = sample_project
        mock_db.exec.return_value.all.side_effect = [
            [],
            [malicious],
            [],
        ]

        targeted = tmp_path / "etc" / "bad.json"
        targeted.parent.mkdir(parents=True)
        targeted.write_text("{}")

        with (
            patch("app.services.project.get_settings") as mock_settings,
            patch("app.services.project.MODEL_GENERATION_LOCATION", str(tmp_path)),
            patch("app.services.project.MODEL_GENERATION_TYPE", ".json"),
            patch("app.services.project.os.remove") as mock_remove,
        ):
            mock_settings.return_value.upload_folder = str(tmp_path)
            delete_project_service(mock_db, project_id)

        mock_remove.assert_not_called()

    def test_missing_files_dont_cause_error(self, mock_db, project_id, sample_project, sample_csv_file, tmp_path):
        mock_db.get.return_value = sample_project
        mock_db.exec.return_value.all.side_effect = [
            [sample_csv_file],
            [],
        ]

        with (
            patch("app.services.project.get_settings") as mock_settings,
        ):
            mock_settings.return_value.upload_folder = str(tmp_path)
            body, status = delete_project_service(mock_db, project_id)

        assert status == 200
        assert body["success"] is True

    def test_removes_zip_extraction_dir(self, mock_db, project_id, sample_project, sample_zip_file, tmp_path):
        mock_db.get.return_value = sample_project
        mock_db.exec.return_value.all.side_effect = [
            [sample_zip_file],
            [],
        ]

        zip_path = tmp_path / "images.zip"
        zip_path.write_text("not a real zip")
        extract_dir = tmp_path / "images"
        extract_dir.mkdir()
        (extract_dir / "file.txt").write_text("data")

        with (
            patch("app.services.project.get_settings") as mock_settings,
        ):
            mock_settings.return_value.upload_folder = str(tmp_path)
            body, status = delete_project_service(mock_db, project_id)

        assert status == 200
        assert not extract_dir.exists()

    def test_delete_project_cascades_model_exports(self, mock_db, project_id, sample_project, tmp_path):
        mock_db.get.return_value = sample_project
        m1 = MagicMock(spec=ModelBasic)
        m1.id = 101
        m1.model_name = "model1"
        job_id = str(uuid.uuid4())
        mock_db.exec.return_value.all.side_effect = [
            [],  # data_files
            [m1],  # models
            [job_id],  # training jobs
        ]

        with (
            patch("app.services.project.get_settings") as mock_settings,
            patch("app.services.model_export.delete_exports_for_job_ids") as mock_delete_exports,
        ):
            mock_settings.return_value.upload_folder = str(tmp_path)
            body, status = delete_project_service(mock_db, project_id)

        assert status == 200
        assert body["success"] is True
        mock_delete_exports.assert_called_once_with([job_id])

    def test_delete_project_continues_if_export_cleanup_fails(self, mock_db, project_id, sample_project, tmp_path):
        mock_db.get.return_value = sample_project
        m1 = MagicMock(spec=ModelBasic)
        m1.id = 102
        m1.model_name = "model2"
        job_id = str(uuid.uuid4())
        mock_db.exec.return_value.all.side_effect = [
            [],
            [m1],
            [job_id],
        ]

        with (
            patch("app.services.project.get_settings") as mock_settings,
            patch("app.services.model_export.delete_exports_for_job_ids", side_effect=Exception("Disk error")),
        ):
            mock_settings.return_value.upload_folder = str(tmp_path)
            body, status = delete_project_service(mock_db, project_id)

        assert status == 200
        assert body["success"] is True
        mock_db.delete.assert_called_once_with(sample_project)

    def test_delete_project_does_not_clean_exports_when_commit_fails(
        self, mock_db, project_id, sample_project, tmp_path
    ):
        mock_db.get.return_value = sample_project
        m1 = MagicMock(spec=ModelBasic)
        m1.id = 103
        m1.model_name = "model3"
        job_id = str(uuid.uuid4())
        mock_db.exec.return_value.all.side_effect = [
            [],
            [m1],
            [job_id],
        ]
        mock_db.commit.side_effect = SQLAlchemyError("DB failure")

        with (
            patch("app.services.project.get_settings") as mock_settings,
            patch("app.services.model_export.delete_exports_for_job_ids") as mock_delete_exports,
        ):
            mock_settings.return_value.upload_folder = str(tmp_path)
            body, status = delete_project_service(mock_db, project_id)

        assert status == 500
        assert body["success"] is False
        mock_db.rollback.assert_called_once()
        mock_delete_exports.assert_not_called()


class TestCreateProjectService:
    def _make_project(self, name="Test", description="Desc"):
        p = MagicMock(spec=Project)
        p.id = uuid.uuid4()
        p.name = name
        p.description = description
        p.created_on = datetime(2024, 1, 1, tzinfo=UTC)
        p.updated_on = datetime(2024, 1, 2, tzinfo=UTC)
        return p

    def test_happy_path_returns_201(self, mock_db):
        project = self._make_project()
        mock_db.refresh.side_effect = lambda p: None

        with patch("app.services.project.Project", return_value=project):
            body, status = create_project_service(mock_db, ProjectCreateRequest(name="Test", description="Desc"))

        assert status == 201
        assert body["success"] is True
        assert body["data"]["name"] == project.name
        mock_db.add.assert_called_once_with(project)
        mock_db.commit.assert_called_once()

    def test_db_error_returns_500_and_rollback(self, mock_db):
        mock_db.commit.side_effect = SQLAlchemyError("fail")

        with patch("app.services.project.Project", return_value=MagicMock()):
            body, status = create_project_service(mock_db, ProjectCreateRequest(name="X", description="Y"))

        assert status == 500
        assert body["success"] is False
        mock_db.rollback.assert_called_once()

    def test_response_includes_all_fields(self, mock_db):
        project = self._make_project(name="MyProj", description="My desc")
        mock_db.refresh.side_effect = lambda p: None

        with patch("app.services.project.Project", return_value=project):
            body, status = create_project_service(mock_db, ProjectCreateRequest(name="MyProj", description="My desc"))

        data = body["data"]
        assert "id" in data
        assert "name" in data
        assert "description" in data
        assert "created_on" in data
        assert "updated_on" in data


class TestGetAllProjectsService:
    def _make_row(self):
        row = MagicMock()
        row.id = uuid.uuid4()
        row.name = "Project A"
        row.description = "Desc A"
        row.created_on = datetime(2024, 1, 1, tzinfo=UTC)
        row.updated_on = datetime(2024, 1, 2, tzinfo=UTC)
        row.file_count = 3
        row.model_count = 1
        return row

    def test_returns_paginated_list(self, mock_db):
        row = self._make_row()
        mock_db.exec.side_effect = [
            MagicMock(one=MagicMock(return_value=1)),
            MagicMock(all=MagicMock(return_value=[row])),
        ]

        body, status = get_all_projects_service(mock_db)

        assert status == 200
        assert body["success"] is True
        assert len(body["data"]) == 1
        assert body["data"][0]["name"] == "Project A"
        assert body["data"][0]["file_count"] == 3
        assert "pagination" in body

    def test_empty_list_returns_200(self, mock_db):
        mock_db.exec.side_effect = [
            MagicMock(one=MagicMock(return_value=0)),
            MagicMock(all=MagicMock(return_value=[])),
        ]

        body, status = get_all_projects_service(mock_db)

        assert status == 200
        assert body["data"] == []
        assert body["pagination"]["total"] == 0

    def test_db_error_returns_500(self, mock_db):
        mock_db.exec.side_effect = SQLAlchemyError("fail")

        body, status = get_all_projects_service(mock_db)

        assert status == 500
        assert body["success"] is False

    def test_pagination_params_forwarded(self, mock_db):
        mock_db.exec.side_effect = [
            MagicMock(one=MagicMock(return_value=100)),
            MagicMock(all=MagicMock(return_value=[])),
        ]

        body, status = get_all_projects_service(mock_db, offset=10, limit=5)

        assert body["pagination"]["offset"] == 10
        assert body["pagination"]["limit"] == 5

    def test_search_and_sort_params_applied(self, mock_db):
        mock_db.exec.side_effect = [
            MagicMock(one=MagicMock(return_value=1)),
            MagicMock(all=MagicMock(return_value=[self._make_row()])),
        ]

        body, status = get_all_projects_service(mock_db, q="Project", sort_by="name", order="asc")

        assert status == 200
        assert body["success"] is True
        assert mock_db.exec.call_count == 2
        count_stmt = str(mock_db.exec.call_args_list[0].args[0]).lower()
        data_stmt = str(mock_db.exec.call_args_list[1].args[0]).lower()
        assert "lower(project.name)" in count_stmt
        assert "lower(project.name)" in data_stmt
        assert "order by project.name asc" in data_stmt

    def test_invalid_sort_by_returns_400(self, mock_db):
        body, status = get_all_projects_service(mock_db, sort_by="unknown_field")
        assert status == 400
        assert body["success"] is False

    def test_invalid_sort_order_returns_400(self, mock_db):
        body, status = get_all_projects_service(mock_db, order="sideways")
        assert status == 400
        assert body["success"] is False


class TestGetProjectByIdService:
    def _make_project(self):
        p = MagicMock(spec=Project)
        p.id = uuid.uuid4()
        p.name = "Test"
        p.description = "Desc"
        p.created_on = datetime(2024, 1, 1, tzinfo=UTC)
        p.updated_on = datetime(2024, 1, 2, tzinfo=UTC)
        return p

    def test_returns_404_when_not_found(self, mock_db, project_id):
        mock_db.get.return_value = None

        body, status = get_project_by_id_service(mock_db, project_id)

        assert status == 404
        assert body["success"] is False

    def test_returns_project_when_found(self, mock_db, project_id):
        project = self._make_project()
        mock_db.get.return_value = project

        body, status = get_project_by_id_service(mock_db, project_id)

        assert status == 200
        assert body["success"] is True
        assert body["data"]["name"] == project.name

    def test_db_error_returns_500(self, mock_db, project_id):
        mock_db.get.side_effect = SQLAlchemyError("fail")

        body, status = get_project_by_id_service(mock_db, project_id)

        assert status == 500
        assert body["success"] is False


class TestUpdateProjectService:
    def _make_project(self):
        p = MagicMock(spec=Project)
        p.id = uuid.uuid4()
        p.name = "Old Name"
        p.description = "Old Desc"
        p.created_on = datetime(2024, 1, 1, tzinfo=UTC)
        p.updated_on = datetime(2024, 1, 2, tzinfo=UTC)
        return p

    def test_returns_404_when_not_found(self, mock_db, project_id):
        mock_db.get.return_value = None

        body, status = update_project_service(mock_db, project_id, ProjectUpdateRequest(name="New"))

        assert status == 404
        assert body["success"] is False

    def test_updates_fields_and_returns_200(self, mock_db, project_id):
        project = self._make_project()
        mock_db.get.return_value = project
        mock_db.refresh.side_effect = lambda p: None

        body, status = update_project_service(mock_db, project_id, ProjectUpdateRequest(name="New Name"))

        assert status == 200
        assert body["success"] is True
        assert project.name == "New Name"
        mock_db.add.assert_called_once_with(project)
        mock_db.commit.assert_called_once()

    def test_db_error_returns_500_and_rollback(self, mock_db, project_id):
        project = self._make_project()
        mock_db.get.return_value = project
        mock_db.commit.side_effect = SQLAlchemyError("fail")

        body, status = update_project_service(mock_db, project_id, ProjectUpdateRequest(name="New"))

        assert status == 500
        assert body["success"] is False
        mock_db.rollback.assert_called_once()

    def test_partial_update_only_sets_provided_fields(self, mock_db, project_id):
        project = self._make_project()
        project.description = "Keep This"
        mock_db.get.return_value = project
        mock_db.refresh.side_effect = lambda p: None

        update_project_service(mock_db, project_id, ProjectUpdateRequest(name="New Name"))

        assert project.name == "New Name"
        assert project.description == "Keep This"

    def test_updated_on_is_timezone_aware_utc(self, mock_db, project_id):
        """Regression test: updated_on must be a timezone-aware UTC datetime.

        Previously ``datetime.utcnow()`` produced a naive datetime object,
        causing DeprecationWarning in Python 3.12 and incorrect ISO-8601
        serialisation downstream.  The fix uses ``datetime.now(UTC)`` which
        always carries tzinfo=UTC.
        """
        project = self._make_project()
        mock_db.get.return_value = project
        mock_db.refresh.side_effect = lambda p: None

        update_project_service(mock_db, project_id, ProjectUpdateRequest(name="TZ Test"))

        assert project.updated_on.tzinfo is not None, "updated_on must be timezone-aware"
        assert project.updated_on.tzinfo == UTC, "updated_on must use UTC"


class TestProjectPaginationAndDeleteGuards:
    def test_get_all_projects_rejects_invalid_pagination(self, mock_db):
        for offset, limit in [(-1, 10), (0, 0), (0, 201)]:
            body, status = get_all_projects_service(mock_db, offset=offset, limit=limit)
            assert status == 400
            assert body["success"] is False

    def test_delete_project_preserves_link_targets(
        self, mock_db, tmp_path, sample_project, sample_csv_file, sample_zip_file, sample_model
    ):
        other = tmp_path / "other"
        other.mkdir()
        (other / "keep.png").write_bytes(b"png")
        (tmp_path / "images").symlink_to(other, target_is_directory=True)
        (tmp_path / "images.zip").write_bytes(b"zip")
        links = ("data.csv", "images.zip.bak", "my_model.json")
        for name in links:
            target = tmp_path / f"other-{name}"
            target.write_text("keep")
            (tmp_path / name).symlink_to(target)

        sample_model.id = None
        mock_db.get.return_value = sample_project
        mock_db.exec.return_value.all.side_effect = [[sample_csv_file, sample_zip_file], [sample_model]]
        with (
            patch("app.services.project.get_settings") as settings,
            patch("app.services.project.MODEL_GENERATION_LOCATION", str(tmp_path)),
        ):
            settings.return_value.upload_folder = str(tmp_path)
            _, status = delete_project_service(mock_db, sample_project.id)

        assert status == 200
        assert not (tmp_path / "images.zip").exists()
        assert (other / "keep.png").exists()
        for name in links:
            assert (tmp_path / f"other-{name}").read_text() == "keep"
