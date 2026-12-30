import contextlib
import os
import shutil
import uuid as uuid_pkg
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, or_
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session, select

from app.config import get_settings
from app.models.data import DataFile
from app.models.ml import ModelBasic
from app.models.project import Project
from app.models.training_job import TrainingJob, TrainingStatus
from app.schemas.project import ProjectCreateRequest, ProjectDuplicateRequest, ProjectUpdateRequest
from app.shared.constants import MODEL_GENERATION_LOCATION, MODEL_GENERATION_TYPE
from app.shared.datetimes import isoformat_utc
from app.shared.logging_config import get_logger

logger = get_logger(__name__)


def _resp(status_code: int, success: bool, message: str, data: Any = None) -> tuple:
    """Build a standard API response tuple of (body_dict, status_code)."""
    return {"success": success, "message": message, "data": data}, status_code


def create_project_service(db: Session, data: ProjectCreateRequest) -> tuple:
    """Create a new project and return its details."""
    try:
        project = Project(name=data.name, description=data.description)
        db.add(project)
        db.commit()
        db.refresh(project)
        logger.info("Project created: id=%s, name=%s", project.id, project.name)
        return _resp(
            201,
            True,
            "Project created successfully",
            {
                "id": str(project.id),
                "name": project.name,
                "description": project.description,
                "created_on": project.created_on.replace(tzinfo=UTC).isoformat() if project.created_on else None,
                "updated_on": project.updated_on.replace(tzinfo=UTC).isoformat() if project.updated_on else None,
            },
        )
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Error creating project")  # Issue #2: specific exception
        return _resp(500, False, "An error occurred while creating the project")


_PROJECT_SORT_COLUMNS = {
    "name": Project.name,
    "created_on": Project.created_on,
    "updated_on": Project.updated_on,
}


def get_all_projects_service(
    db: Session,
    offset: int = 0,
    limit: int = 50,
    q: str | None = None,
    sort_by: str = "updated_on",
    order: str = "desc",
) -> tuple:
    """Return a paginated list of projects with aggregated file and model counts."""
    if offset < 0 or not (1 <= limit <= 200):
        return _resp(400, False, "Invalid pagination parameters: offset must be >= 0 and limit between 1 and 200")
    if sort_by not in _PROJECT_SORT_COLUMNS:
        return _resp(400, False, f"Invalid sort_by field: {sort_by}")
    if order not in ("asc", "desc"):
        return _resp(400, False, f"Invalid sort order: {order}")
    try:
        count_stmt = select(func.count()).select_from(Project)
        stmt = (
            select(
                Project.id,
                Project.name,
                Project.description,
                Project.created_on,
                Project.updated_on,
                func.count(func.distinct(DataFile.id)).label("file_count"),
                func.count(func.distinct(ModelBasic.id)).label("model_count"),
            )
            .outerjoin(DataFile, DataFile.project_id == Project.id)
            .outerjoin(ModelBasic, ModelBasic.project_id == Project.id)
        )

        search_term = q.strip().lower() if q else ""
        if search_term:
            search_filter = or_(
                func.lower(Project.name).contains(search_term),
                func.lower(func.coalesce(Project.description, "")).contains(search_term),
            )
            count_stmt = count_stmt.where(search_filter)
            stmt = stmt.where(search_filter)

        total = db.exec(count_stmt).one()

        sort_col = _PROJECT_SORT_COLUMNS[sort_by]
        order_clause = sort_col.asc() if order == "asc" else sort_col.desc()
        stmt = stmt.group_by(Project.id).order_by(order_clause).offset(offset).limit(limit)
        rows = db.exec(stmt).all()
        data = [
            {
                "id": str(row.id),
                "name": row.name,
                "description": row.description,
                "created_on": row.created_on.replace(tzinfo=UTC).isoformat() if row.created_on else None,
                "updated_on": row.updated_on.replace(tzinfo=UTC).isoformat() if row.updated_on else None,
                "file_count": row.file_count,
                "model_count": row.model_count,
            }
            for row in rows
        ]
        body = {"success": True, "message": "Projects retrieved successfully", "data": data}
        body["pagination"] = {"total": total, "offset": offset, "limit": limit}
        return body, 200
    except SQLAlchemyError:
        logger.exception("Error fetching projects")  # Issue #2: specific exception
        return _resp(500, False, "An error occurred while fetching projects")


def get_project_by_id_service(db: Session, project_id: uuid_pkg.UUID) -> tuple:
    """Fetch a single project by its UUID."""
    try:
        project = db.get(Project, project_id)
        if not project:
            return _resp(404, False, "Project not found")
        return _resp(
            200,
            True,
            "Project retrieved successfully",
            {
                "id": str(project.id),
                "name": project.name,
                "description": project.description,
                "created_on": project.created_on.replace(tzinfo=UTC).isoformat() if project.created_on else None,
                "updated_on": project.updated_on.replace(tzinfo=UTC).isoformat() if project.updated_on else None,
            },
        )
    except SQLAlchemyError:
        logger.exception("Error fetching project")  # Issue #2: specific exception
        return _resp(500, False, "An error occurred while fetching the project")


def get_project_summary_service(db: Session, project_id: uuid_pkg.UUID) -> tuple:
    """Return an aggregated summary snapshot of a project's files, models, and training jobs."""
    try:
        project = db.get(Project, project_id)
        if not project:
            return _resp(404, False, "Project not found")

        file_count = db.exec(select(func.count(DataFile.id)).where(DataFile.project_id == project_id)).one()
        model_count = db.exec(select(func.count(ModelBasic.id)).where(ModelBasic.project_id == project_id)).one()

        status_rows = db.exec(
            select(TrainingJob.status, func.count(TrainingJob.id))
            .join(ModelBasic, ModelBasic.id == TrainingJob.model_id)
            .where(ModelBasic.project_id == project_id)
            .group_by(TrainingJob.status)
        ).all()
        training_jobs_by_status = {status.value: 0 for status in TrainingStatus}
        total_training_jobs = 0
        for status, count in status_rows:
            key = status.value if isinstance(status, TrainingStatus) else str(status)
            training_jobs_by_status[key] = int(count)
            total_training_jobs += int(count)

        latest_row = db.exec(
            select(TrainingJob, ModelBasic.model_name)
            .join(ModelBasic, ModelBasic.id == TrainingJob.model_id)
            .where(ModelBasic.project_id == project_id)
            .order_by(
                func.coalesce(TrainingJob.started_at, TrainingJob.completed_at).desc().nulls_last(),
                TrainingJob.id.desc(),
            )
            .limit(1)
        ).first()
        latest_training_job = None
        if latest_row is not None:
            job, model_name = latest_row
            latest_training_job = {
                "job_id": job.id,
                "model_id": job.model_id,
                "model_name": model_name,
                "status": job.status.value if isinstance(job.status, TrainingStatus) else str(job.status),
                "started_at": isoformat_utc(job.started_at),
                "completed_at": isoformat_utc(job.completed_at),
            }

        return _resp(
            200,
            True,
            "Project summary retrieved successfully",
            {
                "id": str(project.id),
                "name": project.name,
                "description": project.description,
                "created_on": project.created_on.replace(tzinfo=UTC).isoformat() if project.created_on else None,
                "updated_on": project.updated_on.replace(tzinfo=UTC).isoformat() if project.updated_on else None,
                "file_count": int(file_count),
                "model_count": int(model_count),
                "total_training_jobs": total_training_jobs,
                "training_jobs_by_status": training_jobs_by_status,
                "latest_training_job": latest_training_job,
            },
        )
    except SQLAlchemyError:
        logger.exception("Error fetching project summary")
        return _resp(500, False, "An error occurred while fetching the project summary")


def update_project_service(db: Session, project_id: uuid_pkg.UUID, data: ProjectUpdateRequest) -> tuple:
    """Partially update a project's fields."""
    try:
        project = db.get(Project, project_id)
        if not project:
            return _resp(404, False, "Project not found")

        update_data = data.model_dump(exclude_unset=True)
        for key, value in update_data.items():
            setattr(project, key, value)
        project.updated_on = datetime.now(UTC)

        db.add(project)
        db.commit()
        db.refresh(project)
        logger.info("Project updated: id=%s", project_id)
        return _resp(
            200,
            True,
            "Project updated successfully",
            {
                "id": str(project.id),
                "name": project.name,
                "description": project.description,
                "created_on": project.created_on.replace(tzinfo=UTC).isoformat() if project.created_on else None,
                "updated_on": project.updated_on.replace(tzinfo=UTC).isoformat() if project.updated_on else None,
            },
        )
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Error updating project")  # Issue #2: specific exception
        return _resp(500, False, "An error occurred while updating the project")


def delete_project_service(db: Session, project_id: uuid_pkg.UUID) -> tuple:
    """Delete a project, cascade-remove associated DB records, and clean up disk files."""
    try:
        project = db.get(Project, project_id)
        if not project:
            return _resp(404, False, "Project not found")

        settings = get_settings()
        upload_folder = os.path.realpath(settings.upload_folder)
        model_json_dir = os.path.realpath(MODEL_GENERATION_LOCATION)

        # Collect disk paths *before* the DB cascade so we still have the records.
        data_files = db.exec(select(DataFile).where(DataFile.project_id == project_id)).all()
        models = db.exec(select(ModelBasic).where(ModelBasic.project_id == project_id)).all()

        job_ids: list[str] = []
        for model in models:
            if model.id is not None:
                job_ids.extend(db.exec(select(TrainingJob.id).where(TrainingJob.model_id == model.id)).all())

        db.delete(project)
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Error deleting project")
        return _resp(500, False, "An error occurred while deleting the project")

    try:
        from app.services.model_export import delete_exports_for_job_ids

        delete_exports_for_job_ids(job_ids)
    except Exception as e:
        logger.warning("Failed to clean up exports for project %s: %s", project_id, e)

    # Disk cleanup runs after the DB commit so that a failed commit never
    # orphans disk records. The trade-off: if the process is interrupted
    # between commit and cleanup, orphaned files remain with no DB record
    # to retry from. This is acceptable because the files are scoped to a
    # project that has been intentionally deleted.
    def _is_contained(base_dir: str, candidate: str) -> bool:
        if os.path.dirname(candidate) != base_dir or os.path.islink(candidate):
            return False
        resolved = os.path.realpath(candidate)
        try:
            return os.path.commonpath([base_dir, resolved]) == base_dir and resolved != base_dir
        except ValueError:
            return False

    n_files = 0
    for file in data_files:
        file_path = os.path.join(upload_folder, file.disk_name)
        if not _is_contained(upload_folder, file_path):
            logger.warning("Path traversal blocked for disk_name=%s", file.disk_name)
            continue
        with contextlib.suppress(FileNotFoundError):
            os.remove(file_path)
            # Only files that were actually present and removed are counted.
            n_files += 1

        bak_path = file_path + ".bak"
        if _is_contained(upload_folder, bak_path) and os.path.isfile(bak_path):
            with contextlib.suppress(FileNotFoundError):
                os.remove(bak_path)

        if file.file_type == "zip" and "." in file.disk_name:
            # The extraction directory is derived from the ZIP's disk_name by
            # stripping the extension (e.g. data_abc123.zip -> data_abc123/).
            # This mirrors the convention in add_file_service in data_upload.py.
            extract_dir_name = file.disk_name.rsplit(".", 1)[0]
            extract_path = os.path.join(upload_folder, extract_dir_name)
            if _is_contained(upload_folder, extract_path):
                shutil.rmtree(extract_path, ignore_errors=True)

    # Remove generated model JSON files from disk.
    n_models = 0
    for model in models:
        if model.model_name:
            json_path = os.path.join(model_json_dir, model.model_name + MODEL_GENERATION_TYPE)
            if _is_contained(model_json_dir, json_path):
                with contextlib.suppress(FileNotFoundError):
                    os.remove(json_path)
                    n_models += 1

    logger.info("Project deleted: id=%s (%d data files, %d model files)", project_id, n_files, n_models)
    return _resp(200, True, "Project deleted successfully")


def _unique_cloned_model_name(db: Session, base_name: str, used_names: set[str]) -> str:
    """Generate a unique ModelBasic.model_name (<= 50 chars) for a cloned model."""
    prefix = base_name[:40]
    candidate = f"{prefix}_copy"
    idx = 2
    while (
        candidate in used_names
        or db.exec(select(ModelBasic).where(ModelBasic.model_name == candidate)).first() is not None
    ):
        suffix = f"_copy_{idx}"
        candidate = f"{base_name[: 50 - len(suffix)]}{suffix}"
        idx += 1
    used_names.add(candidate)
    return candidate


def duplicate_project_service(
    db: Session,
    project_id: uuid_pkg.UUID,
    data: ProjectDuplicateRequest | None = None,
) -> tuple:
    """Clone an existing project's metadata and optionally its saved models."""
    project = db.get(Project, project_id)
    if project is None:
        return _resp(404, False, "Project not found")

    new_name = data.name if data and data.name is not None else f"{project.name[:93]} (Copy)"
    include_models = data.include_models if data is not None else True

    model_json_dir = os.path.realpath(MODEL_GENERATION_LOCATION)
    copied_json_paths: list[str] = []

    def _safe_json_path(model_name: str) -> str | None:
        if not model_name:
            return None
        candidate = os.path.join(model_json_dir, model_name + MODEL_GENERATION_TYPE)
        if os.path.dirname(candidate) != model_json_dir or os.path.islink(candidate):
            return None
        resolved = os.path.realpath(candidate)
        if os.path.commonpath([model_json_dir, resolved]) != model_json_dir or resolved == model_json_dir:
            return None
        return resolved

    try:
        cloned_project = Project(name=new_name, description=project.description)
        db.add(cloned_project)
        db.flush()

        cloned_models_count = 0
        if include_models:
            source_models = db.exec(select(ModelBasic).where(ModelBasic.project_id == project_id)).all()
            used_names: set[str] = set()
            for src in source_models:
                new_model_name = _unique_cloned_model_name(db, src.model_name, used_names)
                db.add(
                    ModelBasic(
                        model_name=new_model_name,
                        model_type=src.model_type,
                        file_id=src.file_id,
                        target_field=src.target_field,
                        training_split=src.training_split,
                        optimizer=src.optimizer,
                        loss=src.loss,
                        metric=src.metric,
                        epochs=src.epochs,
                        batch_size=src.batch_size,
                        graph_ir=src.graph_ir,
                        project_id=cloned_project.id,
                    )
                )
                src_json = _safe_json_path(src.model_name)
                dst_json = _safe_json_path(new_model_name)
                if src_json and dst_json and os.path.isfile(src_json):
                    os.makedirs(model_json_dir, exist_ok=True)
                    shutil.copy2(src_json, dst_json)
                    copied_json_paths.append(dst_json)
                cloned_models_count += 1

        db.commit()
        db.refresh(cloned_project)
        return _resp(
            201,
            True,
            "Project duplicated successfully",
            {
                "id": str(cloned_project.id),
                "name": cloned_project.name,
                "description": cloned_project.description,
                "cloned_models_count": cloned_models_count,
                "created_on": cloned_project.created_on.replace(tzinfo=UTC).isoformat()
                if cloned_project.created_on
                else None,
                "updated_on": cloned_project.updated_on.replace(tzinfo=UTC).isoformat()
                if cloned_project.updated_on
                else None,
            },
        )
    except (SQLAlchemyError, OSError):
        db.rollback()
        for path in copied_json_paths:
            with contextlib.suppress(FileNotFoundError, OSError):
                os.remove(path)
        logger.exception("Error duplicating project id=%s", project_id)
        return _resp(500, False, "An error occurred while duplicating the project")
