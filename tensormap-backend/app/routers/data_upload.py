import os
import shutil
import tempfile
import uuid as uuid_pkg
import zipfile
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, Form, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from sqlmodel import Session, select
from werkzeug.utils import secure_filename

from app.config import get_settings
from app.database import get_db
from app.models import DataFile
from app.services.data_upload import (
    add_file_service,
    delete_one_file_by_id_service,
    get_all_files_service,
    preview_file_service,
)
from app.shared.logging_config import get_logger

logger = get_logger(__name__)
router = APIRouter(tags=["data-upload"])
ALLOWED_EXTENSIONS = {"csv", "zip"}


class _UploadFileWrapper:
    """Wraps FastAPI UploadFile to match the interface expected by service functions.

    The service reads the underlying stream via ``.file`` (Werkzeug-style) for its
    size check, so expose it directly rather than keeping a private ``._file``.
    """

    def __init__(self, upload_file: UploadFile):
        self.file = upload_file.file
        self.filename = upload_file.filename

    def save(self, path: str) -> None:
        self.file.seek(0)
        with open(path, "wb") as f:
            shutil.copyfileobj(self.file, f, length=1024 * 1024)


@router.post("/data/upload/file")
def upload_file(
    data: UploadFile,
    project_id: uuid_pkg.UUID | None = Form(None),
    db: Session = Depends(get_db),
):
    """Upload a CSV file and persist its metadata."""
    logger.debug("Upload request: filename=%s, project_id=%s", data.filename, project_id)

    if not data.filename:
        return JSONResponse(
            status_code=400,
            content={"success": False, "message": "Please select the file.", "data": None},
        )

    ext = data.filename.rsplit(".", 1)[-1].lower() if "." in data.filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "message": "Only CSV and ZIP files are supported.",
                "data": None,
            },
        )

    max_size = get_settings().max_content_length

    # Enforce the size limit without loading the entire file into memory.
    total_read = 0
    chunk_size = 1024 * 1024  # 1 MB

    while True:
        chunk = data.file.read(chunk_size)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > max_size:
            return JSONResponse(
                status_code=413,
                content={
                    "success": False,
                    "message": f"File too large. Maximum allowed size is {max_size // (1024 * 1024)} MB.",
                    "data": None,
                },
            )

    # Rewind the file so downstream code can re-read it from the beginning.
    data.file.seek(0)

    wrapper = _UploadFileWrapper(data)
    body, status_code = add_file_service(db, wrapper, project_id=project_id)
    return JSONResponse(status_code=status_code, content=body)


@router.get("/data/upload/file")
def get_all_files(
    project_id: uuid_pkg.UUID | None = Query(None),
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    db: Session = Depends(get_db),
):
    """List uploaded files, optionally filtered by project."""
    body, status_code = get_all_files_service(db, project_id=project_id, offset=offset, limit=limit)
    return JSONResponse(status_code=status_code, content=body)


@router.get("/data/upload/file/{file_id}/preview")
def preview_file(
    file_id: uuid_pkg.UUID,
    rows: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    """Return a JSON preview of the first N rows of an uploaded CSV dataset."""
    body, status_code = preview_file_service(db, file_id=file_id, rows=rows)
    return JSONResponse(status_code=status_code, content=body)


def _remove_temp_file(path: str) -> None:
    """Remove a temporary archive file after the download response finishes."""
    try:
        os.unlink(path)
    except OSError:
        logger.warning("Failed to remove temporary download archive %s", path)


@router.get("/data/upload/file/{file_id}/download")
def download_file(
    file_id: uuid_pkg.UUID,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """Download the current saved CSV dataset or a ZIP archive for an image dataset."""
    file = db.exec(select(DataFile).where(DataFile.id == file_id)).first()
    if file is None:
        return JSONResponse(
            status_code=404,
            content={"success": False, "message": "Dataset was not found.", "data": None},
        )

    file_type = file.file_type.lower()
    upload_folder = Path(get_settings().upload_folder).resolve()
    target_path = (upload_folder / file.disk_name).resolve()

    if file_type == "zip":
        extract_name = file.disk_name.rsplit(".", 1)[0]
        raw_target_path = upload_folder / extract_name
        dir_target_path = raw_target_path.resolve()
        if (
            raw_target_path.is_symlink()
            or dir_target_path == upload_folder
            or upload_folder not in dir_target_path.parents
            or not dir_target_path.is_dir()
        ):
            logger.warning("Image download directory unavailable for dataset id=%s", file_id)
            return JSONResponse(
                status_code=404,
                content={"success": False, "message": "The dataset directory is unavailable.", "data": None},
            )

        with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tmp_file:
            tmp_zip_path = tmp_file.name

        try:
            with zipfile.ZipFile(tmp_zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                for entry in dir_target_path.rglob("*"):
                    if entry.is_symlink() or not entry.is_file():
                        continue
                    resolved = entry.resolve()
                    if dir_target_path not in resolved.parents:
                        continue
                    zf.write(resolved, arcname=entry.relative_to(dir_target_path).as_posix())
        except Exception:
            _remove_temp_file(tmp_zip_path)
            raise

        safe_name = secure_filename(Path(file.file_name).name)
        if safe_name.lower().endswith(".zip"):
            safe_name = safe_name[:-4]
        download_name = f"{safe_name or 'dataset'}.zip"
        background_tasks.add_task(_remove_temp_file, tmp_zip_path)
        return FileResponse(tmp_zip_path, media_type="application/zip", filename=download_name)

    if file_type != "csv":
        return JSONResponse(
            status_code=400,
            content={"success": False, "message": "Only CSV and image datasets can be downloaded.", "data": None},
        )

    if target_path == upload_folder or upload_folder not in target_path.parents or not target_path.is_file():
        logger.warning("CSV download file unavailable for dataset id=%s", file_id)
        return JSONResponse(
            status_code=404,
            content={"success": False, "message": "The dataset file is unavailable.", "data": None},
        )

    safe_name = secure_filename(Path(file.file_name).name)
    if safe_name.lower().endswith(".csv"):
        safe_name = safe_name[:-4]
    download_name = f"{safe_name or 'dataset'}.csv"
    return FileResponse(target_path, media_type="text/csv", filename=download_name)


@router.delete("/data/upload/file/{file_id}")
def delete_file(file_id: uuid_pkg.UUID, db: Session = Depends(get_db)):
    """Delete an uploaded file by ID, removing both the DB record and the file on disk."""
    logger.debug("Deleting file with id: %s", file_id)
    body, status_code = delete_one_file_by_id_service(db, file_id=file_id)
    return JSONResponse(status_code=status_code, content=body)
