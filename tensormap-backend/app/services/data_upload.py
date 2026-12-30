import contextlib
import csv
import math
import os
import posixpath
import shutil
import tempfile
import uuid as uuid_pkg
import zipfile
import zlib
from pathlib import PurePosixPath
from typing import Any

import pandas as pd
from sqlalchemy import func
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session, select
from werkzeug.utils import secure_filename

from app.config import get_settings
from app.models import DataFile, DataProcess, ImageProperties, ModelBasic
from app.models.project import Project
from app.services.image_process import ALLOWED_IMAGE_EXTENSIONS
from app.shared.csv_columns import read_csv_columns
from app.shared.logging_config import get_logger
from app.utils.df_cache import invalidate_csv_cache

logger = get_logger(__name__)


def _resp(status_code: int, success: bool, message: str, data: Any = None) -> tuple:
    """Build a standard API response tuple of (body_dict, status_code)."""
    return {"success": success, "message": message, "data": data}, status_code


def _wrapper_folder(members: list[str]) -> PurePosixPath | None:
    """Return the parent folder that wraps every class folder of an image archive, if there is one."""
    paths = [PurePosixPath(member) for member in members]
    image_folders = {path.parent for path in paths if path.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS}
    if not image_folders:
        return None
    common = PurePosixPath(posixpath.commonpath(image_folders))
    if not common.parts or common in image_folders:
        return None
    return common if any(folder.parent == common for folder in image_folders) else None


def add_file_service(db: Session, file_wrapper: Any, project_id: uuid_pkg.UUID | None = None) -> tuple:
    """Save an uploaded file to disk and create a DataFile record."""
    settings = get_settings()
    upload_folder = settings.upload_folder
    os.makedirs(upload_folder, exist_ok=True)

    # Reject early if the referenced project does not exist
    if project_id is not None:
        project = db.get(Project, project_id)
        if not project:
            return _resp(404, False, "Project not found")

    # Enforce max upload size before saving to disk
    file_size = 0
    try:
        file_wrapper.file.seek(0, 2)
        file_size = file_wrapper.file.tell()
    except (AttributeError, OSError) as exc:
        logger.warning("Could not determine upload size; rejecting upload. Reason: %s", exc)
        return _resp(413, False, "File size could not be verified. Upload rejected.")
    finally:
        with contextlib.suppress(AttributeError, OSError):
            file_wrapper.file.seek(0)
    if file_size > settings.max_content_length:
        return _resp(413, False, "File too large. Maximum allowed size is 200MB.")

    # Generate unique filename to prevent collisions. The client sends the filename, so keep
    # only a safe base name: "../x.csv" must not be written outside the upload folder.
    raw_filename = getattr(file_wrapper, "filename", "") or ""
    if "." not in raw_filename:
        return _resp(400, False, "Invalid filename: missing file extension.")
    base_part, ext_part = raw_filename.rsplit(".", 1)
    original_name = secure_filename(base_part.lower()) or "file"
    original_ext = secure_filename(ext_part.lower())
    if original_ext not in {"csv", "zip"}:
        return _resp(400, False, "Only CSV and ZIP files are supported.")
    unique_id = uuid_pkg.uuid4().hex[:8]
    safe_filename = f"{original_name}_{unique_id}.{original_ext}"
    upload_root = os.path.realpath(upload_folder)
    file_path = os.path.realpath(os.path.join(upload_root, safe_filename))
    try:
        contained = os.path.commonpath([upload_root, file_path]) == upload_root and file_path != upload_root
    except ValueError:
        contained = False
    if not contained:
        return _resp(400, False, "Invalid filename: escapes upload directory.")

    file_wrapper.save(file_path)

    file_name_db = secure_filename(original_name)
    file_type_db = original_ext
    logger.info("Saving file: %s (disk name: %s)", file_name_db, safe_filename)

    if file_type_db == "csv":
        try:
            with open(file_path, encoding="utf-8-sig", newline="") as csv_file:
                headers = next(csv.reader(csv_file), [])
        except (OSError, UnicodeDecodeError, csv.Error):
            with contextlib.suppress(OSError):
                os.remove(file_path)
            return _resp(400, False, "Could not read CSV column names. Upload rejected.")

        if not headers:
            with contextlib.suppress(OSError):
                os.remove(file_path)
            return _resp(400, False, "CSV file is empty or has no column headers. Upload rejected.")

        seen_headers: set[str] = set()
        duplicate_headers: list[str] = []
        for header in headers:
            normalized = header.strip()
            if normalized in seen_headers and normalized not in duplicate_headers:
                duplicate_headers.append(normalized)
            seen_headers.add(normalized)

        if duplicate_headers:
            with contextlib.suppress(OSError):
                os.remove(file_path)
            names = ", ".join(repr(name) for name in duplicate_headers)
            return _resp(400, False, f"CSV contains duplicate column names: {names}.")

    file_id = uuid_pkg.uuid4()

    # Extract ZIP archives for image datasets
    if file_type_db == "zip":
        extract_dir_name = safe_filename.rsplit(".", 1)[0]
        extract_path = os.path.join(upload_folder, extract_dir_name)

        def _cleanup_extracted() -> None:
            with contextlib.suppress(OSError):
                os.remove(file_path)
            shutil.rmtree(extract_path, ignore_errors=True)

        max_extracted = 2 * 1024 * 1024 * 1024  # 2 GB decompression-bomb limit
        total_extracted = 0

        success = False
        try:
            os.makedirs(extract_path, exist_ok=True)
            real_extract = os.path.realpath(extract_path)
            with zipfile.ZipFile(file_path, "r") as zf:
                members_to_extract: list[str] = []
                for member in zf.namelist():
                    info = zf.getinfo(member)
                    ext_attr = getattr(info, "external_attr", 0)
                    if isinstance(ext_attr, int) and (ext_attr >> 16) & 0o170000 == 0o120000:
                        return _resp(400, False, "Invalid ZIP: symbolic links are not allowed")
                    member_path = os.path.realpath(os.path.join(extract_path, member))
                    if member_path != real_extract and not member_path.startswith(real_extract + os.sep):
                        return _resp(400, False, "Invalid ZIP: path traversal detected")

                    parts = PurePosixPath(member.replace("\\", "/")).parts
                    if any(part.startswith(".") or part == "__MACOSX" for part in parts):
                        continue

                    total_extracted += info.file_size
                    if total_extracted > max_extracted:
                        return _resp(413, False, "ZIP too large after extraction. Maximum extracted size is 2 GB.")
                    members_to_extract.append(member)

                zf.extractall(extract_path, members=members_to_extract)

            wrapper = _wrapper_folder(members_to_extract)
            if wrapper is not None:
                with tempfile.TemporaryDirectory(dir=upload_folder) as staging:
                    class_root = os.path.join(staging, extract_dir_name)
                    os.rename(os.path.join(extract_path, wrapper), class_root)
                    shutil.rmtree(extract_path)
                    os.rename(class_root, extract_path)
            success = True
        except RuntimeError as exc:
            msg = str(exc).lower()
            if "encrypted" in msg or "password" in msg:
                return _resp(
                    400,
                    False,
                    "Encrypted or password-protected ZIP archives are not supported. Upload an unencrypted ZIP.",
                )
            return _resp(400, False, "Could not extract ZIP archive. File is corrupted or not a valid ZIP.")
        except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, ValueError):
            return _resp(400, False, "Could not extract ZIP archive. File is corrupted or not a valid ZIP.")
        except OSError:
            logger.exception("Filesystem error during ZIP extraction")
            return _resp(500, False, "Error extracting ZIP archive.")
        finally:
            if not success:
                _cleanup_extracted()

        logger.info("Extracted ZIP to %s", extract_path)

        record = DataFile(
            id=file_id,
            file_name=file_name_db,
            file_type=file_type_db,
            disk_name=safe_filename,
            project_id=project_id,
            columns=None,
            row_count=None,
        )
        try:
            db.add(record)
            db.flush()

            db.add(
                ImageProperties(
                    id=file_id,
                    image_size=224,
                    batch_size=32,
                    color_mode="rgb",
                    label_mode="int",
                )
            )
            db.commit()
            return _resp(201, True, "File saved successfully")
        except SQLAlchemyError:
            db.rollback()
            logger.exception("Database error saving ZIP file record")
            _cleanup_extracted()
            return _resp(500, False, "Database error occurred while saving the file")

    # Cache column names and row count at upload time (CSV only)
    columns_list: list[str] | None = None
    row_count: int | None = None
    if file_type_db == "csv":
        columns_list = read_csv_columns(file_path)
        if columns_list is None:
            logger.warning("Could not extract columns from %s", file_path)
        else:
            try:
                row_count = sum(chunk.shape[0] for chunk in pd.read_csv(file_path, chunksize=10_000))
            except (pd.errors.ParserError, pd.errors.EmptyDataError, OSError, UnicodeDecodeError, MemoryError):
                logger.warning("Could not extract row_count from %s", file_path)

    record = DataFile(
        id=file_id,
        file_name=file_name_db,
        file_type=file_type_db,
        disk_name=safe_filename,
        project_id=project_id,
        columns=columns_list,
        row_count=row_count,
    )
    try:
        db.add(record)
        db.commit()
        return _resp(201, True, "File saved successfully")
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Database error saving CSV file record")
        with contextlib.suppress(OSError):
            os.remove(file_path)
        return _resp(500, False, "Database error occurred while saving the file")


def get_all_files_service(
    db: Session, project_id: uuid_pkg.UUID | None = None, offset: int = 0, limit: int = 50
) -> tuple:
    """Return a paginated list of uploaded files with their CSV column names."""
    if offset < 0 or not (1 <= limit <= 100):
        return _resp(400, False, "Invalid pagination parameters: offset must be >= 0 and limit between 1 and 100")

    if project_id is not None:
        project = db.get(Project, project_id)
        if not project:
            return _resp(404, False, "Project not found")

    settings = get_settings()
    upload_folder = settings.upload_folder

    try:
        base_filter = select(DataFile)
        if project_id is not None:
            base_filter = base_filter.where(DataFile.project_id == project_id)

        total = db.exec(select(func.count()).select_from(base_filter.subquery())).one()

        files = db.exec(base_filter.offset(offset).limit(limit)).all()
        data = []
        for file in files:
            # Prefer cached columns/row_count from the DB
            if file.columns is not None:
                fields = file.columns
                row_count = file.row_count or 0
            elif file.file_type == "csv":
                # Backfill: read header + count rows, then persist the cache
                try:
                    real_upload = os.path.realpath(upload_folder)
                    file_path = os.path.realpath(os.path.join(real_upload, file.disk_name))
                    if os.path.commonpath([real_upload, file_path]) != real_upload or file_path == real_upload:
                        raise ValueError("Unsafe disk_name outside upload folder")
                    df_header = pd.read_csv(file_path, nrows=0)
                    fields = list(df_header.columns)
                    row_count = sum(chunk.shape[0] for chunk in pd.read_csv(file_path, chunksize=10_000))
                    file.columns = fields
                    file.row_count = row_count
                    db.add(file)
                    db.commit()
                except (ValueError, OSError, MemoryError):
                    logger.warning("Failed to read CSV for file %s (id=%s)", file.file_name, file.id)
                    fields = []
                    row_count = 0
            else:
                # Non-CSV files (e.g. ZIP) have no columns to cache
                fields = []
                row_count = 0
            data.append(
                {
                    "file_name": file.file_name,
                    "file_type": file.file_type,
                    "file_id": str(file.id),
                    "fields": fields,
                    "row_count": row_count,
                    "error": file.file_type == "csv" and fields == [],
                }
            )
        body = {"success": True, "message": "Saved files found successfully", "data": data}
        body["pagination"] = {"total": total, "offset": offset, "limit": limit}
        return body, 200
    except (pd.errors.ParserError, pd.errors.EmptyDataError):
        logger.exception("CSV parsing error")
        return _resp(500, False, "An error occurred while parsing a CSV file")
    except (SQLAlchemyError, OSError, UnicodeDecodeError, MemoryError):
        logger.exception("Error fetching files")
        return _resp(500, False, "An error occurred while fetching the files")


def delete_one_file_by_id_service(db: Session, file_id: uuid_pkg.UUID) -> tuple:
    """Delete a file from disk and remove its DB record."""
    settings = get_settings()
    upload_folder = settings.upload_folder

    try:
        file = db.exec(select(DataFile).where(DataFile.id == file_id)).first()
        if not file:
            return _resp(400, False, "File not in the DB")

        real_upload = os.path.realpath(upload_folder)
        file_path = os.path.realpath(os.path.join(real_upload, file.disk_name))
        if not file_path.startswith(real_upload + os.sep):
            return _resp(400, False, "Invalid file path: escapes upload directory")

        # Null out every ModelBasic that references this DataFile so FK
        # constraints do not block the DB delete.
        model_basics = db.exec(select(ModelBasic).where(ModelBasic.file_id == file_id)).all()
        for mb in model_basics:
            mb.file_id = None
            db.add(mb)

        # Delete associated DataProcess record (target field) so FK constraints
        # do not block the DB delete across all database engines.
        data_processes = db.exec(select(DataProcess).where(DataProcess.file_id == file_id)).all()
        for dp in data_processes:
            db.delete(dp)

        # Delete associated ImageProperties record (for ZIP datasets) so FK constraints
        # do not block the DB delete across all database engines.
        if file.file_type == "zip":
            image_props = db.exec(select(ImageProperties).where(ImageProperties.id == file_id)).first()
            if image_props:
                db.delete(image_props)

        db.delete(file)
        db.commit()
    except (SQLAlchemyError, OSError):
        db.rollback()
        logger.exception("Error deleting file")
        return _resp(500, False, "An error occurred while deleting the file")

    # Remove the file from disk only AFTER the DB commit succeeds, so a
    # failed commit does not orphan the disk file with a surviving DB record.
    # Disk failures after a successful commit are logged but do not revert the
    # deletion — the record is already gone from the application's perspective.
    try:
        invalidate_csv_cache(file_path)
        with contextlib.suppress(FileNotFoundError):
            os.remove(file_path)

        # Clean up any preprocessing backup (.bak) to prevent orphaned storage leaks
        bak_path = file_path + ".bak"
        if os.path.isfile(bak_path):
            with contextlib.suppress(FileNotFoundError):
                os.remove(bak_path)

        if file.file_type == "zip" and "." in file.disk_name:
            extract_dir_name = file.disk_name.rsplit(".", 1)[0]
            extract_path = os.path.realpath(os.path.join(real_upload, extract_dir_name))
            if extract_path.startswith(real_upload + os.sep):
                shutil.rmtree(extract_path, ignore_errors=True)
    except OSError:
        logger.exception("Failed to remove disk file for id=%s", file_id)
        return _resp(200, True, "File record deleted, but the physical file could not be removed from storage")

    return _resp(200, True, "File deleted successfully")


def _sanitize_cell(val: Any) -> Any:
    """Convert non-finite floats (NaN, inf, -inf) and numpy scalars to JSON-safe values."""
    if val is None:
        return None
    if hasattr(val, "item"):
        val = val.item()
    if isinstance(val, float) and not math.isfinite(val):
        return None
    return val


def preview_file_service(db: Session, file_id: uuid_pkg.UUID, rows: int = 20) -> tuple:
    """Return column names, total row count, and the first N rows of an uploaded CSV dataset."""
    if not (1 <= rows <= 100):
        return _resp(400, False, "Invalid rows parameter: must be between 1 and 100")

    file = db.exec(select(DataFile).where(DataFile.id == file_id)).first()
    if file is None:
        return _resp(404, False, "Dataset was not found.")

    if file.file_type.lower() != "csv":
        return _resp(400, False, "Preview is only supported for CSV datasets")

    upload_folder = get_settings().upload_folder
    real_upload = os.path.realpath(upload_folder)
    raw_path = os.path.join(real_upload, file.disk_name)
    if os.path.islink(raw_path):
        return _resp(400, False, "Invalid file path: escapes upload directory")
    file_path = os.path.realpath(raw_path)
    if os.path.commonpath([real_upload, file_path]) != real_upload or file_path == real_upload:
        return _resp(400, False, "Invalid file path: escapes upload directory")

    if not os.path.isfile(file_path):
        return _resp(404, False, "Dataset file not found on disk")

    try:
        df = pd.read_csv(file_path, nrows=rows)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, ValueError, OSError) as exc:
        return _resp(400, False, f"Unable to parse CSV file: {exc}")

    columns = [str(c) for c in df.columns]
    records = [
        {str(col): _sanitize_cell(val) for col, val in zip(columns, row, strict=True)}
        for row in df.itertuples(index=False, name=None)
    ]

    total_rows = file.row_count
    if total_rows is None:
        try:
            total_rows = sum(chunk.shape[0] for chunk in pd.read_csv(file_path, chunksize=10_000))
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, OSError):
            total_rows = len(records)

    return _resp(
        200,
        True,
        "File preview retrieved successfully",
        {
            "file_id": str(file.id),
            "file_name": file.file_name,
            "columns": columns,
            "total_rows": total_rows,
            "preview_rows": len(records),
            "rows": records,
        },
    )
