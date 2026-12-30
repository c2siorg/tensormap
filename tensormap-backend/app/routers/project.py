import uuid as uuid_pkg
from typing import Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse
from sqlmodel import Session

from app.database import get_db
from app.schemas.project import ProjectCreateRequest, ProjectDuplicateRequest, ProjectUpdateRequest
from app.services.project import (
    create_project_service,
    delete_project_service,
    duplicate_project_service,
    get_all_projects_service,
    get_project_by_id_service,
    get_project_summary_service,
    update_project_service,
)
from app.shared.logging_config import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["project"])


@router.post("/project")
def create_project(request: ProjectCreateRequest, db: Session = Depends(get_db)):
    """Create a new project with a name and optional description."""
    logger.debug("Creating project: name=%s", request.name)
    body, status_code = create_project_service(db, data=request)
    return JSONResponse(status_code=status_code, content=body)


@router.get("/project")
def get_all_projects(
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    q: str | None = Query(None, description="Case-insensitive search on project name or description"),
    sort_by: Literal["name", "created_on", "updated_on"] = Query("updated_on"),
    order: Literal["asc", "desc"] = Query("desc"),
    db: Session = Depends(get_db),
):
    """List all projects with file and model counts, optional search, and sorting."""
    body, status_code = get_all_projects_service(
        db,
        offset=offset,
        limit=limit,
        q=q,
        sort_by=sort_by,
        order=order,
    )
    return JSONResponse(status_code=status_code, content=body)


@router.get("/project/{project_id}")
def get_project(project_id: uuid_pkg.UUID, db: Session = Depends(get_db)):
    """Retrieve a single project by its ID."""
    body, status_code = get_project_by_id_service(db, project_id=project_id)
    return JSONResponse(status_code=status_code, content=body)


@router.get("/project/{project_id}/summary")
def get_project_summary(project_id: uuid_pkg.UUID, db: Session = Depends(get_db)):
    """Retrieve an aggregated summary of a project's datasets, models, and training jobs."""
    body, status_code = get_project_summary_service(db, project_id=project_id)
    return JSONResponse(status_code=status_code, content=body)


@router.post("/project/{project_id}/duplicate", status_code=201)
def duplicate_project(
    project_id: uuid_pkg.UUID,
    request: ProjectDuplicateRequest | None = None,
    db: Session = Depends(get_db),
):
    """Duplicate a project's metadata and optionally clone its saved models."""
    body, status_code = duplicate_project_service(db, project_id=project_id, data=request)
    return JSONResponse(status_code=status_code, content=body)


@router.patch("/project/{project_id}")
def update_project(project_id: uuid_pkg.UUID, request: ProjectUpdateRequest, db: Session = Depends(get_db)):
    """Partially update a project's name and/or description."""
    logger.debug("Updating project_id=%s", project_id)
    body, status_code = update_project_service(db, project_id=project_id, data=request)
    return JSONResponse(status_code=status_code, content=body)


@router.delete("/project/{project_id}")
def delete_project(project_id: uuid_pkg.UUID, db: Session = Depends(get_db)):
    """Delete a project and cascade-delete its files and models."""
    logger.debug("Deleting project_id=%s", project_id)
    body, status_code = delete_project_service(db, project_id=project_id)
    return JSONResponse(status_code=status_code, content=body)
