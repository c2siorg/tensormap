import io
import json
import uuid as uuid_pkg

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse, StreamingResponse
from sqlmodel import Session
from werkzeug.utils import secure_filename

from app.database import get_db
from app.layers.registry import serialize_registry
from app.schemas.deep_learning import (
    ModelCloneRequest,
    ModelNameRequest,
    ModelSaveRequest,
    ModelTemplateImportRequest,
    ModelValidateRequest,
    TrainingConfigRequest,
)
from app.services.deep_learning import (
    check_model_name_service,
    clone_model_service,
    delete_model_service,
    export_model_template_service,
    get_available_model_list,
    get_code_service,
    get_model_architecture_service,
    get_model_count_service,
    get_model_graph_service,
    get_training_history_service,
    import_model_template_service,
    model_save_service,
    model_validate_service,
    update_training_config_service,
)
from app.services.model_profiler import profile_model_service
from app.shared.logging_config import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["deep-learning"])


@router.get("/layers")
def get_layers():
    """
    Return the complete layer registry for the frontend.

    This endpoint provides all supported layer types with their specifications,
    enabling the frontend to render a dynamic, categorized sidebar and
    generate appropriate property panels.
    """
    logger.debug("Fetching layer registry")
    return JSONResponse(status_code=200, content=serialize_registry())


@router.post("/model/validate")
def validate_model(request: ModelValidateRequest, db: Session = Depends(get_db)):
    """Validate a ReactFlow graph as a Keras model and persist the configuration."""
    logger.debug("Validating model for project_id=%s", request.project_id)
    body, status_code = model_validate_service(db, incoming=request.model_dump(), project_id=request.project_id)
    return JSONResponse(status_code=status_code, content=body)


@router.post("/model/save")
def save_model(request: ModelSaveRequest, db: Session = Depends(get_db)):
    """Save a model architecture from the canvas (no training config)."""
    logger.debug("Saving model architecture: model_name=%s", request.model_name)
    body, status_code = model_save_service(
        db, incoming=request.model.model_dump(), model_name=request.model_name, project_id=request.project_id
    )
    return JSONResponse(status_code=status_code, content=body)


@router.patch("/model/training-config")
def update_training_config(request: TrainingConfigRequest, db: Session = Depends(get_db)):
    """Set training configuration on a previously saved model."""
    logger.debug("Updating training config for model_name=%s", request.model_name)
    body, status_code = update_training_config_service(
        db, model_name=request.model_name, config=request.model_dump(), project_id=request.project_id
    )
    return JSONResponse(status_code=status_code, content=body)


@router.post("/model/code")
def get_code(request: ModelNameRequest, db: Session = Depends(get_db)):
    """Generate and download a Python training script for a saved model."""
    logger.debug("Generating code for model_name=%s", request.model_name)
    result, status_code = get_code_service(db, model_name=request.model_name, project_id=request.project_id)
    if status_code == 200:
        safe_name = secure_filename(str(result.get("file_name") or "")) or "model.py"
        temp_file = io.BytesIO(result["content"].encode())
        return StreamingResponse(
            temp_file,
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
        )
    return JSONResponse(status_code=status_code, content=result)


@router.get("/model/{model_name}/graph")
def get_model_graph(
    model_name: str,
    project_id: uuid_pkg.UUID | None = Query(None),
    db: Session = Depends(get_db),
):
    """Retrieve the full ReactFlow graph for a saved model."""
    body, status_code = get_model_graph_service(db, model_name=model_name, project_id=project_id)
    return JSONResponse(status_code=status_code, content=body)


@router.delete("/model/{model_id}")
async def delete_model(
    model_id: int,
    db: Session = Depends(get_db),
):
    """Delete a saved model and its associated configuration records."""
    logger.info("Deleting model id=%s", model_id)
    body, status_code = delete_model_service(db, model_id=model_id)
    return JSONResponse(status_code=status_code, content=body)


@router.post("/model/{model_id}/clone", status_code=201)
def clone_model(
    model_id: int,
    request: ModelCloneRequest,
    db: Session = Depends(get_db),
):
    """Clone an existing model architecture (and optionally training config) under a new name."""
    logger.info("Cloning model id=%s to model_name=%s", model_id, request.model_name)
    body, status_code = clone_model_service(
        db,
        model_id=model_id,
        model_name=request.model_name,
        project_id=request.project_id,
        include_training_config=request.include_training_config,
    )
    return JSONResponse(status_code=status_code, content=body)


@router.get("/model/{model_id}/profile")
def get_model_profile(
    model_id: int,
    batch_size: int = Query(32, ge=1, le=1024),
    db: Session = Depends(get_db),
):
    """Profile model layer parameters, memory footprint, and architectural diagnostics."""
    logger.debug("Profiling model complexity: model_id=%s batch_size=%d", model_id, batch_size)
    body, status_code = profile_model_service(db, model_id=model_id, batch_size=batch_size)
    return JSONResponse(status_code=status_code, content=body)


@router.get("/model/{model_id}/export-template")
def export_model_template(
    model_id: int,
    download: bool = Query(False),
    db: Session = Depends(get_db),
):
    """Export a saved model architecture and portable training config as a versioned JSON template."""
    body, status_code = export_model_template_service(db, model_id=model_id)
    if status_code == 200 and download:
        safe_name = secure_filename(body["data"]["model_name"]) or "model"
        content = json.dumps(body["data"], indent=2).encode("utf-8")
        return StreamingResponse(
            io.BytesIO(content),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}.tensormap.json"'},
        )
    return JSONResponse(status_code=status_code, content=body)


@router.post("/model/import-template", status_code=201)
def import_model_template(request: ModelTemplateImportRequest, db: Session = Depends(get_db)):
    """Import a portable model architecture template JSON under a new model name."""
    body, status_code = import_model_template_service(
        db,
        model_name=request.model_name,
        project_id=request.project_id,
        schema_version=request.schema_version,
        model_type=request.model_type,
        graph_json=request.graph_json,
        graph_ir=request.graph_ir,
        training_config=(
            request.training_config.model_dump(exclude_none=True) if request.training_config is not None else None
        ),
    )
    return JSONResponse(status_code=status_code, content=body)


@router.get("/model/model-list")
def get_model_list(
    project_id: uuid_pkg.UUID | None = Query(None),
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    db: Session = Depends(get_db),
):
    """Return a paginated list of saved model names (backward compatible)."""
    body, status_code = get_available_model_list(db, project_id=project_id, offset=offset, limit=limit)
    return JSONResponse(status_code=status_code, content=body)


@router.get("/model/training-history")
def get_training_history(
    project_id: uuid_pkg.UUID | None = Query(None),
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    db: Session = Depends(get_db),
):
    """Return a paginated list of models with enriched metadata for training history view."""
    body, status_code = get_training_history_service(db, project_id=project_id, offset=offset, limit=limit)
    return JSONResponse(status_code=status_code, content=body)


@router.get("/model/check-name")
def check_model_name(
    model_name: str = Query(),
    project_id: uuid_pkg.UUID | None = Query(None),
    db: Session = Depends(get_db),
):
    """Check if a model name is available."""
    body, status_code = check_model_name_service(db, model_name=model_name, project_id=project_id)
    return JSONResponse(status_code=status_code, content=body)


@router.get("/model/count")
def get_model_count(
    project_id: uuid_pkg.UUID | None = Query(None),
    db: Session = Depends(get_db),
):
    """Get the total count of saved models."""
    body, status_code = get_model_count_service(db, project_id=project_id)
    return JSONResponse(status_code=status_code, content=body)


@router.get("/model/architecture/{model_id}")
def get_model_architecture(
    model_id: int,
    include_stats: bool = Query(False),
    db: Session = Depends(get_db),
):
    """Retrieve model architecture details with optional parameter count.

    Args:
        model_id: Model ID
        include_stats: If True, includes param_count and estimated size

    Returns:
        {
            "success": true,
            "model_id": int,
            "model_name": str,
            "graph_ir": dict,
            "param_count": int (if include_stats=true),
            "size_mb": float (if include_stats=true)
        }
    """
    logger.debug("Fetching model architecture for model_id=%s, include_stats=%s", model_id, include_stats)
    body, status_code = get_model_architecture_service(db, model_id=model_id, include_stats=include_stats)
    return JSONResponse(status_code=status_code, content=body)
