import uuid as uuid_pkg
from typing import Literal

from fastapi import APIRouter, Depends, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from sqlmodel import Session

from app.database import get_db
from app.schemas.data_process import (
    ImagePropertiesUpdateRequest,
    PreprocessRequest,
    TargetAddRequest,
)
from app.services.data_process import (
    add_target_service,
    delete_one_target_by_id_service,
    get_all_targets_service,
    get_class_imbalance_service,
    get_column_stats_service,
    get_correlation_matrix,
    get_data_metrics,
    get_dataset_backup_status_service,
    get_feature_distribution_service,
    get_file_data,
    get_one_target_by_id_service,
    get_vif_metrics,
    preprocess_data,
    revert_data_process_service,
)
from app.services.dataset_drift import compute_dataset_drift
from app.services.dataset_quality import analyze_dataset_quality
from app.services.image_process import get_image_properties_service, update_image_properties_service
from app.services.outlier_profiler import profile_dataset_outliers
from app.services.schema_inference_service import infer_dataset_schema_service
from app.shared.logging_config import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["data-process"])


@router.get("/data/process/quality/{file_id}")
def get_dataset_quality(
    file_id: uuid_pkg.UUID,
    target_field: str | None = Query(None),
    problem_type_id: int | None = Query(None, ge=1, le=3),
    training_split: float | None = Query(None),
    db: Session = Depends(get_db),
):
    """Return a read-only quality report for a dataset and its selected target."""
    body, status_code = analyze_dataset_quality(
        db,
        file_id=file_id,
        target_field=target_field,
        problem_type_id=problem_type_id,
        training_split=training_split,
    )
    return JSONResponse(status_code=status_code, content=body)


@router.get("/data/process/class-imbalance/{file_id}")
@router.get("/data/process/{file_id}/class-imbalance", deprecated=True, include_in_schema=False)
@router.get("/data/process/imbalance/{file_id}", deprecated=True, include_in_schema=False)
def get_class_imbalance(
    file_id: uuid_pkg.UUID,
    target_field: str | None = Query(None),
    db: Session = Depends(get_db),
):
    """Compute class distribution, entropy, Gini impurity, and balanced class weights."""
    body, status_code = get_class_imbalance_service(db, file_id=file_id, target_field=target_field)
    return JSONResponse(status_code=status_code, content=body)


@router.get("/data/process/drift/{file_id}")
def get_dataset_drift(
    file_id: uuid_pkg.UUID,
    baseline_file_id: uuid_pkg.UUID | None = Query(None),
    training_split: float = Query(0.8, ge=0.1, le=0.9),
    split_strategy: str = Query("sequential", pattern="^(sequential|random)$"),
    seed: int = Query(42, ge=0, le=2**32 - 1),
    alpha: float = Query(0.05, ge=0.001, le=0.5),
    db: Session = Depends(get_db),
):
    """Profile dataset drift and covariate shift for a tabular dataset."""
    body, status_code = compute_dataset_drift(
        db,
        file_id=file_id,
        baseline_file_id=baseline_file_id,
        training_split=training_split,
        split_strategy=split_strategy,
        seed=seed,
        alpha=alpha,
    )
    return JSONResponse(status_code=status_code, content=body)


@router.get("/data/process/{file_id}/outliers")
def get_dataset_outliers(
    file_id: uuid_pkg.UUID,
    method: Literal["iqr", "mad", "both"] = Query("both"),
    iqr_multiplier: float = Query(1.5, gt=0.0, le=10.0),
    z_threshold: float = Query(3.5, gt=0.0, le=20.0),
    db: Session = Depends(get_db),
):
    """Profile numeric column outliers using IQR fences and Modified Z-score (MAD)."""
    body, status_code = profile_dataset_outliers(
        db,
        file_id=file_id,
        method=method,
        iqr_multiplier=iqr_multiplier,
        z_threshold=z_threshold,
    )
    return JSONResponse(status_code=status_code, content=body)


@router.get("/data/process/schema/{file_id}")
def infer_dataset_schema(
    file_id: uuid_pkg.UUID,
    sample_size: int = Query(1000, ge=10, le=50000),
    db: Session = Depends(get_db),
):
    """Infers semantic column types, detects dates and keys, and suggests pre-processing actions."""
    logger.debug("Inferring dataset schema: file_id=%s sample_size=%d", file_id, sample_size)
    body, status_code = infer_dataset_schema_service(db, file_id=file_id, sample_size=sample_size)
    return JSONResponse(status_code=status_code, content=body)


@router.post("/data/process/target")
def add_target(request: TargetAddRequest, db: Session = Depends(get_db)):
    """Set the target field for a dataset file."""
    logger.debug("Adding target field '%s' for file_id=%s", request.target, request.file_id)
    body, status_code = add_target_service(db, file_id=request.file_id, target=request.target)
    return JSONResponse(status_code=status_code, content=body)


@router.get("/data/process/target")
def get_all_targets(
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    db: Session = Depends(get_db),
):
    """List all target field assignments with pagination."""
    body, status_code = get_all_targets_service(db, offset=offset, limit=limit)
    return JSONResponse(status_code=status_code, content=body)


@router.get("/data/process/target/{file_id}")
def get_target_by_file(file_id: uuid_pkg.UUID, db: Session = Depends(get_db)):
    """Retrieve the target field for a specific file."""
    body, status_code = get_one_target_by_id_service(db, file_id=file_id)
    return JSONResponse(status_code=status_code, content=body)


@router.delete("/data/process/target/{file_id}")
def delete_target(file_id: uuid_pkg.UUID, db: Session = Depends(get_db)):
    """Remove the target field assignment for a file."""
    logger.debug("Deleting target field for file_id=%s", file_id)
    body, status_code = delete_one_target_by_id_service(db, file_id=file_id)
    return JSONResponse(status_code=status_code, content=body)


@router.get("/data/process/data_metrics/{file_id}")
def get_metrics(file_id: uuid_pkg.UUID, db: Session = Depends(get_db)):
    """Return descriptive statistics and correlation matrix for a CSV file."""
    body, status_code = get_data_metrics(db, file_id=file_id)
    return JSONResponse(status_code=status_code, content=body)


# The handlers below read and analyse whole CSV files with synchronous pandas and
# DB calls. They are declared ``def`` on purpose: FastAPI runs sync handlers in its
# threadpool, whereas an ``async def`` handler would execute this work on the event
# loop and block every other request (including Socket.IO training progress) until
# the CSV work finishes. Do not change them back to ``async def`` without moving the
# blocking work into a threadpool.
@router.get("/data/process/stats/{file_id}")
def get_column_stats(file_id: uuid_pkg.UUID, db: Session = Depends(get_db)):
    """Return per-column descriptive statistics for a CSV file."""
    body, status_code = get_column_stats_service(db, file_id=file_id)
    return JSONResponse(status_code=status_code, content=body)


@router.get("/data/process/distribution/{file_id}")
def get_feature_distribution(file_id: uuid_pkg.UUID, db: Session = Depends(get_db)):
    """Return distribution profiles, histograms, and outlier statistics for a CSV file."""
    body, status_code = get_feature_distribution_service(db, file_id=file_id)
    return JSONResponse(status_code=status_code, content=body)


@router.get("/data/process/correlation/{file_id}")
def get_correlation(file_id: uuid_pkg.UUID, db: Session = Depends(get_db)):
    """Return the pairwise correlation matrix for all numeric columns in a CSV file."""
    body, status_code = get_correlation_matrix(db, file_id=file_id)
    return JSONResponse(status_code=status_code, content=body)


@router.get("/data/process/vif/{file_id}")
async def get_vif(file_id: uuid_pkg.UUID, db: Session = Depends(get_db)):
    """Return Variance Inflation Factor (VIF) and multicollinearity diagnostics for a CSV file."""
    body, status_code = await run_in_threadpool(get_vif_metrics, db, file_id=file_id)
    return JSONResponse(status_code=status_code, content=body)


@router.get("/data/process/file/{file_id}")
def get_file(
    file_id: uuid_pkg.UUID,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=1000),
    db: Session = Depends(get_db),
):
    """Return a paginated slice of a CSV file's contents with pagination metadata."""
    body, status_code = get_file_data(db, file_id=file_id, page=page, page_size=page_size)
    return JSONResponse(status_code=status_code, content=body)


@router.post("/data/process/preprocess/{file_id}")
def preprocess(file_id: uuid_pkg.UUID, request: PreprocessRequest, db: Session = Depends(get_db)):
    """Apply transformations to a CSV file, overwriting it in place."""
    logger.debug("Preprocessing file_id=%s with %d transformations", file_id, len(request.transformations))
    body, status_code = preprocess_data(db, file_id=file_id, transformations=request.transformations)
    return JSONResponse(status_code=status_code, content=body)


@router.post("/data/process/revert/{file_id}")
def revert_preprocess(file_id: uuid_pkg.UUID, db: Session = Depends(get_db)):
    """Revert a CSV file to its pre-processed state using the backup file."""
    logger.debug("Reverting preprocessing for file_id=%s", file_id)
    body, status_code = revert_data_process_service(db, file_id=file_id)
    return JSONResponse(status_code=status_code, content=body)


@router.get("/data/process/backup/{file_id}")
def get_backup_status(file_id: uuid_pkg.UUID, db: Session = Depends(get_db)):
    """Check if a preprocessing backup exists for a CSV file and return its details."""
    body, status_code = get_dataset_backup_status_service(db, file_id=file_id)
    return JSONResponse(status_code=status_code, content=body)


@router.get("/data/process/image/{file_id}")
def get_image_properties(file_id: uuid_pkg.UUID, db: Session = Depends(get_db)):
    """Retrieve image dataset properties, classes, and sample counts for a ZIP dataset."""
    body, status_code = get_image_properties_service(db, file_id=file_id)
    return JSONResponse(status_code=status_code, content=body)


@router.patch("/data/process/image/{file_id}")
def update_image_properties(
    file_id: uuid_pkg.UUID,
    request: ImagePropertiesUpdateRequest,
    db: Session = Depends(get_db),
):
    """Update image dataset preprocessing configuration for a ZIP dataset."""
    body, status_code = update_image_properties_service(db, file_id=file_id, updates=request)
    return JSONResponse(status_code=status_code, content=body)
