"""API endpoints for holdout model evaluation, error diagnostics, and batch prediction."""

from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from app.database import get_session
from app.schemas.evaluation import (
    BatchEvaluationRequest,
    BatchEvaluationResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
)
from app.services.evaluation_service import EvaluationService
from app.shared.logging_config import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/model/analysis", tags=["evaluation"])

_service = EvaluationService()


def _evaluate_in_thread(
    job_id: str,
    payload: BatchEvaluationRequest,
) -> BatchEvaluationResponse:
    with get_session() as worker_session:
        return _service.evaluate_holdout_dataset(
            job_id=job_id,
            file_id=payload.file_id,
            target_field=payload.target_field,
            batch_size=payload.batch_size,
            session=worker_session,
        )


def _batch_predict_in_thread(
    job_id: str,
    payload: BatchPredictionRequest,
) -> BatchPredictionResponse:
    with get_session() as worker_session:
        _, response = _service.run_batch_prediction(
            job_id=job_id,
            file_id=payload.file_id,
            batch_size=payload.batch_size,
            session=worker_session,
        )
        return response


def _export_batch_predictions_in_thread(
    job_id: str,
    payload: BatchPredictionRequest,
) -> str:
    with get_session() as worker_session:
        return _service.export_batch_predictions_csv(
            job_id=job_id,
            file_id=payload.file_id,
            batch_size=payload.batch_size,
            session=worker_session,
        )


@router.post(
    "/{job_id}/evaluate",
    response_model=BatchEvaluationResponse,
    summary="Evaluate trained model on holdout dataset",
)
async def evaluate_holdout_dataset(
    job_id: str,
    payload: BatchEvaluationRequest,
) -> BatchEvaluationResponse:
    """Evaluates a trained model against an uploaded test or validation dataset.

    Computes comprehensive evaluation metrics (Accuracy, Precision, Recall, F1, Log Loss
    for classification; MSE, RMSE, MAE, R², MAPE, Max Error for regression) and
    identifies top 10 misclassified or largest residual error samples.
    """
    logger.info("Evaluating job %s on dataset %s", job_id, payload.file_id)
    return await run_in_threadpool(_evaluate_in_thread, job_id, payload)


@router.post(
    "/{job_id}/batch-predict",
    response_model=BatchPredictionResponse,
    summary="Generate batch predictions on dataset",
)
async def run_batch_prediction(
    job_id: str,
    payload: BatchPredictionRequest,
) -> BatchPredictionResponse:
    """Generates batch predictions on an uploaded dataset and returns preview rows."""
    logger.info("Running batch predictions for job %s on dataset %s", job_id, payload.file_id)
    return await run_in_threadpool(_batch_predict_in_thread, job_id, payload)


@router.post(
    "/{job_id}/batch-predict/export",
    summary="Download batch predictions as CSV",
)
async def export_batch_predictions(
    job_id: str,
    payload: BatchPredictionRequest,
) -> StreamingResponse:
    """Runs batch predictions and streams the full scored dataset as a downloadable CSV."""
    logger.info("Exporting batch prediction CSV for job %s on dataset %s", job_id, payload.file_id)
    csv_content = await run_in_threadpool(_export_batch_predictions_in_thread, job_id, payload)
    filename = f"predictions_{job_id[:8]}.csv"
    return StreamingResponse(
        iter([csv_content]),
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Access-Control-Expose-Headers": "Content-Disposition",
        },
    )
