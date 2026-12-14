"""Analysis router for post-training interpretability.

Provides endpoints for:
- Confusion matrices and classification reports
- Feature importance analysis
- Paginated prediction results

Routes to different analysis types based on the problem type the job was trained
with (recorded in training_job.reproducibility, falling back to model_basic.model_type):
- classification (1): confusion matrix, classification report, feature importance
- regression (2): residual plot, error histogram, feature importance (MSE-based)
- image_classification (3): confusion matrix, classification report, per-class grid

Analyses are computed on the dataset, target and split recorded when the job was
trained. If the dataset file changed afterwards (for example by preprocessing),
endpoints that need to recompute return 409; cached results are still served.
"""

import asyncio
import csv
import io
import json
import math
import re
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse, Response
from sqlmodel import Session

from app.database import get_db
from app.models.training_job import TrainingJob, TrainingStatus
from app.services.interpretability import DatasetChangedError, InterpretabilityService
from app.shared.logging_config import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/model/analysis", tags=["analysis"])

# Singleton service instance — stateless, safe to share across requests.
_service = InterpretabilityService()

_EXPORT_KEYS_BY_TYPE = {
    "classification": ("confusion_matrix", "roc_curve", "feature_importance", "uncertainty"),
    "regression": ("regression_analysis", "feature_importance"),
    "image_classification": ("confusion_matrix", "roc_curve"),
}


def _flatten_export_value(value, path=""):
    """Yield JSON Pointer paths, node types, and JSON-encoded values."""
    if isinstance(value, dict):
        yield path, "object", "{}" if not value else ""
        for key in sorted(value):
            segment = str(key).replace("~", "~0").replace("/", "~1")
            yield from _flatten_export_value(value[key], f"{path}/{segment}")
    elif isinstance(value, (list, tuple)):
        yield path, "array", "[]" if not value else ""
        for index, item in enumerate(value):
            yield from _flatten_export_value(item, f"{path}/{index}")
    else:
        yield path, "scalar", json.dumps(_json_safe(value), ensure_ascii=False, allow_nan=False)


def _json_safe(value):
    """Convert non-finite cached numbers to JSON null instead of invalid JSON."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _verify_job_completed(job_id: str, session: Session) -> TrainingJob:
    """Verify that a training job exists and is completed.

    Args:
        job_id: Training job ID
        session: Database session

    Returns:
        TrainingJob instance

    Raises:
        HTTPException: 404 if job not found, 400 if job not completed
    """
    job = session.get(TrainingJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Training job not found")

    if job.status != TrainingStatus.COMPLETED:
        raise HTTPException(
            status_code=400,
            detail=f"Analysis only available for completed jobs. Current status: {job.status}",
        )

    return job


def get_analysis_type(job_id: str, session: Session) -> str:
    """Returns 'classification', 'regression', or 'image_classification'.

    Resolves the problem type by following training_job → model_basic → model_type.

    Args:
        job_id: Training job ID
        session: Database session

    Returns:
        String identifying the analysis type

    Raises:
        HTTPException: 404 if job or model not found
    """
    try:
        return _service.get_analysis_type(job_id, session)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{job_id}/confusion-matrix")
async def get_confusion_matrix(
    job_id: str,
    db: Session = Depends(get_db),
):
    """Returns confusion matrix and classification report.

    Args:
        job_id: Training job ID

    Returns:
        {
            "confusion_matrix": [[int, ...], ...],
            "classification_report": {
                "class_0": {"precision": float, "recall": float, "f1-score": float},
                ...
            },
            "overall_accuracy": float,
            "class_names": [str, ...],
            "n_samples": int,
            "analysis_type": "classification",
            "cached": bool
        }

    Status:
        - 200: Analysis available (from cache or computed)
        - 400: Job not completed or regression model
        - 404: Job not found
    """
    # Verify job exists and is completed
    _verify_job_completed(job_id, db)

    # Task-type routing: confusion matrix not available for regression
    analysis_type = get_analysis_type(job_id, db)
    if analysis_type == "regression":
        raise HTTPException(
            status_code=400,
            detail="Confusion matrix not available for regression models. Use /residuals instead.",
        )

    # Check if result was already cached
    cached = _service.cache.get_cached(job_id, "confusion_matrix", db)
    if cached:
        return JSONResponse(status_code=200, content={**cached, "cached": True})

    # Compute and cache
    try:
        result = await _service.compute_confusion_matrix_async(job_id, db)
    except DatasetChangedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (ValueError, FileNotFoundError, OSError) as exc:
        logger.exception("Confusion matrix computation failed for job %s", job_id)
        raise HTTPException(status_code=500, detail=f"Analysis computation failed: {exc}") from exc
    return JSONResponse(status_code=200, content={**result, "cached": False})


@router.get("/{job_id}/roc-curve")
async def get_roc_curve(
    job_id: str,
    db: Session = Depends(get_db),
):
    """Returns ROC and Precision-Recall curve evaluation metrics.

    Args:
        job_id: Training job ID

    Returns:
        {
            "classes": [
                {
                    "class_index": int,
                    "class_name": str,
                    "roc": {
                        "fpr": [float, ...],
                        "tpr": [float, ...],
                        "thresholds": [float, ...],
                        "auc": float | None,
                    },
                    "pr": {
                        "precision": [float, ...],
                        "recall": [float, ...],
                        "thresholds": [float, ...],
                        "auc": float | None,
                    },
                },
            ],
            "macro_roc_auc": float | None,
            "macro_pr_auc": float | None,
            "is_binary": bool,
            "class_names": [str, ...],
            "n_samples": int,
            "analysis_type": "classification",
            "cached": bool
        }

    Status:
        - 200: Analysis available (from cache or computed)
        - 400: Job not completed or regression model
        - 404: Job not found
    """
    _verify_job_completed(job_id, db)

    analysis_type = get_analysis_type(job_id, db)
    if analysis_type == "regression":
        raise HTTPException(
            status_code=400,
            detail="ROC and Precision-Recall curves are only available for classification models.",
        )

    cached = _service.cache.get_cached(job_id, "roc_curve", db)
    if cached:
        return JSONResponse(status_code=200, content={**cached, "cached": True})

    try:
        result = await _service.compute_roc_curve_async(job_id, db)
    except DatasetChangedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (ValueError, FileNotFoundError, OSError) as exc:
        logger.exception("ROC curve computation failed for job %s", job_id)
        raise HTTPException(status_code=500, detail=f"Analysis computation failed: {exc}") from exc
    return JSONResponse(status_code=200, content={**result, "cached": False})


@router.get("/{job_id}/calibration-curve")
async def get_calibration_curve(
    job_id: str,
    n_bins: int = Query(10, ge=5, le=30, description="Number of probability confidence bins"),
    db: Session = Depends(get_db),
):
    """Returns probability calibration curves and reliability metrics.

    Computes empirical accuracy vs. mean predicted confidence across bins,
    along with Expected Calibration Error (ECE), Maximum Calibration Error (MCE),
    Brier Score Loss, and confidence histograms for classification models.

    Args:
        job_id: Training job ID
        n_bins: Number of confidence bins (default: 10, between 5 and 30)

    Returns:
        {
            "classes": [
                {
                    "class_index": int,
                    "class_name": str,
                    "brier_score": float | None,
                    "ece": float | None,
                    "mce": float | None,
                    "points": [
                        {
                            "bin_index": int,
                            "bin_label": str,
                            "mean_predicted": float,
                            "fraction_positives": float | None,
                            "count": int,
                            "error": float | None,
                        }, ...
                    ],
                    "histogram": [ ... ],
                },
            ],
            "macro_brier_score": float | None,
            "macro_ece": float | None,
            "macro_mce": float | None,
            "is_binary": bool,
            "class_names": [str, ...],
            "n_samples": int,
            "n_bins": int,
            "analysis_type": "classification",
            "cached": bool
        }
    """
    _verify_job_completed(job_id, db)

    analysis_type = get_analysis_type(job_id, db)
    if analysis_type == "regression":
        raise HTTPException(
            status_code=400,
            detail="Calibration curve analysis is only available for classification models.",
        )

    cache_key = f"calibration_curve_{n_bins}"
    cached = _service.cache.get_cached(job_id, cache_key, db)
    if cached:
        return JSONResponse(status_code=200, content={**cached, "cached": True})

    try:
        result = await _service.compute_calibration_curve_async(job_id, db, n_bins=n_bins)
    except DatasetChangedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (ValueError, FileNotFoundError, OSError) as exc:
        logger.exception("Calibration curve computation failed for job %s", job_id)
        raise HTTPException(status_code=500, detail=f"Analysis computation failed: {exc}") from exc
    return JSONResponse(status_code=200, content={**result, "cached": False})


@router.get("/{job_id}/uncertainty")
async def get_prediction_uncertainty(
    job_id: str,
    top_n: int = Query(10, ge=1, le=100, description="Number of top ambiguous samples to return"),
    db: Session = Depends(get_db),
):
    """Returns prediction uncertainty metrics, Shannon entropy distribution, and top ambiguous test samples.

    Args:
        job_id: Training job ID
        top_n: Number of most ambiguous samples to return (default: 10, between 1 and 100)

    Returns:
        {
            "summary": {
                "mean_entropy": float,
                "median_entropy": float,
                "std_entropy": float,
                "p90_entropy": float,
                "mean_margin_uncertainty": float,
                "mean_least_confidence": float,
            },
            "tiers": {
                "low": {"count": int, "percentage": float},
                "moderate": {"count": int, "percentage": float},
                "high": {"count": int, "percentage": float},
            },
            "histogram": [
                {"bin_start": float, "bin_end": float, "count": int, "frequency": float}, ...
            ],
            "top_ambiguous_samples": [
                {
                    "sample_index": int,
                    "true_class": str,
                    "predicted_class": str,
                    "predicted_probability": float,
                    "second_probability": float,
                    "entropy": float,
                    "margin_uncertainty": float,
                    "is_correct": bool,
                }, ...
            ],
            "n_samples": int,
            "num_classes": int,
            "class_names": [str, ...],
            "analysis_type": "classification",
            "cached": bool
        }
    """
    _verify_job_completed(job_id, db)

    analysis_type = get_analysis_type(job_id, db)
    if analysis_type == "regression":
        raise HTTPException(
            status_code=400,
            detail="Prediction uncertainty analysis is only available for classification models.",
        )
    if analysis_type == "image_classification":
        raise HTTPException(
            status_code=400,
            detail="Prediction uncertainty analysis is not available for image classification models.",
        )

    try:
        result, was_cached = await _service.compute_prediction_uncertainty_async(job_id, db)
    except DatasetChangedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (FileNotFoundError, OSError) as exc:
        logger.exception("Model artifact or dataset missing for job %s: %s", job_id, exc)
        raise HTTPException(status_code=404, detail="Model artifact or dataset not found") from exc
    except Exception as exc:
        logger.exception("Prediction uncertainty computation failed for job %s: %s", job_id, exc)
        raise HTTPException(status_code=500, detail="Prediction uncertainty computation failed") from exc

    response_data = {
        **result,
        "top_ambiguous_samples": result.get("top_ambiguous_samples", [])[:top_n],
        "cached": was_cached,
    }
    return JSONResponse(status_code=200, content=response_data)


@router.get("/{job_id}/feature-importance")
async def get_feature_importance(
    job_id: str,
    db: Session = Depends(get_db),
):
    """Returns permutation feature importance.

    Uses 202 polling pattern: first request starts background computation
    and returns 202. Subsequent requests return 202 while computing, and
    200 with data once complete.

    Args:
        job_id: Training job ID

    Returns:
        202: {"status": "computing"} — computation in progress
        200: {
            "features": [str, ...],
            "importances_mean": [float, ...],
            "importances_std": [float, ...],
            "n_samples_used": int,
            "n_repeats": int,
            "analysis_type": "feature_importance",
            "cached": bool
        }

    Status:
        - 200: Analysis available (from cache or computed)
        - 202: Analysis in progress (check back later)
        - 400: Job not completed
        - 404: Job not found
    """
    # Verify job exists and is completed
    _verify_job_completed(job_id, db)

    analysis_type = get_analysis_type(job_id, db)
    if analysis_type == "image_classification":
        raise HTTPException(
            status_code=400,
            detail="Feature importance not available for image classification models.",
        )

    # Feature importance is computed in a background task, so check the dataset
    # here: a 409 explains the problem, a failed background task only says "failed".
    status = _service.cache.get_cached(job_id, "feature_importance_status", db) or {}
    if not _service.cache.get_cached(job_id, "feature_importance", db) and status.get("status") != "computing":
        try:
            await asyncio.to_thread(_service.verify_job_dataset_unchanged, job_id, db)
        except DatasetChangedError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    try:
        result = await _service.compute_feature_importance_async(job_id, db)
    except RuntimeError as exc:
        logger.exception("Feature importance computation failed for job %s: %s", job_id, exc)
        raise HTTPException(status_code=500, detail="Feature importance computation failed") from exc

    if result is None:
        return JSONResponse(status_code=202, content={"status": "computing"})
    return JSONResponse(status_code=200, content={**result, "cached": True})


@router.get("/{job_id}/predictions")
async def get_predictions(
    job_id: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(25, ge=1, le=100),
    filter_param: str | None = Query(
        None, alias="filter", description="Filter: 'correct', 'incorrect', or null for all"
    ),
    db: Session = Depends(get_db),
):
    """Returns paginated predictions for the prediction explorer.

    Computes all predictions once and caches them. Subsequent calls serve
    from cache, avoiding redundant model.predict() calls.

    Args:
        job_id: Training job ID
        offset: Pagination offset (default: 0)
        limit: Number of predictions to return (default: 25, max: 100)
        filter: Filter by correctness:
            - "correct": only correct predictions
            - "incorrect": only incorrect predictions
            - null: all predictions

    Returns:
        {
            "total": 150,
            "offset": 0,
            "limit": 25,
            "predictions": [
                {
                    "index": 0,
                    "actual_class": 0,
                    "actual_class_name": "Setosa",
                    "predicted_class": 0,
                    "predicted_class_name": "Setosa",
                    "confidence": 0.97,
                    "probabilities": [0.97, 0.02, 0.01],
                    "features": {"sepal_length": 5.1, ...},
                    "is_correct": true
                },
                ...
            ]
        }

    Status:
        - 200: Predictions available
        - 400: Job not completed, invalid filter, or regression model
        - 404: Job not found
    """
    # Verify job exists and is completed
    _verify_job_completed(job_id, db)

    # Only available for classification models
    analysis_type = get_analysis_type(job_id, db)
    if analysis_type == "regression":
        raise HTTPException(
            status_code=400,
            detail="Prediction explorer not available for regression models.",
        )
    if analysis_type == "image_classification":
        raise HTTPException(
            status_code=400,
            detail="Prediction explorer not available for image classification models.",
        )

    # Validate filter parameter
    filter_correct: bool | None = None
    if filter_param == "correct":
        filter_correct = True
    elif filter_param == "incorrect":
        filter_correct = False
    elif filter_param is not None:
        raise HTTPException(
            status_code=400,
            detail="Invalid filter parameter. Must be 'correct', 'incorrect', or null.",
        )

    try:
        result = await _service.get_predictions_async(job_id, offset, limit, filter_correct, db)
    except DatasetChangedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (ValueError, FileNotFoundError, OSError) as exc:
        logger.exception("Predictions computation failed for job %s", job_id)
        raise HTTPException(status_code=500, detail=f"Predictions computation failed: {exc}") from exc

    return JSONResponse(status_code=200, content=result)


@router.get("/{job_id}/residuals")
async def get_residuals(
    job_id: str,
    db: Session = Depends(get_db),
):
    """Returns residual plot data for regression models.

    Args:
        job_id: Training job ID

    Returns:
        {
            "y_pred": [float, ...],
            "y_true": [float, ...],
            "residuals": [float, ...],
            "mae": float,
            "mse": float,
            "rmse": float,
            "r2": float | None,
            "analysis_type": "regression",
            "cached": bool
        }

    Status:
        - 200: Analysis available
        - 400: Job not completed or not a regression model
        - 404: Job not found
    """
    # Verify job exists and is completed
    _verify_job_completed(job_id, db)

    # Only available for regression models
    analysis_type = get_analysis_type(job_id, db)
    if analysis_type != "regression":
        raise HTTPException(
            status_code=400,
            detail="Residual plot only available for regression models. Use /confusion-matrix for classification.",
        )

    # Check if result was already cached
    cached = _service.cache.get_cached(job_id, "regression_analysis", db)
    if cached:
        return JSONResponse(status_code=200, content={**cached, "cached": True})

    # Compute and cache
    try:
        result = await _service.compute_regression_analysis_async(job_id, db)
    except DatasetChangedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (ValueError, FileNotFoundError, OSError) as exc:
        logger.exception("Regression analysis computation failed for job %s", job_id)
        raise HTTPException(status_code=500, detail=f"Analysis computation failed: {exc}") from exc

    return JSONResponse(status_code=200, content={**result, "cached": False})


@router.get("/{job_id}/export")
def export_analysis(
    job_id: str,
    format: Literal["json", "csv"] = Query("json"),
    db: Session = Depends(get_db),
):
    """Download available cached analysis results as JSON or flattened CSV.

    CSV uses ``analysis``, ``field``, ``type``, and ``value`` columns. Field
    paths use JSON Pointer escaping; the empty path identifies the root.
    Container rows declare object/array types, scalar values are JSON encoded,
    and empty containers carry their JSON value. Analysis is never recomputed.
    """
    job = _verify_job_completed(job_id, db)
    analysis_type = get_analysis_type(job_id, db)
    cache = job.analysis_cache or {}
    keys = _EXPORT_KEYS_BY_TYPE.get(analysis_type, ())
    results = {key: cache[key] for key in keys if key in cache and cache[key] is not None}
    if not results:
        raise HTTPException(status_code=409, detail="Analysis results are not available for export yet.")

    unavailable = [key for key in keys if key not in results]
    safe_job_id = re.sub(r"[^A-Za-z0-9_-]", "_", job_id)
    if format == "json":
        payload = {
            "job_id": job_id,
            "analysis_type": analysis_type,
            "results": _json_safe(results),
            "unavailable_results": unavailable,
        }
        return Response(
            content=json.dumps(payload, allow_nan=False),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="analysis-{safe_job_id}.json"'},
        )

    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(("analysis", "field", "type", "value"))
    for result_name, result in results.items():
        for field, node_type, value in _flatten_export_value(result):
            writer.writerow((result_name, field, node_type, value))
    return Response(
        content=output.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="analysis-{safe_job_id}.csv"'},
    )


@router.get("/{job_id}/fairness")
async def get_fairness_audit(
    job_id: str,
    sensitive_feature: str = Query(..., description="Column name of sensitive/protected attribute"),
    privileged_group: str | None = Query(None, description="Privileged group value (optional)"),
    positive_label: str | None = Query(None, description="Positive outcome class label (optional)"),
    db: Session = Depends(get_db),
):
    """Returns algorithmic fairness, disparate impact, and demographic parity diagnostics.

    Evaluates demographic parity difference, disparate impact ratio (80% rule),
    equal opportunity difference, and group-wise metrics across sensitive features.
    """
    _verify_job_completed(job_id, db)

    analysis_type = get_analysis_type(job_id, db)
    if analysis_type != "classification":
        raise HTTPException(
            status_code=400,
            detail="Fairness audit is currently supported for tabular classification models.",
        )

    import hashlib

    key_raw = f"{sensitive_feature}:{privileged_group or 'auto'}:{positive_label or 'default'}"
    key_hash = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:16]
    was_cached = _service.cache.get_cached(job_id, f"fairness_{key_hash}", db) is not None

    try:
        result = await _service.compute_fairness_audit_async(
            job_id, sensitive_feature, privileged_group, db, positive_label=positive_label
        )
    except DatasetChangedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Model file not found. Training may not be completed yet.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Fairness audit failed for job %s", job_id)
        raise HTTPException(status_code=500, detail="Fairness audit computation failed") from exc

    return JSONResponse(status_code=200, content={**result, "cached": was_cached})


@router.get("/{job_id}/layer-diagnostics")
async def get_layer_diagnostics(
    job_id: str,
    db: Session = Depends(get_db),
):
    """Returns layer-wise weight distribution, health status, and dead weight sparsity diagnostics."""
    _verify_job_completed(job_id, db)

    was_cached = _service.cache.get_cached(job_id, "layer_diagnostics", db) is not None
    try:
        result = await _service.compute_layer_diagnostics_async(job_id, db)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Model file not found. Training may not be completed yet.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Layer diagnostics failed for job %s", job_id)
        raise HTTPException(status_code=500, detail="Layer diagnostics computation failed") from exc

    return JSONResponse(status_code=200, content={**result, "cached": was_cached})
