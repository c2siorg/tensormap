"""Unexpected failures must not leak raw exception text (paths, internals) to API clients."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob, TrainingStatus

SECRET = "/srv/tensormap/exports/secret-internal-path/model.keras"


@pytest.fixture
def completed_job_id(db_session):
    model = ModelBasic(model_name=f"leak_model_{uuid4().hex[:8]}", graph_ir={})
    db_session.add(model)
    db_session.commit()
    db_session.refresh(model)

    job = TrainingJob(
        id=str(uuid4()),
        model_id=model.id,
        status=TrainingStatus.COMPLETED,
        hyperparams={},
        started_at=datetime.now(UTC),
        completed_at=datetime.now(UTC),
    )
    db_session.add(job)
    db_session.commit()
    return job.id


ANALYSIS_ROUTES = [
    ("confusion-matrix", "compute_confusion_matrix_async", "classification", "Analysis computation failed"),
    ("roc-curve", "compute_roc_curve_async", "classification", "Analysis computation failed"),
    ("calibration-curve", "compute_calibration_curve_async", "classification", "Analysis computation failed"),
    ("predictions", "get_predictions_async", "classification", "Predictions computation failed"),
    ("residuals", "compute_regression_analysis_async", "regression", "Analysis computation failed"),
]


@pytest.mark.parametrize(("route", "method", "analysis_type", "message"), ANALYSIS_ROUTES)
@pytest.mark.parametrize("error", [OSError(SECRET), ValueError(SECRET)])
def test_analysis_500_hides_exception_text(client, completed_job_id, route, method, analysis_type, message, error):
    with (
        patch("app.routers.analysis.get_analysis_type", return_value=analysis_type),
        patch(f"app.routers.analysis._service.{method}", new=AsyncMock(side_effect=error)),
    ):
        response = client.get(f"/api/v1/model/analysis/{completed_job_id}/{route}")

    assert response.status_code == 500
    assert response.json()["detail"] == message
    assert SECRET not in response.text


@pytest.mark.parametrize(("route", "method", "analysis_type", "message"), ANALYSIS_ROUTES)
def test_analysis_missing_artifact_returns_generic_404(client, completed_job_id, route, method, analysis_type, message):
    """A missing model or dataset is a 404 with a fixed message, never the exception text."""
    with (
        patch("app.routers.analysis.get_analysis_type", return_value=analysis_type),
        patch(f"app.routers.analysis._service.{method}", new=AsyncMock(side_effect=FileNotFoundError(SECRET))),
    ):
        response = client.get(f"/api/v1/model/analysis/{completed_job_id}/{route}")

    assert response.status_code == 404
    assert response.json()["detail"] == "Model artifact or dataset not found"
    assert SECRET not in response.text


def test_export_500_hides_exception_text(client, completed_job_id):
    with patch("app.routers.export.export_keras", side_effect=RuntimeError(SECRET)):
        response = client.get(f"/api/v1/model/export/{completed_job_id}", params={"format": "keras"})

    assert response.status_code == 500
    assert response.json()["detail"] == "Export failed"
    assert SECRET not in response.text
