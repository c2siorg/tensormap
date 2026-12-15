"""Regression tests for non-finite regression residuals and JSON sanitization."""

import json

import numpy as np
from fastapi.responses import JSONResponse

from app.services.interpretability import _build_regression_analysis_payload, sanitize_regression_payload


def test_regression_payload_sanitizes_mixed_nan_and_inf_predictions():
    """Mixed NaN/Inf predictions produce JSON-valid None entries and finite-subset metrics."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0], dtype=float)
    y_pred = np.array([1.5, np.nan, np.inf, 3.5], dtype=float)

    payload = _build_regression_analysis_payload(y_true, y_pred)

    assert payload["residuals"] == [0.5, None, None, -0.5]
    assert payload["y_pred"] == [1.5, None, None, 3.5]
    assert payload["y_true"] == [1.0, 2.0, 3.0, 4.0]
    assert payload["mae"] == 0.5
    assert payload["mse"] == 0.25
    assert payload["rmse"] == 0.5
    assert payload["r2"] is not None

    # Must serialize cleanly via FastAPI's strict JSONResponse (allow_nan=False).
    resp = JSONResponse(status_code=200, content={**payload, "cached": False})
    parsed = json.loads(resp.body)
    assert parsed["residuals"] == [0.5, None, None, -0.5]


def test_regression_payload_handles_all_non_finite_predictions():
    """All-NaN/Inf predictions set all summary metrics to None and serialize cleanly."""
    y_true = np.array([1.0, 2.0], dtype=float)
    y_pred = np.array([np.nan, -np.inf], dtype=float)

    payload = _build_regression_analysis_payload(y_true, y_pred)

    assert payload["residuals"] == [None, None]
    assert payload["y_pred"] == [None, None]
    assert payload["mae"] is None
    assert payload["mse"] is None
    assert payload["rmse"] is None
    assert payload["r2"] is None

    resp = JSONResponse(status_code=200, content={**payload, "cached": False})
    assert json.loads(resp.body)["mae"] is None


def test_regression_payload_handles_mse_overflow_to_inf():
    """Extreme finite predictions whose squared error overflows float64 sanitize mse/rmse to None."""
    y_true = np.array([0.0, 1.0], dtype=float)
    y_pred = np.array([1e200, 1e200], dtype=float)

    payload = _build_regression_analysis_payload(y_true, y_pred)

    assert payload["mse"] is None
    assert payload["rmse"] is None
    resp = JSONResponse(status_code=200, content={**payload, "cached": False})
    assert json.loads(resp.body)["mse"] is None


def test_sanitize_regression_payload_cleans_legacy_cached_non_finite_values():
    """Legacy cached payloads containing NaN/Inf are sanitized before JSONResponse serialization."""
    stale_cached = {
        "residuals": [0.5, float("nan"), float("inf")],
        "y_pred": [1.5, float("nan"), float("-inf")],
        "y_true": [1.0, 2.0, 3.0],
        "mae": float("nan"),
        "mse": float("inf"),
        "rmse": float("inf"),
        "r2": float("nan"),
        "analysis_type": "regression",
    }

    cleaned = sanitize_regression_payload(stale_cached)
    resp = JSONResponse(status_code=200, content={**cleaned, "cached": True})
    parsed = json.loads(resp.body)
    assert parsed["residuals"] == [0.5, None, None]
    assert parsed["mae"] is None
    assert parsed["mse"] is None
    assert parsed["rmse"] is None
    assert parsed["r2"] is None
