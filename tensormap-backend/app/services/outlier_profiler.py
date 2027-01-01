"""Numeric Outlier and Anomaly Profiler for Tabular Datasets.

Computes per-column outlier diagnostics using Tukey IQR fences and Modified Z-score
(Median Absolute Deviation / MAD), reporting outlier counts, percentages, fence
bounds, skewness, and severity levels.
"""

import math
import uuid as uuid_pkg
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sqlmodel import Session, select

from app.config import get_settings
from app.models import DataFile
from app.shared.logging_config import get_logger
from app.utils.df_cache import read_csv_cached

logger = get_logger(__name__)

_MOD_Z_CONSTANT = 0.6745


def _response(status_code: int, success: bool, message: str, data: Any = None) -> tuple[dict[str, Any], int]:
    """Build a standard API response tuple."""
    return {"success": success, "message": message, "data": data}, status_code


def _severity_from_pct(pct: float) -> str:
    if pct <= 0.0:
        return "none"
    if pct < 2.0:
        return "low"
    if pct < 10.0:
        return "moderate"
    return "high"


def _profile_numeric_column(
    col_name: str,
    series: pd.Series,
    method: Literal["iqr", "mad", "both"],
    iqr_multiplier: float,
    z_threshold: float,
) -> dict[str, Any] | None:
    """Compute IQR and Modified Z-score outlier statistics for a numeric Series."""
    total_count = len(series)
    missing_count = int(series.isna().sum())
    numeric_vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    finite_vals = numeric_vals[np.isfinite(numeric_vals)]

    if len(finite_vals) == 0:
        return None

    # Compute the masks in scaled units when even the quartile range could overflow.
    # Keep counts usable and report null for bounds outside the JSON float range.
    peak = float(np.max(np.abs(finite_vals)))
    scale = peak if peak > 1e100 else 1.0
    if scale != 1.0:
        finite_vals = finite_vals / scale

    def original_units(value: float) -> float | None:
        result = value * scale
        if not np.isfinite(result):
            return None
        rounded = round(result, 4)
        # Keep significant digits for tiny-scale columns instead of
        # reporting zero quartiles and fences next to real counts.
        if rounded == 0.0 and result != 0.0:
            return float(f"{result:.6g}")
        return rounded

    n = len(finite_vals)
    q1 = float(np.percentile(finite_vals, 25))
    median = float(np.median(finite_vals))
    q3 = float(np.percentile(finite_vals, 75))
    iqr = q3 - q1

    lower_fence = q1 - iqr_multiplier * iqr
    upper_fence = q3 + iqr_multiplier * iqr
    iqr_mask = (finite_vals < lower_fence) | (finite_vals > upper_fence)
    iqr_count = int(np.sum(iqr_mask))

    abs_dev = np.abs(finite_vals - median)
    mad = float(np.median(abs_dev))
    if mad > 0.0:
        mod_z = _MOD_Z_CONSTANT * (finite_vals - median) / mad
        mad_mask = np.abs(mod_z) > z_threshold
    else:
        mad_mask = np.zeros(n, dtype=bool)
    mad_count = int(np.sum(mad_mask))

    if method == "iqr":
        combined_mask = iqr_mask
    elif method == "mad":
        combined_mask = mad_mask
    else:
        combined_mask = iqr_mask | mad_mask

    outlier_count = int(np.sum(combined_mask))
    outlier_pct = round(outlier_count / n * 100.0, 2)

    skew_val = float(pd.Series(finite_vals).skew()) if n >= 3 else 0.0
    if not np.isfinite(skew_val):
        skew_val = 0.0

    return {
        "column": col_name,
        "count": n,
        "missing_count": missing_count,
        "total_rows": total_count,
        "q1": original_units(q1),
        "median": original_units(median),
        "q3": original_units(q3),
        "iqr": original_units(iqr),
        "lower_fence": original_units(lower_fence),
        "upper_fence": original_units(upper_fence),
        "min": original_units(float(np.min(finite_vals))),
        "max": original_units(float(np.max(finite_vals))),
        "skewness": round(skew_val, 4),
        "iqr_outlier_count": iqr_count,
        "iqr_outlier_pct": round(iqr_count / n * 100.0, 2),
        "mad": original_units(mad),
        "mad_outlier_count": mad_count,
        "mad_outlier_pct": round(mad_count / n * 100.0, 2),
        "outlier_count": outlier_count,
        "outlier_pct": outlier_pct,
        "severity": _severity_from_pct(outlier_pct),
    }


def profile_dataset_outliers(
    db: Session,
    file_id: uuid_pkg.UUID,
    method: Literal["iqr", "mad", "both"] = "both",
    iqr_multiplier: float = 1.5,
    z_threshold: float = 3.5,
) -> tuple[dict[str, Any], int]:
    """Profile numeric outliers across all numeric columns of an uploaded CSV dataset."""
    if method not in ("iqr", "mad", "both"):
        return _response(400, False, "method must be one of 'iqr', 'mad', or 'both'.")
    if not math.isfinite(iqr_multiplier) or iqr_multiplier <= 0.0:
        return _response(400, False, "iqr_multiplier must be a finite number greater than 0.")
    if not math.isfinite(z_threshold) or z_threshold <= 0.0:
        return _response(400, False, "z_threshold must be a finite number greater than 0.")

    data_file = db.exec(select(DataFile).where(DataFile.id == file_id)).first()
    if data_file is None:
        return _response(404, False, "Dataset file was not found")

    if data_file.file_type != "csv":
        return _response(400, False, "Outlier profiling is only supported for tabular CSV datasets.")

    settings = get_settings()
    upload_folder = Path(settings.upload_folder).resolve()
    raw_csv_path = upload_folder / data_file.disk_name
    csv_path = raw_csv_path.resolve()
    if csv_path == upload_folder or not csv_path.is_relative_to(upload_folder) or raw_csv_path.is_symlink():
        return _response(400, False, "Invalid dataset file path.")
    if not csv_path.is_file():
        return _response(404, False, "Dataset file not found on disk.")

    try:
        frame = read_csv_cached(csv_path)
    except pd.errors.EmptyDataError:
        return _response(400, False, "Dataset contains no rows.")
    except (pd.errors.ParserError, OSError, UnicodeDecodeError, MemoryError, ValueError):
        logger.exception("Could not read CSV for outlier profiling (file_id=%s)", file_id)
        return _response(400, False, "Could not read dataset CSV file.")

    if len(frame.index) == 0:
        return _response(400, False, "Dataset contains no rows.")

    column_profiles: list[dict[str, Any]] = []
    for col in frame.columns:
        series = frame[col]
        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
            continue
        profile = _profile_numeric_column(str(col), series, method, iqr_multiplier, z_threshold)
        if profile is not None:
            column_profiles.append(profile)

    column_profiles.sort(key=lambda c: c["outlier_pct"], reverse=True)
    cols_with_outliers = sum(1 for c in column_profiles if c["outlier_count"] > 0)
    high_severity_cols = [c["column"] for c in column_profiles if c["severity"] == "high"]

    return _response(
        200,
        True,
        "Outlier profile generated successfully",
        {
            "file_id": str(data_file.id),
            "file_name": data_file.file_name,
            "method": method,
            "iqr_multiplier": iqr_multiplier,
            "z_threshold": z_threshold,
            "total_rows": len(frame.index),
            "numeric_columns_count": len(column_profiles),
            "columns_with_outliers": cols_with_outliers,
            "high_severity_columns": high_severity_cols,
            "columns": column_profiles,
        },
    )
