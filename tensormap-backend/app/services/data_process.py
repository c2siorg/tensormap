import contextlib
import datetime
import io
import json
import math
import os
import re
import shutil
import uuid as uuid_pkg
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import func
from sqlmodel import Session, select

from app.config import get_settings
from app.models import DataFile, DataProcess, ModelBasic
from app.shared.csv_columns import read_csv_columns
from app.shared.logging_config import get_logger
from app.utils.df_cache import invalidate_csv_cache, read_csv_cached

logger = get_logger(__name__)


def _resp(status_code: int, success: bool, message: str, data: Any = None) -> tuple:
    """Build a standard API response tuple of (body_dict, status_code)."""
    return {"success": success, "message": message, "data": data}, status_code


def _paginated_resp(data: list, pagination: dict) -> tuple:
    """Build a standard API response tuple for paginated data."""
    body = {
        "success": True,
        "message": "Data sent successfully",
        "data": data,
        "pagination": pagination,
    }
    return body, 200


def _get_file_path(file: DataFile) -> str:
    """Resolve the on-disk path for a DataFile record, enforcing directory containment."""
    settings = get_settings()
    upload_folder = os.path.realpath(settings.upload_folder)
    file_path = os.path.realpath(os.path.join(upload_folder, file.disk_name))
    try:
        contained = os.path.commonpath([upload_folder, file_path]) == upload_folder and file_path != upload_folder
    except ValueError:
        contained = False
    if not contained:
        raise ValueError(f"Path traversal detected: {file.disk_name} resolves outside upload directory")
    return file_path


def _safe_float(v: Any) -> float | None:
    """Return float(v) if v is a finite number, else None.

    Coerces NaN, inf, and -inf to None so the response can be safely
    serialized to standard JSON (JSON null) without raising ValueError
    under allow_nan=False or FastAPI's JSONResponse.
    """
    if v is None:
        return None
    try:
        val = float(v)
        return val if math.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def _correlation_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation for numeric/bool columns, safe at extreme scales.

    Correlation is scale-invariant, but pandas squares the deviations:
    columns around 1e200 overflow to inf and columns around 1e-200
    underflow to 0, so every entry (including the diagonal) comes back
    NaN. Dividing each column by its largest absolute value first keeps
    the result identical for ordinary data and finite at extreme scales.
    Non-finite values are treated as missing, as in the other profilers.
    """
    scaled = frame.replace([np.inf, -np.inf], np.nan).astype(float)
    for col in scaled.columns:
        peak = scaled[col].abs().max(skipna=True)
        if pd.notna(peak) and peak > 0:
            scaled[col] = scaled[col] / peak
    return scaled.corr()


def _require_csv_file(file: DataFile, operation: str = "tabular data processing") -> tuple | None:
    """Validate that the file has a 'csv' file_type for tabular operations."""
    if file.file_type != "csv":
        return _resp(
            400,
            False,
            f"Only CSV files support {operation}, but file '{file.file_name}' has type '{file.file_type}'",
        )
    return None


def add_target_service(db: Session, file_id: uuid_pkg.UUID, target: str) -> tuple:
    """Create or update the target field assignment for a file.

    Upserts: if a DataProcess record already exists for this file_id the
    target column is updated; otherwise a new record is created.
    """
    try:
        file = db.exec(select(DataFile).where(DataFile.id == file_id)).first()
        if not file:
            return _resp(400, False, "File doesn't exist in DB")
        csv_err = _require_csv_file(file, "target field assignment")
        if csv_err:
            return csv_err
        if file.columns is not None and target not in file.columns:
            return _resp(
                400,
                False,
                f"Target column '{target}' not found in dataset columns",
            )

        existing = db.exec(select(DataProcess).where(DataProcess.file_id == file_id)).first()
        if existing:
            existing.target = target
        else:
            existing = DataProcess(file_id=file_id, target=target)
            db.add(existing)
        db.commit()
        logger.info("Target field '%s' added for file_id=%s", target, file_id)
        return _resp(201, True, "Target field added successfully")
    except Exception as e:
        logger.exception("Error storing record: %s", str(e))
        return _resp(500, False, f"Error storing record: {e}")


def get_all_targets_service(db: Session, offset: int = 0, limit: int = 50) -> tuple:
    """Return all target field assignments with pagination."""
    if offset < 0 or not (1 <= limit <= 200):
        return _resp(400, False, "Invalid pagination parameters: offset must be >= 0 and limit between 1 and 200")
    total = db.exec(select(func.count()).select_from(DataProcess)).one()

    stmt = (
        select(
            DataProcess.file_id,
            DataFile.file_name,
            DataFile.file_type,
            DataProcess.target,
        )
        .join(DataFile, DataFile.id == DataProcess.file_id)
        .offset(offset)
        .limit(limit)
    )
    rows = db.exec(stmt).all()
    data = [
        {
            "file_id": str(row.file_id),
            "file_name": row.file_name,
            "file_type": row.file_type,
            "target_field": row.target,
        }
        for row in rows
    ]
    body = {
        "success": True,
        "message": "Target fields of all files received successfully",
        "data": data,
    }
    body["pagination"] = {"total": total, "offset": offset, "limit": limit}
    return body, 200


def delete_one_target_by_id_service(db: Session, file_id: uuid_pkg.UUID) -> tuple:
    """Delete the target field record for a given file."""
    file = db.exec(select(DataFile).where(DataFile.id == file_id)).first()
    if not file:
        return _resp(400, False, "File doesn't exist in DB")

    target_record = db.exec(select(DataProcess).where(DataProcess.file_id == file_id)).first()
    if not target_record:
        return _resp(400, False, "Target field doesn't exist")

    db.delete(target_record)
    db.commit()
    logger.info("Target field deleted for file_id=%s", file_id)
    return _resp(200, True, "Target field deleted successfully")


def get_one_target_by_id_service(db: Session, file_id: uuid_pkg.UUID) -> tuple:
    """Retrieve the target field for a single file."""
    file = db.exec(select(DataFile).where(DataFile.id == file_id)).first()
    if not file:
        return _resp(400, False, "File doesn't exist in DB")

    target_record = db.exec(select(DataProcess).where(DataProcess.file_id == file_id)).first()
    if not target_record:
        return _resp(400, False, "Target field doesn't exist")

    data = {
        "file_name": file.file_name,
        "file_type": file.file_type,
        "target_field": target_record.target,
    }
    return _resp(200, True, "Target field received successfully", data)


def get_data_metrics(db: Session, file_id: uuid_pkg.UUID) -> tuple:
    """Compute descriptive statistics and correlation matrix for a CSV dataset."""
    file = db.exec(select(DataFile).where(DataFile.id == file_id)).first()
    if not file:
        return _resp(400, False, "File doesn't exist in DB")

    csv_err = _require_csv_file(file, "computing dataset metrics")
    if csv_err:
        return csv_err

    file_path = _get_file_path(file)
    try:
        df = read_csv_cached(file_path)
    except FileNotFoundError:
        return _resp(500, False, f"File not found: {file_path}")
    except pd.errors.ParserError as e:
        logger.exception("CSV parsing error: %s", str(e))
        return _resp(500, False, f"Error reading CSV: {e}")
    except Exception as e:
        logger.exception("Error reading file: %s", str(e))
        return _resp(500, False, f"Error reading CSV: {e}")

    def _clean_str_dict(df_in: pd.DataFrame) -> dict:
        def _clean_val(v: Any) -> str | None:
            if pd.isna(v):
                return None
            if isinstance(v, (float, np.floating)) and not math.isfinite(v):
                return None
            return str(v)

        return {col: {k: _clean_val(v) for k, v in row.items()} for col, row in df_in.to_dict().items()}

    metrics = {
        "data_types": df.dtypes.apply(str).to_dict(),
        "correlation_matrix": _clean_str_dict(_correlation_matrix(df.select_dtypes(include=["number", "bool"]))),
        "metric": _clean_str_dict(df.describe()),
    }
    return _resp(200, True, "Dataset metrics generated successfully", metrics)


def get_column_stats_service(db: Session, file_id: uuid_pkg.UUID) -> tuple:
    """Compute per-column descriptive statistics for a CSV dataset."""
    file = db.exec(select(DataFile).where(DataFile.id == file_id)).first()
    if not file:
        return _resp(400, False, "File doesn't exist in DB")

    csv_err = _require_csv_file(file, "computing column statistics")
    if csv_err:
        return csv_err

    file_path = _get_file_path(file)
    try:
        df = read_csv_cached(file_path)
    except FileNotFoundError:
        return _resp(500, False, f"File not found: {file_path}")
    except pd.errors.ParserError as e:
        logger.exception("CSV parsing error: %s", str(e))
        return _resp(500, False, f"Error reading CSV: {e}")
    except Exception as e:
        logger.exception("Error reading file: %s", str(e))
        return _resp(500, False, f"Error reading CSV: {e}")

    total_rows = len(df)
    total_cols = len(df.columns)

    numeric_cols = df.select_dtypes(include="number").columns
    columns = []
    for col in df.columns:
        is_numeric = col in numeric_cols
        null_count = int(df[col].isnull().sum())
        entry: dict = {
            "column": col,
            "dtype": str(df[col].dtype),
            "count": int(df[col].count()),
            "null_count": null_count,
            "mean": _safe_float(df[col].mean()) if is_numeric else None,
            "min": _safe_float(df[col].min()) if is_numeric else None,
            "max": _safe_float(df[col].max()) if is_numeric else None,
        }
        columns.append(entry)

    data = {"total_rows": total_rows, "total_cols": total_cols, "columns": columns}
    return _resp(200, True, "Column statistics generated successfully", data)


def get_feature_distribution_service(db: Session, file_id: uuid_pkg.UUID) -> tuple:
    """Compute distribution profiles, histograms, and outlier statistics for a CSV dataset."""
    file = db.exec(select(DataFile).where(DataFile.id == file_id)).first()
    if not file:
        return _resp(400, False, "File doesn't exist in DB")

    csv_err = _require_csv_file(file, "computing feature distributions")
    if csv_err:
        return csv_err

    file_path = _get_file_path(file)
    try:
        df = read_csv_cached(file_path)
    except FileNotFoundError:
        return _resp(500, False, f"File not found: {file_path}")
    except pd.errors.ParserError as e:
        logger.exception("CSV parsing error: %s", str(e))
        return _resp(500, False, f"Error reading CSV: {e}")
    except Exception as e:
        logger.exception("Error reading file: %s", str(e))
        return _resp(500, False, f"Error reading CSV: {e}")

    total_rows = len(df)
    total_cols = len(df.columns)

    def _safe_float(v: Any, ndigits: int = 4) -> float | None:
        """Return float(v) rounded if v is a finite number, else None.

        Values too small to survive decimal rounding keep significant
        digits instead of collapsing to 0.0, so tiny-scale columns do
        not report zero quartiles, bounds, and histogram edges.
        """
        if pd.isna(v) or not np.isfinite(v):
            return None
        value = float(v)
        rounded = round(value, ndigits)
        if rounded == 0.0 and value != 0.0:
            return float(f"{value:.6g}")
        return rounded

    numeric_cols = df.select_dtypes(include="number").columns
    columns = []

    for col in df.columns:
        is_numeric = col in numeric_cols
        series = df[col]
        null_count = int(series.isnull().sum())
        non_null_series = series.dropna()
        count = int(len(non_null_series))

        entry: dict[str, Any] = {
            "column": col,
            "dtype": str(series.dtype),
            "is_numeric": bool(is_numeric),
            "count": count,
            "null_count": null_count,
        }

        if is_numeric:
            finite_series = non_null_series[np.isfinite(non_null_series)]
            n_finite = len(finite_series)

            if n_finite > 0:
                mean_val = _safe_float(finite_series.mean())
                std_val = _safe_float(finite_series.std()) if n_finite > 1 else 0.0
                min_val = _safe_float(finite_series.min())
                max_val = _safe_float(finite_series.max())
                q25_raw = float(np.percentile(finite_series, 25))
                q75_raw = float(np.percentile(finite_series, 75))
                q25_val = _safe_float(q25_raw)
                median_val = _safe_float(np.percentile(finite_series, 50))
                q75_val = _safe_float(q75_raw)

                iqr_raw = q75_raw - q25_raw
                iqr_val = _safe_float(iqr_raw)
                skew_val = _safe_float(finite_series.skew()) if (n_finite > 2 and finite_series.std() > 0) else 0.0

                # Fences and the outlier count use unrounded quartiles;
                # rounded values would flag every row of a tiny-scale
                # column whose quartiles round to the same number.
                lower_raw = q25_raw - 1.5 * iqr_raw
                upper_raw = q75_raw + 1.5 * iqr_raw
                lower_bound = _safe_float(lower_raw)
                upper_bound = _safe_float(upper_raw)

                outliers = finite_series[(finite_series < lower_raw) | (finite_series > upper_raw)]
                outlier_count = int(len(outliers))

                outlier_pct = round((outlier_count / n_finite) * 100.0, 2)

                histogram = []
                if min_val is not None and max_val is not None:
                    if min_val == max_val:
                        histogram.append(
                            {
                                "bin_start": min_val,
                                "bin_end": max_val,
                                "bin_label": str(min_val),
                                "count": n_finite,
                            }
                        )
                    else:
                        num_bins = min(12, max(5, int(np.ceil(np.sqrt(n_finite)))))
                        values = finite_series.to_numpy(dtype=float)
                        # A range such as -1e308..1e308 overflows to inf, which
                        # makes np.histogram raise instead of binning. Bin in
                        # scaled units and scale the edges back.
                        scale = 1.0
                        if not math.isfinite(float(values.max()) - float(values.min())):
                            scale = float(np.max(np.abs(values)))
                        counts, bin_edges = np.histogram(values / scale, bins=num_bins)
                        bin_edges = bin_edges * scale
                        for i in range(len(counts)):
                            b_start = _safe_float(bin_edges[i])
                            b_end = _safe_float(bin_edges[i + 1])
                            histogram.append(
                                {
                                    "bin_start": b_start,
                                    "bin_end": b_end,
                                    "bin_label": f"{b_start} - {b_end}",
                                    "count": int(counts[i]),
                                }
                            )

                entry.update(
                    {
                        "mean": mean_val,
                        "std": std_val,
                        "min": min_val,
                        "max": max_val,
                        "q25": q25_val,
                        "median": median_val,
                        "q75": q75_val,
                        "iqr": iqr_val,
                        "skewness": skew_val,
                        "lower_bound": lower_bound,
                        "upper_bound": upper_bound,
                        "outlier_count": outlier_count,
                        "outlier_percentage": outlier_pct,
                        "histogram": histogram,
                    }
                )
            else:
                entry.update(
                    {
                        "mean": None,
                        "std": None,
                        "min": None,
                        "max": None,
                        "q25": None,
                        "median": None,
                        "q75": None,
                        "iqr": None,
                        "skewness": None,
                        "lower_bound": None,
                        "upper_bound": None,
                        "outlier_count": 0,
                        "outlier_percentage": 0.0,
                        "histogram": [],
                    }
                )
        else:
            unique_count = int(series.nunique())
            val_counts = non_null_series.astype(str).value_counts()
            top_categories = []
            for cat_name, c in val_counts.head(10).items():
                pct = round((int(c) / count) * 100.0, 2) if count > 0 else 0.0
                top_categories.append(
                    {
                        "category": str(cat_name),
                        "count": int(c),
                        "percentage": pct,
                    }
                )

            entry.update(
                {
                    "unique_count": unique_count,
                    "top_categories": top_categories,
                }
            )

        columns.append(entry)

    data = {
        "total_rows": total_rows,
        "total_cols": total_cols,
        "columns": columns,
    }
    return _resp(200, True, "Feature distributions generated successfully", data)


def get_correlation_matrix(db: Session, file_id: uuid_pkg.UUID) -> tuple:
    """Compute the pairwise correlation matrix for all numeric columns in a CSV.

    Returns a dict with:
    - ``columns``: ordered list of column names included in the matrix
    - ``matrix``: NxN list of floats (NaN serialised as ``null``)

    Non-numeric and constant columns (std == 0) are silently excluded so that
    the heatmap only shows meaningful relationships.
    """
    file = db.exec(select(DataFile).where(DataFile.id == file_id)).first()
    if not file:
        return _resp(400, False, "File doesn't exist in DB")

    csv_err = _require_csv_file(file, "computing correlation matrix")
    if csv_err:
        return csv_err

    file_path = _get_file_path(file)
    try:
        df = read_csv_cached(file_path)
    except FileNotFoundError:
        return _resp(500, False, f"File not found: {file_path}")
    except pd.errors.ParserError as e:
        logger.exception("CSV parsing error: %s", str(e))
        return _resp(500, False, f"Error reading CSV: {e}")
    except Exception as e:
        logger.exception("Error reading file: %s", str(e))
        return _resp(500, False, f"Error reading CSV: {e}")

    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        return _resp(200, True, "No numeric columns found", {"columns": [], "matrix": []})

    corr = _correlation_matrix(numeric_df)
    # Convert the DataFrame to a plain list-of-lists; NaN and non-finite values become None (JSON null)
    columns = corr.columns.tolist()
    matrix = [[round(val, 6) if (val := _safe_float(v)) is not None else None for v in row] for row in corr.to_numpy()]
    return _resp(
        200,
        True,
        "Correlation matrix computed successfully",
        {"columns": columns, "matrix": matrix},
    )


def _vif_empty_response(
    message: str,
    constant_columns: list[str] | None = None,
    total_features: int = 0,
    condition_index: float | None = None,
) -> tuple:
    """Build a uniform empty/early-return VIF diagnostic response."""
    summary: dict[str, Any] = {
        "overall_multicollinearity": "LOW",
        "total_features_evaluated": total_features,
        "high_vif_features": 0,
    }
    if condition_index is not None:
        summary["condition_index"] = condition_index
    return _resp(
        200,
        True,
        message,
        {
            "vif_scores": [],
            "constant_columns": constant_columns or [],
            "summary": summary,
        },
    )


def get_vif_metrics(db: Session, file_id: uuid_pkg.UUID) -> tuple:
    """Compute Variance Inflation Factor (VIF) and multicollinearity diagnostics for numeric features.

    Returns a dict with:
    - ``vif_scores``: List of per-feature diagnostics (feature, vif, tolerance, r_squared, severity, recommendation)
    - ``constant_columns``: Columns excluded due to zero variance
    - ``summary``: Overall multicollinearity health, feature counts by severity, and matrix condition index.
    """
    file = db.exec(select(DataFile).where(DataFile.id == file_id)).first()
    if not file:
        return _resp(400, False, "File doesn't exist in DB")

    csv_err = _require_csv_file(file, "computing VIF multicollinearity metrics")
    if csv_err:
        return csv_err

    file_path = _get_file_path(file)
    try:
        df = read_csv_cached(file_path)
    except FileNotFoundError:
        return _resp(500, False, f"File not found: {file_path}")
    except Exception as e:
        logger.exception("Error reading CSV for VIF: %s", str(e))
        return _resp(500, False, f"Error reading CSV: {e}")

    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        return _vif_empty_response("No numeric columns found")

    # Guard against excessively large CSVs (sample up to 10,000 rows for O(n*p^2) performance)
    if len(numeric_df) > 10000:
        numeric_df = numeric_df.sample(n=10000, random_state=42)

    # Replace +/- inf with NaN before imputing
    numeric_df = numeric_df.replace([np.inf, -np.inf], np.nan)
    has_missing_values = bool(numeric_df.isna().any().any())

    # VIF is scale-invariant, so divide each column by its largest absolute
    # value first. Without this, squared terms overflow to inf for columns
    # around 1e200 (non-collinear features then report perfect collinearity)
    # and underflow to 0 for columns around 1e-200 (varying features then
    # look constant). Scaling before imputation also keeps the column mean
    # finite for values near the float range limit.
    scales = numeric_df.abs().max()
    scales = scales.where((scales > 0) & np.isfinite(scales), 1.0)
    scaled_numeric = numeric_df / scales

    # Impute missing values with column mean rather than dropping rows across sparse NaNs
    clean_numeric = scaled_numeric.fillna(scaled_numeric.mean())
    clean_numeric = clean_numeric.dropna(axis=1, how="all")
    clean_numeric = clean_numeric.fillna(0.0)

    # Detect constant columns
    constant_cols = [c for c in clean_numeric.columns if clean_numeric[c].std() == 0 or clean_numeric[c].nunique() <= 1]
    valid_cols = [c for c in clean_numeric.columns if c not in constant_cols]

    if len(valid_cols) < 2:
        return _vif_empty_response(
            "At least 2 non-constant numeric features are required for VIF multicollinearity analysis",
            constant_columns=constant_cols,
            total_features=len(valid_cols),
            condition_index=1.0,
        )

    X = clean_numeric[valid_cols].to_numpy(dtype=float)
    # Centre each column and rescale by its largest centred value. VIF with
    # an intercept is unchanged by centring or per-column scaling, but a
    # large-offset column (e.g. timestamps around 1.7e9 varying by a few
    # units) otherwise keeps a tiny variance after the max-abs scaling
    # above and falls below the absolute ss_tot guard in the regression
    # loop, hiding perfect collinearity. After this, every non-constant
    # column has a centred value of magnitude 1, so ss_tot is at least 1.
    X = X - np.mean(X, axis=0)
    centred_scales = np.max(np.abs(X), axis=0)
    centred_scales = np.where((centred_scales > 0) & np.isfinite(centred_scales), centred_scales, 1.0)
    X = X / centred_scales
    n_samples, n_features = X.shape

    # Guard against design matrix rank deficiency when rows are fewer than or equal to features + 1
    if n_samples <= n_features + 1:
        msg = (
            f"Not enough rows ({n_samples}) to compute VIF for {n_features} features "
            f"(requires at least {n_features + 2} rows)"
        )
        return _vif_empty_response(
            msg,
            constant_columns=constant_cols,
            total_features=n_features,
            condition_index=1.0,
        )

    vif_results = []
    count_high = 0
    count_mod = 0
    count_low = 0

    for j, col_name in enumerate(valid_cols):
        y_col = X[:, j]
        other_indices = [i for i in range(n_features) if i != j]
        X_others = X[:, other_indices]

        # Add constant intercept for linear regression
        X_design = np.column_stack([np.ones(n_samples), X_others])

        try:
            beta, residuals, rank, s = np.linalg.lstsq(X_design, y_col, rcond=None)
            y_pred = X_design @ beta
            ss_tot = float(np.sum((y_col - np.mean(y_col)) ** 2))
            ss_res = float(np.sum((y_col - y_pred) ** 2))

            if ss_tot <= 1e-15:
                r_squared = 0.0
            else:
                rel_res = ss_res / ss_tot
                r_squared = max(0.0, min(1.0, 1.0 - rel_res))

            # Relative residual threshold to avoid false-flagging small-scale features
            is_perfect = (ss_tot > 1e-15 and ss_res <= 1e-10 * ss_tot) or math.isclose(r_squared, 1.0, abs_tol=1e-9)
            error_msg = None
            if is_perfect:
                vif = None
                vif_numeric = None
                severity = "PERFECT_COLLINEARITY"
                tolerance = 0.0
                r_squared = 1.0
            else:
                tolerance = max(0.0, 1.0 - r_squared)
                vif = 1.0 / tolerance if tolerance > 0 else None
                vif_numeric = float(vif) if vif is not None else None

                if vif is None or vif >= 10.0:
                    severity = "HIGH"
                elif vif >= 5.0:
                    severity = "MODERATE"
                else:
                    severity = "LOW"
        except Exception as e:
            logger.warning("VIF computation error for column %s: %s", col_name, e)
            vif = None
            vif_numeric = None
            tolerance = 0.0
            r_squared = None
            severity = "ERROR"
            error_msg = str(e)

        if severity == "ERROR":
            recommendation = "VIF computation failed due to numerical instability."
        elif severity in ("HIGH", "PERFECT_COLLINEARITY"):
            count_high += 1
            if severity == "PERFECT_COLLINEARITY":
                recommendation = (
                    "Perfect collinearity (exact linear dependency). Feature must be removed before modeling."
                )
            else:
                recommendation = (
                    "High collinearity detected. Consider dropping, combining, or applying L1/L2 regularization."
                )
        elif severity == "MODERATE":
            count_mod += 1
            recommendation = "Moderate collinearity. Monitor performance or feature importance variance."
        else:
            count_low += 1
            recommendation = "Healthy feature with low multicollinearity."

        vif_val = round(float(vif), 2) if (vif is not None and math.isfinite(float(vif))) else None
        vif_num = (
            round(float(vif_numeric), 2) if (vif_numeric is not None and math.isfinite(float(vif_numeric))) else None
        )
        tol_val = round(float(tolerance), 4) if (tolerance is not None and math.isfinite(float(tolerance))) else 0.0
        r2_val = round(float(r_squared), 4) if (r_squared is not None and math.isfinite(float(r_squared))) else None

        entry = {
            "feature": col_name,
            "vif": vif_val,
            "vif_numeric": vif_num,
            "tolerance": tol_val,
            "r_squared": r2_val,
            "severity": severity,
            "recommendation": recommendation,
        }
        if error_msg is not None:
            entry["error"] = error_msg
        vif_results.append(entry)

    # Sort descending by VIF score (perfect collinearity first, computation errors last)
    vif_results.sort(
        key=lambda item: (
            item["severity"] == "ERROR",
            -(item["vif_numeric"] if item["vif_numeric"] is not None else float("inf")),
        )
    )

    # Compute condition index of centered & standardized feature matrix
    try:
        X_centered = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-12)
        singular_values = np.linalg.svd(X_centered, compute_uv=False)
        max_sv = float(np.max(singular_values))
        min_sv = float(np.min(singular_values))
        condition_index = float(max_sv / min_sv) if min_sv > 1e-12 else 999.0
    except Exception:
        condition_index = 1.0

    if count_high > 0 or condition_index >= 30.0:
        overall_severity = "HIGH"
    elif count_mod > 0 or condition_index >= 15.0:
        overall_severity = "MODERATE"
    else:
        overall_severity = "LOW"

    return _resp(
        200,
        True,
        "Variance Inflation Factor (VIF) computed successfully",
        {
            "vif_scores": vif_results,
            "constant_columns": constant_cols,
            "summary": {
                "overall_multicollinearity": overall_severity,
                "condition_index": round(float(condition_index), 2),
                "total_features_evaluated": len(valid_cols),
                "high_vif_features": count_high,
                "moderate_vif_features": count_mod,
                "low_vif_features": count_low,
                "imputation_applied": has_missing_values,
                "imputation_method": "mean" if has_missing_values else None,
            },
        },
    )


def get_file_data(db: Session, file_id: uuid_pkg.UUID, page: int = 1, page_size: int = 50) -> tuple:
    """Read and return the paginated contents of a CSV file as JSON."""
    file = db.exec(select(DataFile).where(DataFile.id == file_id)).first()
    if not file:
        return _resp(400, False, "Unable to open file")

    csv_err = _require_csv_file(file, "tabular data preview")
    if csv_err:
        return csv_err

    file_path = _get_file_path(file)

    total_rows = 0
    df_page = None
    try:
        # pandas chunks are record-aware, including quoted fields with embedded newlines.
        for chunk_number, chunk in enumerate(pd.read_csv(file_path, chunksize=page_size)):
            total_rows += len(chunk)
            if chunk_number == page - 1:
                df_page = chunk
    except FileNotFoundError:
        return _resp(500, False, f"File not found: {file_path}")
    except pd.errors.EmptyDataError:
        # An empty file has no header or data rows; preserve the empty-preview response.
        return _paginated_resp([], {"page": page, "page_size": page_size, "total_rows": 0, "total_pages": 0})
    except pd.errors.ParserError as e:
        logger.exception("CSV parsing error: %s", str(e))
        return _resp(500, False, f"Error reading CSV: {e}")
    except Exception as e:
        logger.exception("Error reading file: %s", str(e))
        return _resp(500, False, f"Error reading CSV: {e}")

    total_pages = (total_rows + page_size - 1) // page_size if page_size > 0 else 0

    if total_rows > 0 and page > total_pages:
        return _resp(400, False, f"Page {page} exceeds total pages ({total_pages})")

    if total_rows == 0:
        return _paginated_resp([], {"page": page, "page_size": page_size, "total_rows": 0, "total_pages": 0})

    if df_page is None:
        return _resp(500, False, f"Error reading CSV: Page {page} could not be loaded")

    # For empty or any dataframe slice, to_dict will convert to list of plain dict elements avoiding json strings
    json_str = df_page.to_json(orient="records")
    data_list = json.loads(json_str)

    return _paginated_resp(
        data_list, {"page": page, "page_size": page_size, "total_rows": total_rows, "total_pages": total_pages}
    )


def _one_hot_encode(df: pd.DataFrame, col: str, _params: dict | None) -> pd.DataFrame:
    # get_dummies produces no dummy columns for an all-missing column, so the
    # column would silently disappear from the saved dataset. Reject it so the
    # user fills or drops the column first.
    if df[col].isnull().all():
        raise ValueError(
            f"One Hot Encoding: Column '{col}' contains only missing values and has no categories to encode. "
            "Fill or drop the column before one-hot encoding it."
        )
    # get_dummies keeps an existing column with the same name as a new dummy
    # column, so the saved CSV would get duplicate headers. Reject it instead.
    dummy_cols = pd.get_dummies(df[col], prefix=col).columns
    collisions = [c for c in dummy_cols if c in df.columns and c != col]
    if collisions:
        raise ValueError(
            f"One Hot Encoding: column '{col}' produces column(s) {collisions} that already exist. "
            "Rename or drop the existing column(s) first."
        )
    return pd.get_dummies(df, columns=[col], dtype=int)


def _categorical_to_numerical(df: pd.DataFrame, col: str, _params: dict | None) -> pd.DataFrame:
    # Guard against NaN values: pd.Categorical.codes encodes NaN as -1, which
    # would silently inject an invalid category code and corrupt any model
    # trained on it.  Reject the request so the user fills missing values first.
    nan_count = int(df[col].isnull().sum())
    if nan_count:
        raise ValueError(
            f"Categorical to Numerical: column '{col}' contains {nan_count} missing value(s). "
            "Fill or drop missing values before converting to numerical codes."
        )
    # Preserve integer dtype so downstream consumers see a proper int column.
    df[col] = pd.Categorical(df[col]).codes
    return df


def _drop_column(df: pd.DataFrame, col: str, _params: dict | None) -> pd.DataFrame:
    df = df.drop(columns=[col])
    if df.columns.empty:
        raise ValueError(f"Drop Column: Dropping column '{col}' leaves the dataset with no columns.")
    return df


def _require_numeric_column(series: pd.Series, col: str, operation: str) -> None:
    """Validate that a column is numeric (excluding bool)."""
    # pandas treats bool as numeric in is_numeric_dtype(), which breaks quantile/arithmetic ops.
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        raise ValueError(
            f"{operation}: Column '{col}' is not numeric (dtype '{series.dtype}'). Convert it to a numeric type first."
        )


def _require_finite_values(series: pd.Series, col: str, operation: str) -> None:
    """Reject +inf/-inf before statistics-based transforms.

    min/max, mean/std and quantiles all become non-finite when the column
    holds inf/-inf, so scaling silently collapses finite rows and clipping
    either shifts values or does nothing. NaN stays allowed: pandas ignores
    it in those statistics.
    """
    non_finite = int(np.isinf(series.to_numpy(dtype="float64", na_value=np.nan)).sum())
    if non_finite:
        raise ValueError(
            f"{operation}: Column '{col}' contains {non_finite} non-finite value(s) (inf or -inf). "
            "Replace or drop them before applying this transformation."
        )


def _parse_finite_float(params: dict, key: str, default: float, operation: str) -> float:
    """Parse a numeric parameter and ensure it is a finite float."""
    raw = params.get(key, default)
    if isinstance(raw, (bool, np.bool_)):
        raise ValueError(f"{operation}: Parameter '{key}' must be a number, got {raw!r}.")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{operation}: Parameter '{key}' must be a number, got {raw!r}.") from exc
    if not math.isfinite(value):
        raise ValueError(f"{operation}: Parameter '{key}' must be a finite number, got {raw!r}.")
    return value


def _min_max_normalize(df: pd.DataFrame, col: str, _params: dict | None) -> pd.DataFrame:
    _require_numeric_column(df[col], col, "Min-Max Normalization")
    _require_finite_values(df[col], col, "Min-Max Normalization")
    col_min = df[col].min()
    col_max = df[col].max()
    # Work in float64: int64 subtraction wraps around near the dtype limits.
    col_min, col_max = float(col_min), float(col_max)
    if math.isinf(col_max - col_min):
        raise ValueError(
            f"Min-Max Normalization: Column '{col}' has a range (max - min) too large to compute. "
            "Rescale or clip the values first."
        )
    if pd.isna(col_min) or pd.isna(col_max):
        raise ValueError(f"Cannot normalize column '{col}' because it contains only missing values.")
    # atol=0: the default absolute tolerance (1e-8) would flatten small-scale columns to 0.
    # A scalar 0.0 would also fill missing cells; keep them missing.
    df[col] = (
        np.where(df[col].isna(), np.nan, 0.0)
        if np.isclose(col_min, col_max, rtol=1e-12, atol=0.0)
        else (df[col] - col_min) / (col_max - col_min)
    )
    return df


def _zscore_standardize(df: pd.DataFrame, col: str, _params: dict | None) -> pd.DataFrame:
    _require_numeric_column(df[col], col, "Z-score Standardization")
    _require_finite_values(df[col], col, "Z-score Standardization")
    mean = df[col].mean()
    std = df[col].std()
    if np.isinf(mean) or np.isinf(std):
        raise ValueError(
            f"Z-score Standardization: Column '{col}' has values too large to compute the mean and "
            "standard deviation. Rescale or clip the values first."
        )
    if pd.isna(mean) or pd.isna(std):
        raise ValueError(f"Cannot standardize column '{col}' because it contains only missing values.")
    # A scalar 0.0 would also fill missing cells; keep them missing.
    df[col] = np.where(df[col].isna(), np.nan, 0.0) if std <= 1e-12 * abs(mean) else (df[col] - mean) / std
    return df


def _reject_infinite_values(s: pd.Series, col: str, op_name: str) -> None:
    """Reject columns containing +inf or -inf before applying non-finite-preserving math."""
    inf_count = int(np.isinf(s).sum())
    if inf_count:
        raise ValueError(f"{op_name}: {inf_count} infinite (inf/-inf) value(s) in column '{col}'.")


def _log_transform(df: pd.DataFrame, col: str, _params: dict | None) -> pd.DataFrame:
    _require_numeric_column(df[col], col, "Log Transform")
    s = df[col]
    _reject_infinite_values(s, col, "Log Transform")
    # log(1+x) is non-finite for x <= -1: at x == -1 it evaluates to -inf
    # (log 0), so reject those values instead of silently corrupting the CSV.
    invalid = int((s <= -1).sum())
    if invalid:
        raise ValueError(
            f"Log Transform: {invalid} value(s) at or below -1 in column '{col}'. "
            "log(1+x) requires every value to be greater than -1."
        )
    df[col] = np.log1p(s)
    return df


def _sqrt_transform(df: pd.DataFrame, col: str, _params: dict | None) -> pd.DataFrame:
    _require_numeric_column(df[col], col, "Square Root Transform")
    s = df[col]
    _reject_infinite_values(s, col, "Square Root Transform")
    invalid = int((s < 0).sum())
    if invalid:
        raise ValueError(
            f"Square Root Transform: {invalid} negative value(s) in column '{col}'. "
            "Square root requires non-negative values (x >= 0)."
        )
    df[col] = np.sqrt(s)
    return df


def _clip_outliers(df: pd.DataFrame, col: str, params: dict | None) -> pd.DataFrame:
    _require_numeric_column(df[col], col, "Clip Outliers")
    _require_finite_values(df[col], col, "Clip Outliers")
    params = params or {}
    method = params.get("method", "iqr")

    if method == "iqr":
        factor = _parse_finite_float(params, "factor", 1.5, "Clip Outliers")
        if factor < 0:
            raise ValueError("Clip Outliers: Parameter 'factor' must be >= 0.")
        q25 = df[col].quantile(0.25)
        q75 = df[col].quantile(0.75)
        iqr = q75 - q25
        lower = q25 - factor * iqr
        upper = q75 + factor * iqr
    elif method == "zscore":
        threshold = _parse_finite_float(params, "threshold", 3.0, "Clip Outliers")
        if threshold <= 0:
            raise ValueError("Clip Outliers: Parameter 'threshold' must be > 0.")
        mean = df[col].mean()
        std = df[col].std()
        if std <= 1e-12 * abs(mean):
            return df
        lower = mean - threshold * std
        upper = mean + threshold * std
    elif method == "percentile":
        lower_pct = _parse_finite_float(params, "lower_percentile", 1.0, "Clip Outliers")
        upper_pct = _parse_finite_float(params, "upper_percentile", 99.0, "Clip Outliers")
        if not (0.0 <= lower_pct < upper_pct <= 100.0):
            raise ValueError("Clip Outliers: Percentiles must satisfy 0 <= lower_percentile < upper_percentile <= 100.")
        lower = df[col].quantile(lower_pct / 100.0)
        upper = df[col].quantile(upper_pct / 100.0)
    else:
        raise ValueError(f"Clip Outliers: Unknown method '{method}'. Valid: 'iqr', 'zscore', 'percentile'")

    df[col] = df[col].clip(lower=lower, upper=upper)
    return df


def _drop_missing_rows(df: pd.DataFrame, col: str, _params: dict | None) -> pd.DataFrame:
    df = df.dropna(subset=[col]).reset_index(drop=True)
    if df.empty:
        raise ValueError(
            f"Drop Missing Rows: Dropping rows with missing values in column '{col}' removed all rows from the dataset."
        )
    return df


def _fill_missing(df: pd.DataFrame, col: str, params: dict | None) -> pd.DataFrame:
    strategy = (params or {}).get("strategy")
    if strategy is not None and not isinstance(strategy, str):
        raise ValueError(f"Unknown fill strategy '{strategy}'. Valid: 'auto', 'mean', 'median', 'mode', 'constant'")
    # bool counts as numeric in pandas, but mean/median on it is meaningless, so auto picks mode.
    is_numeric = pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col])
    if not strategy or strategy == "auto":
        strategy = "mean" if is_numeric else "mode"

    if strategy in {"mean", "median"}:
        _require_numeric_column(df[col], col, f"Fill Missing Values (strategy='{strategy}')")
        _require_finite_values(df[col], col, f"Fill Missing Values (strategy='{strategy}')")
        # The mean/median of an all-missing column is NaN, so fillna would
        # silently leave every value missing while reporting success.
        if df[col].isnull().all():
            raise ValueError(
                f"Fill Missing Values: Column '{col}' contains only missing values and has no {strategy} to impute."
            )
    if strategy == "median":
        df[col] = df[col].fillna(df[col].median())
    elif strategy == "mode":
        mode_vals = df[col].mode()
        if mode_vals.empty:
            raise ValueError(
                f"Fill Missing Values: Column '{col}' contains only missing values and has no mode to impute."
            )
        df[col] = df[col].fillna(mode_vals[0])
    elif strategy == "mean":
        df[col] = df[col].fillna(df[col].mean())
    elif strategy == "constant":
        fill_val = (params or {}).get("fill_value")
        if fill_val is None:
            fill_val = 0 if is_numeric else "missing"
        elif is_numeric:
            if isinstance(fill_val, bool):
                raise ValueError(
                    f"Fill Missing Values: Constant fill_value '{fill_val}' is not valid for numeric column '{col}'."
                )
            if not isinstance(fill_val, (int, float, np.number)):
                try:
                    fill_val = int(fill_val) if pd.api.types.is_integer_dtype(df[col]) else float(fill_val)
                except (ValueError, TypeError) as err:
                    raise ValueError(
                        f"Fill Missing Values: Constant fill_value '{fill_val}' "
                        f"is not valid for numeric column '{col}'."
                    ) from err
            try:
                finite = math.isfinite(fill_val)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(
                    f"Fill Missing Values: Constant fill_value for numeric column '{col}' must be a finite number."
                )
        else:
            # read_csv parses strings like "NA", "null" and "" as missing, so the
            # filled cells come back as missing when the saved CSV is reloaded.
            saved = pd.DataFrame({"value": [fill_val]}).to_csv(index=False)
            if pd.read_csv(io.StringIO(saved))["value"].isna().all():
                raise ValueError(
                    f"Fill Missing Values: Constant fill_value '{fill_val}' is read back as a missing value. "
                    f"Use a different value for column '{col}'."
                )
        df[col] = df[col].fillna(fill_val)
    else:
        raise ValueError(f"Unknown fill strategy '{strategy}'. Valid: 'auto', 'mean', 'median', 'mode', 'constant'")
    return df


_SENTENCE_START_RE = re.compile(r"(^\s*|[.!?]\s+)([^\W\d_])")
_TITLE_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")


def _to_title_case(value: str) -> str:
    """Convert text to title case on word boundaries without mis-capitalizing contractions."""
    return _TITLE_WORD_RE.sub(lambda m: m.group(0)[0].upper() + m.group(0)[1:].lower(), value)


def _to_sentence_case(value: str) -> str:
    """Convert text to sentence case, capitalizing the first letter of each sentence."""
    return _SENTENCE_START_RE.sub(lambda m: m.group(1) + m.group(2).upper(), value.lower())


_CASE_CONVERTERS: dict[str, Callable[[str], str]] = {
    "lower": str.lower,
    "upper": str.upper,
    "title": _to_title_case,
    "sentence": _to_sentence_case,
}


def _standardize_text_case(df: pd.DataFrame, col: str, params: dict | None) -> pd.DataFrame:
    """Standardize string casing in a text column while preserving missing values."""
    params = params or {}
    case_mode = params.get("case", "lower")
    if case_mode is None:
        case_mode = "lower"
    if not isinstance(case_mode, str) or case_mode not in _CASE_CONVERTERS:
        raise ValueError(
            f"Standardize Text Case: Unknown case '{case_mode}'. Valid: 'lower', 'upper', 'title', 'sentence'"
        )

    series = df[col]
    if (
        pd.api.types.is_bool_dtype(series)
        or pd.api.types.is_integer_dtype(series)
        or pd.api.types.is_datetime64_any_dtype(series)
        or pd.api.types.is_timedelta64_dtype(series)
    ):
        raise ValueError(f"Standardize Text Case: Column '{col}' is not a text column (dtype '{series.dtype}').")

    non_null = series.dropna()
    if non_null.empty:
        return df

    if pd.api.types.is_float_dtype(series) or not all(isinstance(v, str) for v in non_null):
        raise ValueError(f"Standardize Text Case: Column '{col}' is not a text column (dtype '{series.dtype}').")

    converter = _CASE_CONVERTERS[case_mode]
    source = series.astype(object) if isinstance(series.dtype, pd.CategoricalDtype) else series
    df[col] = source.map(lambda x: converter(x) if isinstance(x, str) else x)
    return df


_TIME_SUFFIX = (
    r"(?:[ T]\d{1,2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?"
    r"(?:\s*(?:[AaPp][Mm]))?"
    r"(?:\s*(?:[Zz]|[+-]\d{2}:?\d{2}))?)?"
)
_MONTH_NAME_TOKEN = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
)
_YEAR_FIRST_DATE_RE = re.compile(rf"\d{{4}}([./-])\d{{1,2}}\1\d{{1,2}}{_TIME_SUFFIX}")
_NUMERIC_DM_Y_RE = re.compile(rf"(\d{{1,2}})([./-])(\d{{1,2}})\2(\d{{4}}|\d{{2}}){_TIME_SUFFIX}")
_NAMED_MONTH_DATE_RE = re.compile(
    rf"(?:"
    rf"\d{{1,2}}(?:st|nd|rd|th)?(?:\s+|[./-]){_MONTH_NAME_TOKEN}(?:,?\s+|[./-])(?:\d{{4}}|\d{{2}})"
    rf"|{_MONTH_NAME_TOKEN}(?:\s+|[./-])\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+|[./-])(?:\d{{4}}|\d{{2}})"
    rf"|\d{{4}}(?:\s+|[./-]){_MONTH_NAME_TOKEN}(?:\s+|[./-])\d{{1,2}}(?:st|nd|rd|th)?"
    rf"){_TIME_SUFFIX}",
    re.IGNORECASE,
)

_DATE_OUTPUT_PATTERNS: dict[str, str] = {
    "ISO": "%Y-%m-%d",
    "YYYY-MM-DD": "%Y-%m-%d",
    "DD-MM-YYYY": "%d-%m-%Y",
    "DMY": "%d-%m-%Y",
    "MM-DD-YYYY": "%m-%d-%Y",
    "MDY": "%m-%d-%Y",
}

_DATE_INPUT_ORDERS: dict[str, bool | None] = {
    "AUTO": None,
    "DMY": True,
    "DD-MM-YYYY": True,
    "DAYFIRST": True,
    "DAY-FIRST": True,
    "DAY_FIRST": True,
    "MDY": False,
    "MM-DD-YYYY": False,
    "MONTHFIRST": False,
    "MONTH-FIRST": False,
    "MONTH_FIRST": False,
}


def _is_valid_ymd(year_str: str, month: int, day: int) -> bool:
    """Return True when (year_str, month, day) forms a valid calendar date."""
    year = int(year_str)
    if len(year_str) == 2:
        year += 2000 if year <= 68 else 1900
    try:
        datetime.date(year, month, day)
        return True
    except ValueError:
        return False


def _is_year_first_date(value: Any) -> bool:
    """Return True when a date string starts with a 4-digit year (always YYYY-MM-DD)."""
    return isinstance(value, str) and _YEAR_FIRST_DATE_RE.fullmatch(value.strip()) is not None


def _is_full_date_string(value: Any) -> bool:
    """Return True only when value matches an accepted full-date pattern (year, month, and day)."""
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    if not stripped:
        return False
    return bool(
        _YEAR_FIRST_DATE_RE.fullmatch(stripped)
        or _NUMERIC_DM_Y_RE.fullmatch(stripped)
        or _NAMED_MONTH_DATE_RE.fullmatch(stripped)
    )


def _parse_explicit_dayfirst(params: dict) -> bool | None:
    """Validate optional 'input_order' and 'dayfirst' parameters into True, False, or None (auto)."""
    raw_order = params.get("input_order")
    order_dayfirst: bool | None = None
    if raw_order is not None:
        if not isinstance(raw_order, str) or raw_order.strip().upper() not in _DATE_INPUT_ORDERS:
            raise ValueError(f"Standardize Dates: Unknown input_order '{raw_order}'. Valid: 'auto', 'DMY', 'MDY'")
        order_dayfirst = _DATE_INPUT_ORDERS[raw_order.strip().upper()]

    raw_dayfirst = params.get("dayfirst")
    if raw_dayfirst is not None and not isinstance(raw_dayfirst, bool):
        raise ValueError(f"Standardize Dates: Invalid dayfirst '{raw_dayfirst}'. Expected True or False.")

    if order_dayfirst is not None and raw_dayfirst is not None and order_dayfirst != raw_dayfirst:
        raise ValueError("Standardize Dates: Conflicting 'input_order' and 'dayfirst' parameters.")

    return raw_dayfirst if raw_dayfirst is not None else order_dayfirst


def _resolve_dayfirst(values: pd.Series, col: str, explicit_dayfirst: bool | None) -> bool:
    """Resolve day-first vs month-first convention, rejecting mixed or unresolved ambiguous columns."""
    has_day_first = has_month_first = False
    ambiguous_example: str | None = None

    for value in values:
        stripped = value.strip()
        match = _NUMERIC_DM_Y_RE.fullmatch(stripped)
        if not match:
            continue
        first, second, year_str = int(match.group(1)), int(match.group(3)), match.group(4)
        valid_dmy = _is_valid_ymd(year_str, month=second, day=first)
        valid_mdy = _is_valid_ymd(year_str, month=first, day=second)
        if valid_dmy and not valid_mdy:
            has_day_first = True
        elif valid_mdy and not valid_dmy:
            has_month_first = True
        elif valid_dmy and valid_mdy and first != second and ambiguous_example is None:
            ambiguous_example = stripped

    if has_day_first and has_month_first:
        raise ValueError(
            f"Standardize Dates: Column '{col}' mixes day-first (DD/MM) and month-first (MM/DD) date conventions."
        )

    if explicit_dayfirst is not None:
        if explicit_dayfirst and has_month_first:
            raise ValueError(
                f"Standardize Dates: Column '{col}' contains month-first (MM/DD) dates "
                f"that conflict with day-first input order."
            )
        if not explicit_dayfirst and has_day_first:
            raise ValueError(
                f"Standardize Dates: Column '{col}' contains day-first (DD/MM) dates "
                f"that conflict with month-first input order."
            )
        return explicit_dayfirst

    if has_day_first:
        return True
    if has_month_first:
        return False
    if ambiguous_example is not None:
        raise ValueError(
            f"Standardize Dates: Column '{col}' contains ambiguous day/month dates "
            f"(e.g. '{ambiguous_example}') with no disambiguating rows; "
            f"specify 'input_order' ('DMY' or 'MDY') or 'dayfirst' (True or False)."
        )
    return False


def _parse_datetime_column(
    series: pd.Series,
    col: str,
    *,
    explicit_dayfirst: bool | None = None,
) -> pd.Series:
    """Parse accepted full-date strings in a column under a single day/month convention."""
    non_null = series.dropna()
    dayfirst = _resolve_dayfirst(non_null, col, explicit_dayfirst)

    normalized = series.map(lambda v: v.strip() if isinstance(v, str) else v)
    candidates = normalized.where(normalized.map(_is_full_date_string), other=None)
    if candidates.isna().all():
        return pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")

    try:
        converted = pd.to_datetime(candidates, format="mixed", dayfirst=dayfirst, errors="coerce")
        if dayfirst:
            year_first = candidates.map(_is_year_first_date)
            if year_first.any():
                year_first_parsed = pd.to_datetime(
                    candidates[year_first], format="mixed", dayfirst=False, errors="coerce"
                )
                converted = converted.where(~year_first, year_first_parsed)
        return converted
    except ValueError:
        # Mixed UTC offsets ('Z' alongside '+05:30') make pandas raise even with
        # errors="coerce". Parse individually and drop tzinfo so each timestamp keeps
        # its local calendar date rather than shifting across midnight when normalized to UTC.
        def _parse_single(value: Any) -> Any:
            if not isinstance(value, str):
                return pd.NaT
            try:
                ts = pd.to_datetime(value, dayfirst=dayfirst and not _is_year_first_date(value))
                return ts.tz_localize(None) if ts.tzinfo is not None else ts
            except (ValueError, TypeError):
                return pd.NaT

        return pd.Series([_parse_single(v) for v in candidates], index=series.index, dtype="datetime64[ns]")


def _standardize_dates(df: pd.DataFrame, col: str, params: dict | None) -> pd.DataFrame:
    """Rewrite a date column into a uniform output format while preserving nulls and unparseable tokens."""
    params = params or {}
    raw_format = params.get("output_format", "ISO")
    if raw_format is None:
        raw_format = "ISO"
    pattern = _DATE_OUTPUT_PATTERNS.get(raw_format.strip().upper()) if isinstance(raw_format, str) else None
    if pattern is None:
        raise ValueError(
            f"Standardize Dates: Unknown output_format '{raw_format}'. Valid: 'ISO', 'DD-MM-YYYY', 'MM-DD-YYYY'"
        )
    explicit_dayfirst = _parse_explicit_dayfirst(params)

    series = df[col]
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        df[col] = series.dt.strftime(pattern)
        return df

    if (
        pd.api.types.is_bool_dtype(series)
        or pd.api.types.is_integer_dtype(series)
        or pd.api.types.is_timedelta64_dtype(series)
    ):
        raise ValueError(f"Standardize Dates: Column '{col}' is not a date or text column (dtype '{series.dtype}').")

    non_null = series.dropna()
    if non_null.empty:
        return df

    if pd.api.types.is_float_dtype(series) or not all(isinstance(v, str) for v in non_null):
        raise ValueError(f"Standardize Dates: Column '{col}' is not a date or text column (found non-string values).")

    parsed = _parse_datetime_column(series, col, explicit_dayfirst=explicit_dayfirst)
    formatted = parsed.dt.strftime(pattern)
    base = series.astype(object) if isinstance(series.dtype, pd.CategoricalDtype) else series
    df[col] = formatted.where(parsed.notna(), base)
    return df


def _drop_duplicates(df: pd.DataFrame, col: str, params: dict | None) -> pd.DataFrame:
    """Deduplicate rows on the target column (preserving missing keys) or across all columns."""
    params = params or {}
    scope = params.get("scope", "column")
    if scope is None:
        scope = "column"
    if not isinstance(scope, str) or scope not in {"column", "all"}:
        raise ValueError(f"Drop Duplicates: Unknown scope '{scope}'. Valid: 'column', 'all'")

    keep = params.get("keep", "first")
    if keep is None:
        keep = "first"
    if keep is False:
        resolved_keep: str | bool = False
    elif isinstance(keep, str) and keep in {"first", "last"}:
        resolved_keep = keep
    else:
        raise ValueError(f"Drop Duplicates: Unknown keep '{keep}'. Valid: 'first', 'last', False")

    if scope == "column":
        non_null_mask = df[col].notna()
        dup_mask = pd.Series(False, index=df.index)
        dup_mask.loc[non_null_mask] = df.loc[non_null_mask].duplicated(subset=[col], keep=resolved_keep)
        df = df.loc[~dup_mask].reset_index(drop=True)
    else:
        df = df.drop_duplicates(subset=None, keep=resolved_keep).reset_index(drop=True)
    if df.empty:
        raise ValueError("Drop Duplicates: Removing duplicate rows removed all rows from the dataset.")
    return df


# Transformations that permanently remove or rename the target column would
# corrupt any model already configured for this dataset — block them upfront.
_TARGET_DESTRUCTIVE = frozenset({"Drop Column", "One Hot Encoding"})

# Single source of truth: maps transformation name → handler function.
# Adding a new transformation only requires adding one entry here.
# This is the ONLY place to register new transformations.
_TRANSFORMATION_REGISTRY: dict[str, Callable[..., pd.DataFrame]] = {
    "One Hot Encoding": _one_hot_encode,
    "Categorical to Numerical": _categorical_to_numerical,
    "Drop Column": _drop_column,
    "Min-Max Normalization": _min_max_normalize,
    "Z-score Standardization": _zscore_standardize,
    "Log Transform": _log_transform,
    "Square Root Transform": _sqrt_transform,
    "Clip Outliers": _clip_outliers,
    "Drop Missing Rows": _drop_missing_rows,
    "Fill Missing Values": _fill_missing,
    "Standardize Text Case": _standardize_text_case,
    "Standardize Dates": _standardize_dates,
    "Drop Duplicates": _drop_duplicates,
}


def preprocess_data(db: Session, file_id: uuid_pkg.UUID, transformations: list) -> tuple:
    """Apply column transformations to a CSV, overwriting the existing file."""
    file = db.exec(select(DataFile).where(DataFile.id == file_id)).first()
    if not file:
        return _resp(400, False, "File doesn't exist in DB")

    csv_err = _require_csv_file(file, "dataset preprocessing")
    if csv_err:
        return csv_err

    if not transformations:
        return _resp(422, False, "At least one transformation is required")

    try:
        file_path = _get_file_path(file)
    except ValueError as e:
        return _resp(400, False, str(e))

    try:
        # Infer types only for columns whose values will change. Inferring the others
        # would rewrite them on save (02139 -> 2139, "NA" -> empty, 3 -> 3.0).
        changed = {t.feature for t in transformations if t.transformation != "Drop Missing Rows"}
        # Drop Missing Rows removes rows only: keep its column as text, but detect missing values.
        filtered = {t.feature for t in transformations} - changed
        untouched = [col for col in read_csv_columns(file_path) or [] if col not in changed | filtered]
        df = pd.read_csv(file_path, dtype=dict.fromkeys(filtered, str), converters=dict.fromkeys(untouched, str))

        # Look up active target column protection across DataProcess and ModelBasic.
        target_sources: dict[str, list[str]] = {}
        target_record = db.exec(select(DataProcess).where(DataProcess.file_id == file_id)).first()
        if target_record and getattr(target_record, "target", None):
            target_sources.setdefault(target_record.target, []).append("dataset target setting")

        if any(t.transformation in _TARGET_DESTRUCTIVE for t in transformations):
            linked_models = db.exec(select(ModelBasic).where(ModelBasic.file_id == file_id)).all()
            for mb in linked_models:
                if getattr(mb, "target_field", None):
                    source_label = f"model '{mb.model_name}'" if getattr(mb, "model_name", None) else "configured model"
                    if source_label not in target_sources.setdefault(mb.target_field, []):
                        target_sources[mb.target_field].append(source_label)

        # Validate all transformations before applying any, so the request either
        # fully succeeds or fully fails — no partial mutations.
        for t in transformations:
            if t.transformation not in _TRANSFORMATION_REGISTRY:
                return _resp(
                    422,
                    False,
                    f"Unknown transformation '{t.transformation}'. Valid options: {sorted(_TRANSFORMATION_REGISTRY)}",
                )
            if t.feature not in df.columns:
                return _resp(
                    422,
                    False,
                    f"Column '{t.feature}' not found. Available columns: {list(df.columns)}",
                )
            # Reject transformations that would destroy or rename an active target column.
            if t.transformation in _TARGET_DESTRUCTIVE and t.feature in target_sources:
                sources_str = ", ".join(target_sources[t.feature])
                return _resp(
                    422,
                    False,
                    f"Cannot apply '{t.transformation}' to active target column '{t.feature}' "
                    f"(referenced by {sources_str}). Reassign or remove the target field first.",
                )

        # Apply transformations sequentially in-memory
        for t in transformations:
            if t.feature not in df.columns:
                return _resp(
                    422,
                    False,
                    f"Column '{t.feature}' not found (may have been removed by a prior transformation)",
                )
            handler = _TRANSFORMATION_REGISTRY[t.transformation]
            df = handler(df, t.feature, t.params)

        # Backup the original before overwriting so the user can recover.
        # Only one .bak is retained — repeated preprocessing silently replaces it.
        try:
            shutil.copy2(file_path, file_path + ".bak")
        except OSError:
            logger.exception("Could not create backup at %s.bak", file_path)

        # Write to a temp file, then atomically replace the original so an
        # interruption between writing and replacing never leaves a truncated CSV.
        tmp_path = file_path + ".tmp"
        try:
            df.to_csv(tmp_path, index=False)
            os.replace(tmp_path, file_path)
            invalidate_csv_cache(file_path)
        finally:
            with contextlib.suppress(OSError):
                os.remove(tmp_path)

        # Refresh the columns cache so get_all_files_service does not keep
        # serving the pre-transform header. A read failure here must not turn
        # this already-successful preprocess into an error response.
        refreshed_columns = read_csv_columns(file_path)
        if refreshed_columns is None:
            logger.warning(
                "Could not refresh columns cache for %s (id=%s) after preprocessing",
                file.file_name,
                file.id,
            )
        else:
            file.columns = refreshed_columns

        file.row_count = len(df)
        db.add(file)
        db.commit()
        return _resp(200, True, "Dataset preprocessed successfully")
    except ValueError as e:
        return _resp(422, False, str(e))
    except pd.errors.ParserError as e:
        logger.exception("CSV parsing error: %s", str(e))
        return _resp(500, False, f"Error parsing CSV data: {e}")
    except Exception as e:
        logger.exception("Error preprocessing data: %s", str(e))
        return _resp(500, False, f"Error preprocessing data: {e}")


def revert_data_process_service(db: Session, file_id: uuid_pkg.UUID) -> tuple:
    """Revert a CSV dataset to its pre-processed state using the backup file (.bak).

    Atomically restores the original CSV from file_path + ".bak", removes the backup,
    refreshes the cached columns in DataFile.columns, and commits the updated record.
    """
    file = db.exec(select(DataFile).where(DataFile.id == file_id)).first()
    if not file:
        return _resp(400, False, "File doesn't exist in DB")

    if file.file_type != "csv":
        return _resp(400, False, "Revert is only supported for CSV datasets")

    try:
        file_path = _get_file_path(file)
    except ValueError as e:
        return _resp(400, False, str(e))

    bak_path = file_path + ".bak"

    if not os.path.isfile(bak_path):
        return _resp(400, False, "No preprocessing backup found for this dataset")

    # Atomically replace current transformed file with the backup
    try:
        os.replace(bak_path, file_path)
        invalidate_csv_cache(file_path)
    except OSError as e:
        logger.exception("Failed to restore backup from %s to %s", bak_path, file_path)
        return _resp(500, False, f"Failed to restore dataset from backup: {e}")

    # Refresh columns and row count cache
    refreshed_columns = read_csv_columns(file_path)
    if refreshed_columns is not None:
        file.columns = refreshed_columns

    with contextlib.suppress(Exception):
        file.row_count = sum(chunk.shape[0] for chunk in pd.read_csv(file_path, chunksize=10_000))

    db.add(file)

    # Synchronize active target in DataProcess if it exists
    target_record = db.exec(select(DataProcess).where(DataProcess.file_id == file_id)).first()
    if (
        isinstance(target_record, DataProcess)
        and target_record.target
        and file.columns
        and target_record.target not in file.columns
    ):
        logger.info(
            "Clearing invalid target '%s' after revert for file %s (available: %s)",
            target_record.target,
            file_id,
            file.columns,
        )
        target_record.target = None
        db.add(target_record)

    # Synchronize target_field on any ModelBasic rows referencing this dataset
    if file.columns:
        linked_models = db.exec(select(ModelBasic).where(ModelBasic.file_id == file_id)).all()
        for model in linked_models:
            if isinstance(model, ModelBasic) and model.target_field and model.target_field not in file.columns:
                logger.info(
                    "Clearing invalid target_field '%s' on model '%s' after revert for file %s (available: %s)",
                    model.target_field,
                    model.model_name,
                    file_id,
                    file.columns,
                )
                model.target_field = None
                db.add(model)

    db.commit()

    return _resp(
        200,
        True,
        "Dataset reverted to pre-processed state successfully",
        {"file_id": str(file_id), "columns": file.columns},
    )


def get_dataset_backup_status_service(db: Session, file_id: uuid_pkg.UUID) -> tuple:
    """Check if a preprocessing backup exists for a CSV file and return its metadata."""
    file = db.exec(select(DataFile).where(DataFile.id == file_id)).first()
    if not file:
        return _resp(400, False, "File doesn't exist in DB")

    if file.file_type != "csv":
        return _resp(
            200,
            True,
            "Backup status retrieved successfully",
            {"has_backup": False, "backup_size_bytes": None},
        )

    try:
        file_path = _get_file_path(file)
    except ValueError as e:
        return _resp(400, False, str(e))

    bak_path = file_path + ".bak"

    has_backup = os.path.isfile(bak_path)
    backup_size = os.path.getsize(bak_path) if has_backup else None

    return _resp(
        200,
        True,
        "Backup status retrieved successfully",
        {"has_backup": has_backup, "backup_size_bytes": backup_size},
    )


def compute_class_imbalance(series: pd.Series, target_name: str = "target") -> dict:
    """Compute class distribution metrics, entropy, Gini impurity, and balanced weights.

    Parameters
    ----------
    series : pd.Series
        Target column values (can contain nulls, strings, ints, or floats).
    target_name : str
        Name of the target column.

    Returns
    -------
    dict
        Dictionary containing counts, proportions, imbalance ratio, Shannon entropy,
        normalized entropy, Gini impurity, severity categorization, balanced class
        weights, and recommendations.
    """
    valid_series = series.dropna()
    null_count = int(series.isnull().sum())
    total_samples = len(valid_series)

    if total_samples == 0:
        raise ValueError(f"Target column '{target_name}' contains no valid (non-null) samples.")

    if pd.api.types.is_float_dtype(valid_series) and not (valid_series % 1 == 0).all():
        raise ValueError(
            f"Class imbalance analysis requires a discrete classification target, but '{target_name}' "
            "appears to be a continuous regression variable."
        )

    value_counts = valid_series.value_counts(sort=True)
    num_classes = len(value_counts)

    if num_classes < 2:
        raise ValueError(f"Target column '{target_name}' must have at least 2 distinct classes, found {num_classes}.")

    if num_classes > 100:
        raise ValueError(
            f"Target column '{target_name}' has {num_classes} unique classes. "
            "Class imbalance analysis is intended for discrete classification targets (maximum 100 classes)."
        )

    # Class details & balanced class weights: w_c = N / (K * N_c)
    classes = []
    class_weights = {}
    for class_val, count in value_counts.items():
        if isinstance(class_val, (float, np.floating)) and float(class_val).is_integer():
            c_str = str(int(class_val))
        else:
            c_str = str(class_val)
        c_count = int(count)
        proportion = round(float(c_count / total_samples), 4)
        weight = round(float(total_samples / (num_classes * c_count)), 4)
        classes.append(
            {
                "class_name": c_str,
                "count": c_count,
                "proportion": proportion,
                "weight": weight,
            }
        )
        class_weights[c_str] = weight

    majority_raw = value_counts.index[0]
    majority_count = int(value_counts.iloc[0])
    minority_raw = value_counts.index[-1]
    minority_count = int(value_counts.iloc[-1])
    majority_class = (
        str(int(majority_raw))
        if isinstance(majority_raw, (float, np.floating)) and float(majority_raw).is_integer()
        else str(majority_raw)
    )
    minority_class = (
        str(int(minority_raw))
        if isinstance(minority_raw, (float, np.floating)) and float(minority_raw).is_integer()
        else str(minority_raw)
    )

    imbalance_ratio = round(float(majority_count / minority_count), 4) if minority_count > 0 else float("inf")

    # Shannon Entropy: H = - sum(p_i * ln(p_i))
    # Normalized Entropy: H / ln(K), in [0, 1]
    proportions = [count / total_samples for count in value_counts]
    shannon_entropy = -sum(p * np.log(p) for p in proportions if p > 0)
    max_entropy = np.log(num_classes)
    normalized_entropy = float(shannon_entropy / max_entropy) if max_entropy > 0 else 1.0

    # Gini Impurity: 1 - sum(p_i^2)
    gini_impurity = 1.0 - sum(p**2 for p in proportions)

    # Severity classification:
    # balanced (< 1.5), mild_imbalance (1.5 <= r < 3.0),
    # moderate_imbalance (3.0 <= r < 10.0), severe_imbalance (>= 10.0)
    if imbalance_ratio < 1.5:
        severity = "balanced"
        recommendation = (
            f"Class distribution is well-balanced (ratio {imbalance_ratio:.2f}:1). "
            "Standard cross-entropy loss and unweighted optimization are recommended."
        )
    elif imbalance_ratio < 3.0:
        severity = "mild_imbalance"
        recommendation = (
            f"Mild class imbalance detected (ratio {imbalance_ratio:.2f}:1). "
            "Standard training should perform reliably, but monitor minority class precision and recall."
        )
    elif imbalance_ratio < 10.0:
        severity = "moderate_imbalance"
        recommendation = (
            f"Moderate class imbalance detected (ratio {imbalance_ratio:.2f}:1). "
            "Consider applying balanced class weights or evaluating model performance with PR-AUC and F1-score."
        )
    else:
        severity = "severe_imbalance"
        recommendation = (
            f"Severe class imbalance detected (ratio {imbalance_ratio:.2f}:1). "
            "Standard training risks majority-class collapse. Use balanced class weights, focal loss, or resampling."
        )

    return {
        "target_field": target_name,
        "total_samples": total_samples,
        "null_count": null_count,
        "num_classes": num_classes,
        "imbalance_ratio": imbalance_ratio,
        "majority_class": majority_class,
        "minority_class": minority_class,
        "shannon_entropy": round(float(shannon_entropy), 4),
        "normalized_entropy": round(float(normalized_entropy), 4),
        "gini_impurity": round(float(gini_impurity), 4),
        "severity": severity,
        "recommendation": recommendation,
        "class_weights": class_weights,
        "classes": classes,
    }


def get_class_imbalance_service(
    db: Session,
    file_id: uuid_pkg.UUID,
    target_field: str | None = None,
) -> tuple:
    """Compute class imbalance analysis and balanced class weights for a dataset."""
    file = db.exec(select(DataFile).where(DataFile.id == file_id)).first()
    if not file:
        return _resp(404, False, "Dataset file was not found")

    csv_err = _require_csv_file(file, "class imbalance analysis")
    if csv_err:
        return csv_err

    # Resolve target_field from parameter or database
    target_name = target_field.strip() if target_field and target_field.strip() else None
    if not target_name:
        dp = db.exec(select(DataProcess).where(DataProcess.file_id == file_id)).first()
        if dp and dp.target and dp.target.strip():
            target_name = dp.target.strip()
        else:
            return _resp(
                400,
                False,
                "Target field was not specified and no default target is set for this dataset",
            )

    file_path = _get_file_path(file)
    try:
        df = read_csv_cached(file_path)
    except FileNotFoundError:
        return _resp(500, False, f"File not found: {file_path}")
    except pd.errors.EmptyDataError:
        return _resp(400, False, "Dataset file is empty")
    except Exception as e:
        logger.exception("Error reading CSV for class imbalance: %s", str(e))
        return _resp(500, False, f"Error reading CSV: {e}")

    if target_name not in df.columns:
        return _resp(400, False, f"Target column '{target_name}' not found in dataset columns")

    try:
        result = compute_class_imbalance(df[target_name], target_name=target_name)
    except ValueError as e:
        return _resp(400, False, str(e))
    except Exception as e:
        logger.exception("Failed to compute class imbalance: %s", str(e))
        return _resp(500, False, f"Failed to compute class imbalance: {e}")

    result["file_id"] = str(file_id)
    return _resp(200, True, "Class imbalance analysis generated successfully", result)
