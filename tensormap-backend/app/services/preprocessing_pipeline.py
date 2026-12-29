"""Record the preprocessing applied to a training CSV and replay it on new data.

Preprocessing rewrites the dataset CSV in place, so a trained model only ever
sees transformed values. Data scored later (a holdout file, a batch of rows to
predict) arrives raw and must go through the same steps, using the values
fitted on the training data (min/max, mean/std, category order, fill value,
clip bounds) rather than values recomputed from the new file.

``capture_step`` builds a JSON-safe record of one step while it runs, and
``replay_history`` applies recorded steps to a DataFrame without resetting its
index, so callers can still point at rows of the original file.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd


class PreprocessingReplayError(ValueError):
    """Raised when recorded preprocessing cannot be applied to a dataset."""


def _native(value: Any) -> Any:
    """Convert numpy scalars to JSON-safe Python values; non-finite floats become None."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _clip_bounds(series: pd.Series, params: dict) -> tuple[float | None, float | None]:
    """Bounds used by Clip Outliers (mirrors ``data_process._clip_outliers``)."""
    method = params.get("method", "iqr")
    if method == "iqr":
        factor = float(params.get("factor", 1.5))
        q25, q75 = series.quantile(0.25), series.quantile(0.75)
        iqr = q75 - q25
        return q25 - factor * iqr, q75 + factor * iqr
    if method == "zscore":
        threshold = float(params.get("threshold", 3.0))
        mean, std = series.mean(), series.std()
        if np.isclose(std, 0):
            return None, None
        return mean - threshold * std, mean + threshold * std
    lower_pct = float(params.get("lower_percentile", 1.0))
    upper_pct = float(params.get("upper_percentile", 99.0))
    return series.quantile(lower_pct / 100.0), series.quantile(upper_pct / 100.0)


def _fit(
    transformation: str,
    before: pd.Series,
    columns_before: list[str],
    df_after: pd.DataFrame,
    params: dict,
    handler: Callable[..., pd.DataFrame],
) -> dict | None:
    """Return the values a step fitted on ``before``, or None if it cannot be replayed."""
    if transformation in ("Log Transform", "Square Root Transform", "Drop Missing Rows", "Drop Column"):
        return {}
    if transformation == "Min-Max Normalization":
        return {"min": _native(before.min()), "max": _native(before.max())}
    if transformation == "Z-score Standardization":
        return {"mean": _native(before.mean()), "std": _native(before.std())}
    if transformation == "Clip Outliers":
        lower, upper = _clip_bounds(before, params)
        return {"lower": _native(lower), "upper": _native(upper)}
    if transformation == "Fill Missing Values":
        # Run the handler on the column plus one missing value to read the exact
        # fill value it uses, without duplicating its strategy rules.
        probe = pd.DataFrame({before.name: pd.concat([before, pd.Series([np.nan])], ignore_index=True)})
        return {"fill_value": _native(handler(probe, before.name, params)[before.name].iloc[-1])}
    if transformation == "Categorical to Numerical":
        return {"categories": [_native(c) for c in pd.Categorical(before).categories]}
    if transformation == "One Hot Encoding":
        categories = [_native(c) for c in pd.Categorical(before).categories]
        new_columns = [c for c in df_after.columns if c not in columns_before]
        if len(new_columns) != len(categories):
            return None
        return {"categories": categories, "columns": new_columns}
    return None


def capture_step(
    df: pd.DataFrame,
    transformation: str,
    feature: str,
    params: dict | None,
    handler: Callable[..., pd.DataFrame],
) -> tuple[pd.DataFrame, dict]:
    """Apply ``handler`` to ``df`` and return the new frame with a record of the step."""
    before = df[feature].copy()
    columns_before = list(df.columns)
    df_after = handler(df, feature, params)
    params = dict(params or {})
    fitted = _fit(transformation, before, columns_before, df_after, params, handler)
    record = {"transformation": transformation, "feature": feature, "params": params, "fitted": fitted}
    return df_after, record


def new_history_entry(steps: list[dict]) -> dict:
    """Group the steps of one preprocess request so a revert can remove them together."""
    return {"applied_at": datetime.now(UTC).isoformat(), "steps": steps}


def flatten_history(history: list[dict] | None) -> list[dict]:
    """Return every recorded step in the order it was applied."""
    return [step for entry in history or [] for step in entry.get("steps", [])]


def describe_step(step: dict) -> str:
    return f"{step.get('transformation')} ({step.get('feature')})"


def _numeric(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce")


def _require(fitted: dict, keys: tuple[str, ...], step: dict) -> None:
    if any(fitted.get(k) is None for k in keys):
        raise PreprocessingReplayError(f"{describe_step(step)} has no recorded values to replay.")


def _replay_step(df: pd.DataFrame, step: dict, warnings: list[str]) -> pd.DataFrame:
    name, col = step.get("transformation"), step.get("feature")
    fitted = step.get("fitted")
    if fitted is None:
        raise PreprocessingReplayError(f"{describe_step(step)} cannot be replayed on new data.")

    if name == "Drop Column":
        return df.drop(columns=[col])
    if name == "Drop Missing Rows":
        return df[df[col].notna()].copy()
    if name == "Fill Missing Values":
        df[col] = df[col].fillna(fitted.get("fill_value"))
        return df
    if name == "Min-Max Normalization":
        _require(fitted, ("min", "max"), step)
        low, high = fitted["min"], fitted["max"]
        df[col] = 0.0 if np.isclose(low, high) else (_numeric(df, col) - low) / (high - low)
        return df
    if name == "Z-score Standardization":
        _require(fitted, ("mean", "std"), step)
        mean, std = fitted["mean"], fitted["std"]
        df[col] = 0.0 if np.isclose(std, 0) else (_numeric(df, col) - mean) / std
        return df
    if name == "Clip Outliers":
        df[col] = _numeric(df, col).clip(lower=fitted.get("lower"), upper=fitted.get("upper"))
        return df
    if name in ("Log Transform", "Square Root Transform"):
        values = _numeric(df, col)
        invalid = values <= -1 if name == "Log Transform" else values < 0
        if invalid.any():
            warnings.append(f"{describe_step(step)}: {int(invalid.sum())} row(s) out of range were left out.")
        values = values.mask(invalid)
        df[col] = np.log1p(values) if name == "Log Transform" else np.sqrt(values)
        return df
    if name == "Categorical to Numerical":
        codes = {category: index for index, category in enumerate(fitted.get("categories") or [])}
        mapped = df[col].map(codes)
        unseen = df[col][df[col].notna() & mapped.isna()]
        if not unseen.empty:
            sample = ", ".join(repr(v) for v in unseen.unique()[:5])
            raise PreprocessingReplayError(
                f"Column '{col}' has values that were not in the training data: {sample}. "
                "The model has no encoding for them."
            )
        df[col] = mapped
        return df
    if name == "One Hot Encoding":
        source = df[col]
        known = source.isin(fitted["categories"])
        unseen = int((source.notna() & ~known).sum())
        if unseen:
            warnings.append(f"{describe_step(step)}: {unseen} row(s) with unseen categories were encoded as all zeros.")
        for column, category in zip(fitted["columns"], fitted["categories"], strict=True):
            df[column] = (source == category).astype(int)
        return df.drop(columns=[col])
    raise PreprocessingReplayError(f"{describe_step(step)} cannot be replayed on new data.")


def replay_history(df: pd.DataFrame, history: list[dict] | None) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Apply recorded preprocessing to ``df``.

    Steps whose column is absent are skipped (for example a transform of the
    target column when scoring unlabelled rows). The index of ``df`` is kept.

    Returns the transformed frame, the steps applied and any warnings.
    """
    df = df.copy()
    applied: list[str] = []
    warnings: list[str] = []
    for step in flatten_history(history):
        if step.get("feature") not in df.columns:
            warnings.append(f"{describe_step(step)} was skipped because the column is not in this dataset.")
            continue
        df = _replay_step(df, step, warnings)
        applied.append(describe_step(step))
    return df, applied, warnings
