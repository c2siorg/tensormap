import contextlib
import os
import shutil
import threading
import uuid as uuid_pkg
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif, f_regression, mutual_info_classif, mutual_info_regression
from sqlmodel import Session, select

from app.config import get_settings
from app.exceptions import AppException
from app.models.data import DataFile, DataProcess
from app.models.ml import ModelBasic
from app.schemas.feature_selection import (
    ApplyFeatureSelectionRequest,
    ApplyFeatureSelectionResponse,
    FeatureMetricItem,
    FeatureSelectionAnalyzeRequest,
    FeatureSelectionAnalyzeResponse,
    RelevanceTier,
    RestoreFeatureSelectionResponse,
)
from app.services.training_preflight import _single_input_shape
from app.shared.logging_config import get_logger
from app.utils.df_cache import invalidate_csv_cache

logger = get_logger(__name__)

_HIGH_CARDINALITY_MIN_UNIQUE = 50
_HIGH_CARDINALITY_RATIO = 0.5
_ID_LIKE_MIN_ROWS = 10

_FILE_LOCKS_GUARD = threading.Lock()
_FILE_LOCKS: dict[uuid_pkg.UUID, threading.Lock] = {}


def _get_file_lock(file_id: uuid_pkg.UUID) -> threading.Lock:
    """Return a per-file lock serializing concurrent prune/restore operations."""
    with _FILE_LOCKS_GUARD:
        lock = _FILE_LOCKS.get(file_id)
        if lock is None:
            lock = threading.Lock()
            _FILE_LOCKS[file_id] = lock
        return lock


def _is_high_cardinality_categorical(series: pd.Series, total_samples: int) -> bool:
    """Identify ID-like or high-cardinality categorical columns that inflate MI scores."""
    n_unique = int(series.nunique(dropna=True))
    if n_unique >= total_samples and total_samples >= _ID_LIKE_MIN_ROWS:
        return True
    return n_unique > _HIGH_CARDINALITY_MIN_UNIQUE and (n_unique / max(total_samples, 1)) >= _HIGH_CARDINALITY_RATIO


class FeatureSelectionService:
    """Computes feature relevance metrics (Mutual Information, ANOVA F-statistics, variance)

    and executes locked, atomic feature pruning with a pre-last-prune .bak backup.
    """

    def _get_data_file_and_path(self, db: Session, file_id: uuid_pkg.UUID) -> tuple[DataFile, Path]:
        """Validate that the file exists in DB and on disk, is a CSV, and stays inside upload_folder."""
        file = db.exec(select(DataFile).where(DataFile.id == file_id)).first()
        if not file:
            raise AppException(404, f"Dataset file {file_id} not found in database")

        if file.file_type and file.file_type.lower() != "csv":
            raise AppException(400, "Feature selection is only supported for tabular CSV datasets")

        upload_folder = Path(get_settings().upload_folder).resolve()
        raw_path = upload_folder / file.disk_name
        file_path = raw_path.resolve()
        if file_path == upload_folder or not file_path.is_relative_to(upload_folder) or raw_path.is_symlink():
            raise AppException(400, "Invalid dataset file path.")
        if not file_path.is_file():
            raise AppException(404, "Dataset file not found on disk")

        return file, file_path

    def _resolve_target_and_problem_type(
        self,
        db: Session,
        file_id: uuid_pkg.UUID,
        df: pd.DataFrame,
        target_override: str | None,
        problem_type_override: str | None,
    ) -> tuple[str, str]:
        """Resolve target column and problem type ('classification' vs 'regression')."""
        target = target_override

        if not target:
            dp = db.exec(select(DataProcess).where(DataProcess.file_id == file_id)).first()
            if dp and dp.target:
                target = dp.target

        if not target:
            mb = db.exec(select(ModelBasic).where(ModelBasic.file_id == file_id)).first()
            if mb and mb.target_field:
                target = mb.target_field

        if not target:
            raise AppException(
                400,
                "No target field specified and no active target configured for this dataset. "
                "Please specify target_field in the request or set a target in Preprocessing.",
            )

        if target not in df.columns:
            raise AppException(
                400,
                f"Target column '{target}' not found in dataset columns: {list(df.columns)}",
            )

        if problem_type_override in ("classification", "regression"):
            problem_type = problem_type_override
        else:
            target_series = df[target].dropna()
            if target_series.empty:
                raise AppException(400, f"Target column '{target}' contains only missing values")

            if not pd.api.types.is_numeric_dtype(target_series):
                problem_type = "classification"
            else:
                n_unique = target_series.nunique()
                is_floating = pd.api.types.is_float_dtype(target_series) and not (target_series % 1 == 0).all()
                if is_floating:
                    problem_type = "regression"
                elif n_unique <= 10 and (
                    pd.api.types.is_integer_dtype(target_series) or (target_series % 1 == 0).all()
                ):
                    problem_type = "classification"
                else:
                    problem_type = "regression"

        return target, problem_type

    def _validate_linked_model_constraints(
        self,
        db: Session,
        file_id: uuid_pkg.UUID,
        new_columns: list[str],
        target_col: str | None = None,
        operation: str = "prune",
    ) -> None:
        """Ensure pruning/restoring does not break target assignments or configured model input shapes."""
        new_col_set = set(new_columns)
        dp_targets = db.exec(select(DataProcess.target).where(DataProcess.file_id == file_id)).all()
        linked_models = db.exec(select(ModelBasic).where(ModelBasic.file_id == file_id)).all()

        protected_targets = set(dp_targets) - {None, ""}
        for mb in linked_models:
            if mb.target_field:
                protected_targets.add(mb.target_field)

        missing_targets = sorted(protected_targets - new_col_set)
        if missing_targets:
            raise AppException(
                400,
                f"Cannot drop column(s) {missing_targets} because they are designated as target variables "
                "in existing models or preprocessing configurations.",
            )

        for mb in linked_models:
            if not isinstance(mb.graph_ir, dict):
                continue
            shape_result = _single_input_shape(mb.graph_ir)
            if shape_result is None or not shape_result[0] or shape_result[1] is None:
                continue
            expected_features = shape_result[1]
            model_target = mb.target_field or target_col
            if model_target and model_target in new_col_set:
                new_feature_count = len(new_columns) - 1
                if new_feature_count != expected_features:
                    raise AppException(
                        400,
                        f"Cannot {operation} dataset: linked model '{mb.model_name}' expects "
                        f"{expected_features} input features, but the resulting dataset would have "
                        f"{new_feature_count}. Update or remove the model first.",
                    )

    def analyze_feature_relevance(
        self,
        db: Session,
        file_id: uuid_pkg.UUID,
        request: FeatureSelectionAnalyzeRequest,
    ) -> FeatureSelectionAnalyzeResponse:
        """Calculate Mutual Information, ANOVA F-statistic, variance, and relevance tiers."""
        _, file_path = self._get_data_file_and_path(db, file_id)

        try:
            df = pd.read_csv(file_path)
        except Exception as e:
            raise AppException(400, f"Failed to parse CSV dataset: {e}") from e

        if df.empty:
            raise AppException(400, "Dataset is empty")

        target_col, problem_type = self._resolve_target_and_problem_type(
            db, file_id, df, request.target_field, request.problem_type
        )

        candidate_cols = [c for c in df.columns if c != target_col]
        if not candidate_cols:
            raise AppException(400, "No candidate predictive features found in dataset")

        clean_df = df.dropna(subset=[target_col]).copy()
        if clean_df.empty:
            raise AppException(400, f"Target column '{target_col}' has no valid non-null rows")

        y_raw = clean_df[target_col]
        if problem_type == "classification":
            y_encoded = pd.Categorical(y_raw).codes
            if len(np.unique(y_encoded)) < 2:
                raise AppException(
                    400,
                    f"Classification target '{target_col}' must contain at least 2 distinct classes. "
                    f"Found only {len(np.unique(y_encoded))} class.",
                )
        else:
            try:
                y_encoded = pd.to_numeric(y_raw, errors="coerce")
                if y_encoded.isna().all():
                    raise AppException(400, f"Regression target '{target_col}' contains no valid numeric values")
                valid_mask = ~y_encoded.isna()
                clean_df = clean_df[valid_mask]
                y_encoded = y_encoded[valid_mask].values.astype(float)
            except AppException:
                raise
            except Exception as e:
                raise AppException(400, f"Failed to parse regression target '{target_col}' as numeric: {e}") from e

        total_samples = len(clean_df)
        if total_samples < 4:
            raise AppException(
                400,
                f"Dataset has only {total_samples} valid rows; at least 4 rows are required for statistical analysis.",
            )

        X_df = clean_df[candidate_cols].copy()
        feature_matrices: list[np.ndarray] = []
        variances: list[float] = []
        is_constants: list[bool] = []
        is_discrete: list[bool] = []
        is_high_card: list[bool] = []

        for col in candidate_cols:
            s = X_df[col]
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                num_s = pd.to_numeric(s, errors="coerce")
                median_val = num_s.median()
                fill_val = median_val if pd.notna(median_val) else 0.0
                num_s = num_s.fillna(fill_val)
                var = float(np.var(num_s.values, ddof=1)) if len(num_s) > 1 else 0.0
                # Scale-invariant constancy check so informative tiny-scale features (e.g. 1e-5)
                # are not misclassified as constant.
                is_const = bool(
                    num_s.nunique(dropna=True) <= 1 or np.isclose(num_s.min(), num_s.max(), rtol=1e-9, atol=0.0)
                )
                variances.append(0.0 if is_const else max(0.0, float(f"{var:.6g}")))
                is_constants.append(is_const)
                is_discrete.append(bool(pd.api.types.is_integer_dtype(s) and s.nunique() <= 10))
                is_high_card.append(False)
                feature_matrices.append(num_s.values.astype(float))
            else:
                filled = s.fillna("_missing_")
                high_card = _is_high_cardinality_categorical(filled, total_samples)
                cat_codes = pd.Categorical(filled).codes.astype(float)
                is_const = bool(len(np.unique(cat_codes)) <= 1)
                variances.append(0.0)
                is_constants.append(is_const)
                is_discrete.append(True)
                is_high_card.append(high_card and not is_const)
                feature_matrices.append(cat_codes)

        X_array = np.column_stack(feature_matrices)

        # 1. Mutual Information estimation on eligible (non-constant, non-high-cardinality) columns
        mi_scores = np.zeros(len(candidate_cols))
        eligible_mi_indices = [i for i in range(len(candidate_cols)) if not is_constants[i] and not is_high_card[i]]
        if eligible_mi_indices:
            n_neighbors = min(request.n_neighbors, max(1, total_samples - 1))
            if total_samples > 5000:
                rng = np.random.RandomState(42)
                subsample_idx = rng.choice(total_samples, size=5000, replace=False)
                X_mi = X_array[subsample_idx][:, eligible_mi_indices]
                y_mi = y_encoded[subsample_idx]
            else:
                X_mi = X_array[:, eligible_mi_indices]
                y_mi = y_encoded

            discrete_mask = [is_discrete[i] for i in eligible_mi_indices]
            try:
                if problem_type == "classification":
                    raw_mi = mutual_info_classif(
                        X_mi,
                        y_mi,
                        discrete_features=discrete_mask,
                        n_neighbors=n_neighbors,
                        random_state=42,
                    )
                else:
                    raw_mi = mutual_info_regression(
                        X_mi,
                        y_mi,
                        discrete_features=discrete_mask,
                        n_neighbors=n_neighbors,
                        random_state=42,
                    )
            except Exception as e:
                logger.error("Mutual information estimation failed: %s", e)
                raise AppException(500, f"Failed to compute mutual information: {e}") from e

            for idx_sub, idx_orig in enumerate(eligible_mi_indices):
                mi_scores[idx_orig] = max(0.0, float(np.nan_to_num(raw_mi[idx_sub], nan=0.0, posinf=0.0, neginf=0.0)))

        # 2. Parametric F-statistic & p-value (diagnostic only, for continuous numeric features)
        f_scores = np.zeros(len(candidate_cols))
        p_values = np.ones(len(candidate_cols))

        numeric_indices = [
            i for i, discrete in enumerate(is_discrete) if not discrete and not is_constants[i] and not is_high_card[i]
        ]
        if numeric_indices:
            X_num = X_array[:, numeric_indices]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    if problem_type == "classification":
                        f_res, p_res = f_classif(X_num, y_encoded)
                    else:
                        f_res, p_res = f_regression(X_num, y_encoded)

                    for idx_sub, idx_orig in enumerate(numeric_indices):
                        f_scores[idx_orig] = float(np.nan_to_num(f_res[idx_sub], nan=0.0, posinf=0.0, neginf=0.0))
                        p_values[idx_orig] = float(np.nan_to_num(p_res[idx_sub], nan=1.0, posinf=1.0, neginf=1.0))
                except Exception as e:
                    logger.warning("F-statistic calculation fallback: %s", e)

        # 3. Comparable MI-based normalized importance score (0.0 to 100.0) across all eligible features
        max_mi = float(np.max(mi_scores)) if len(mi_scores) > 0 and np.max(mi_scores) > 0 else 0.0

        items: list[FeatureMetricItem] = []
        critical_count = 0
        informative_count = 0
        weak_count = 0
        constant_count = 0

        for i, col in enumerate(candidate_cols):
            mi_val = max(0.0, float(mi_scores[i]))
            f_val = max(0.0, float(f_scores[i]))
            p_val = float(p_values[i])
            var_val = variances[i]
            is_const = is_constants[i]
            is_disc = is_discrete[i]
            high_card = is_high_card[i]

            if is_const:
                norm_score = 0.0
                tier = RelevanceTier.CONSTANT_OR_REDUNDANT
                action = "prune"
                constant_count += 1
                f_val_out = None
                p_val_out = None
            elif high_card:
                # Avoid awarding inflated MI scores to ID-like high-cardinality categorical columns
                norm_score = 0.0
                tier = RelevanceTier.WEAK
                action = "review"
                weak_count += 1
                f_val_out = None
                p_val_out = None
            else:
                norm_score = round((mi_val / max_mi) * 100.0, 2) if max_mi > 0.0 else 0.0
                if is_disc:
                    f_val_out = None
                    p_val_out = None
                else:
                    f_val_out = round(f_val, 4) if f_val > 0 else None
                    p_val_out = round(p_val, 6) if p_val < 1.0 else None

                if norm_score >= 50.0:
                    tier = RelevanceTier.CRITICAL
                    action = "keep"
                    critical_count += 1
                elif norm_score >= 20.0:
                    tier = RelevanceTier.INFORMATIVE
                    action = "keep"
                    informative_count += 1
                else:
                    tier = RelevanceTier.WEAK
                    action = "review"
                    weak_count += 1

            items.append(
                FeatureMetricItem(
                    feature=col,
                    mutual_info=round(mi_val, 4),
                    f_statistic=f_val_out,
                    p_value=p_val_out,
                    variance=var_val,
                    normalized_score=norm_score,
                    tier=tier,
                    is_constant=is_const,
                    is_high_cardinality=high_card,
                    suggested_action=action,
                )
            )

        items.sort(key=lambda item: item.normalized_score, reverse=True)

        return FeatureSelectionAnalyzeResponse(
            file_id=str(file_id),
            target_field=target_col,
            problem_type=problem_type,
            total_samples=total_samples,
            total_features=len(candidate_cols),
            critical_features_count=critical_count,
            informative_features_count=informative_count,
            weak_features_count=weak_count,
            constant_features_count=constant_count,
            features=items,
        )

    def apply_feature_selection(
        self,
        db: Session,
        file_id: uuid_pkg.UUID,
        request: ApplyFeatureSelectionRequest,
    ) -> ApplyFeatureSelectionResponse:
        """Prune dataset CSV to selected features plus target, saving a pre-last-prune .bak backup."""
        file_lock = _get_file_lock(file_id)
        with file_lock:
            data_file, file_path = self._get_data_file_and_path(db, file_id)

            try:
                # Read as raw strings without NA coercion to preserve formatting (e.g. leading zeros)
                df_raw = pd.read_csv(file_path, dtype=str, keep_default_na=False)
            except Exception as e:
                raise AppException(400, f"Failed to parse CSV dataset: {e}") from e

            target_col, resolved_problem_type = self._resolve_target_and_problem_type(
                db, file_id, df_raw, target_override=request.target_field, problem_type_override=request.problem_type
            )

            all_candidate_features = [c for c in df_raw.columns if c != target_col]

            if request.selected_features is not None:
                selected = [f for f in dict.fromkeys(request.selected_features) if f != target_col]
                unknown = [f for f in selected if f not in all_candidate_features]
                if unknown:
                    raise AppException(
                        400,
                        f"Unknown feature(s) specified in selection: {unknown}. "
                        f"Available features: {all_candidate_features}",
                    )
                chosen_features = selected
            elif request.top_k is not None:
                analysis = self.analyze_feature_relevance(
                    db,
                    file_id,
                    FeatureSelectionAnalyzeRequest(
                        target_field=target_col,
                        problem_type=request.problem_type or resolved_problem_type,
                        n_neighbors=request.n_neighbors,
                    ),
                )
                ranked_names = [item.feature for item in analysis.features]
                chosen_features = ranked_names[: request.top_k]
            elif request.min_score is not None:
                analysis = self.analyze_feature_relevance(
                    db,
                    file_id,
                    FeatureSelectionAnalyzeRequest(
                        target_field=target_col,
                        problem_type=request.problem_type or resolved_problem_type,
                        n_neighbors=request.n_neighbors,
                    ),
                )
                chosen_features = [
                    item.feature for item in analysis.features if item.normalized_score >= request.min_score
                ]
            else:
                raise AppException(400, "Must specify 'selected_features', 'top_k', or 'min_score' to prune dataset")

            if not chosen_features:
                raise AppException(
                    400,
                    "Cannot prune all features. At least 1 candidate predictive feature must be retained.",
                )

            dropped_features = [c for c in all_candidate_features if c not in chosen_features]

            final_cols = [c for c in chosen_features if c in df_raw.columns]
            if target_col in df_raw.columns and target_col not in final_cols:
                final_cols.append(target_col)

            self._validate_linked_model_constraints(db, file_id, final_cols, target_col=target_col, operation="prune")

            pruned_df = df_raw[final_cols]

            # Refresh .bak atomically from the live CSV so restore undoes only the latest prune
            # without discarding preprocessing edits performed before this prune.
            backup_path = file_path.with_suffix(file_path.suffix + ".bak")
            backup_tmp = file_path.with_suffix(file_path.suffix + f".bak.tmp_{uuid_pkg.uuid4().hex[:8]}")
            try:
                shutil.copy2(file_path, backup_tmp)
                os.replace(backup_tmp, backup_path)
                backup_created = True
            except OSError as e:
                if backup_tmp.exists():
                    with contextlib.suppress(OSError):
                        backup_tmp.unlink()
                logger.error("Failed to create backup file at %s: %s", backup_path, e)
                raise AppException(500, f"Failed to create backup before pruning dataset: {e}") from e

            temp_file = file_path.with_suffix(file_path.suffix + f".tmp_{uuid_pkg.uuid4().hex[:8]}")
            try:
                pruned_df.to_csv(temp_file, index=False)
                os.replace(temp_file, file_path)
            except Exception as e:
                if temp_file.exists():
                    with contextlib.suppress(OSError):
                        temp_file.unlink()
                raise AppException(500, f"Failed to atomically save pruned dataset to disk: {e}") from e

            try:
                data_file.columns = final_cols
                data_file.row_count = len(pruned_df)
                db.add(data_file)
                db.commit()
                db.refresh(data_file)
            except Exception as e:
                db.rollback()
                if backup_path.exists():
                    try:
                        shutil.copy2(backup_path, file_path)
                    except OSError:
                        logger.exception("CRITICAL: Failed to restore CSV %s after DB commit failure", file_path)
                logger.error("Database commit failed during feature selection apply: %s", e)
                raise AppException(500, f"Database transaction failed during feature pruning: {e}") from e

            invalidate_csv_cache(str(file_path))

            msg = (
                f"Successfully pruned dataset: retained {len(chosen_features)} features, "
                f"dropped {len(dropped_features)} features."
            )

            return ApplyFeatureSelectionResponse(
                file_id=str(file_id),
                target_field=target_col,
                retained_features=chosen_features,
                dropped_features=dropped_features,
                total_columns_remaining=len(final_cols),
                backup_created=backup_created,
                message=msg,
            )

    def restore_backup(self, db: Session, file_id: uuid_pkg.UUID) -> RestoreFeatureSelectionResponse:
        """Restore the dataset CSV to the state immediately before the last feature pruning."""
        file_lock = _get_file_lock(file_id)
        with file_lock:
            data_file, file_path = self._get_data_file_and_path(db, file_id)
            backup_path = file_path.with_suffix(file_path.suffix + ".bak")

            if not backup_path.exists():
                raise AppException(404, f"No backup file (.bak) found for dataset {file_id}")

            try:
                restored_df = pd.read_csv(backup_path, dtype=str, keep_default_na=False)
            except Exception as e:
                raise AppException(500, f"Failed to read backup dataset: {e}") from e

            restored_cols = list(restored_df.columns)
            self._validate_linked_model_constraints(db, file_id, restored_cols, operation="restore")

            temp_file = file_path.with_suffix(file_path.suffix + f".tmp_rest_{uuid_pkg.uuid4().hex[:8]}")
            pre_restore_copy = file_path.with_suffix(file_path.suffix + f".pre_rest_{uuid_pkg.uuid4().hex[:8]}")
            try:
                shutil.copy2(file_path, pre_restore_copy)
                shutil.copy2(backup_path, temp_file)
                os.replace(temp_file, file_path)
            except OSError as e:
                if temp_file.exists():
                    with contextlib.suppress(OSError):
                        temp_file.unlink()
                if pre_restore_copy.exists():
                    with contextlib.suppress(OSError):
                        pre_restore_copy.unlink()
                raise AppException(500, f"Failed to replace dataset file with restored version: {e}") from e

            try:
                data_file.columns = restored_cols
                data_file.row_count = len(restored_df)
                db.add(data_file)
                db.commit()
                db.refresh(data_file)
            except Exception as e:
                db.rollback()
                if pre_restore_copy.exists():
                    try:
                        os.replace(pre_restore_copy, file_path)
                    except OSError:
                        logger.exception("CRITICAL: Failed to roll back CSV %s after restore DB failure", file_path)
                raise AppException(500, f"Database transaction failed during restore: {e}") from e

            backup_path.unlink(missing_ok=True)
            pre_restore_copy.unlink(missing_ok=True)
            invalidate_csv_cache(str(file_path))

            return RestoreFeatureSelectionResponse(
                file_id=str(file_id),
                restored=True,
                total_columns=len(restored_cols),
                total_rows=len(restored_df),
                message="Successfully restored dataset to the state immediately before the last feature pruning.",
            )


feature_selection_service = FeatureSelectionService()
