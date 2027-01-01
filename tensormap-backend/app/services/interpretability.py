"""Post-training interpretability analysis service.

This module provides cached analysis results for trained models including:
- Confusion matrices and classification reports
- Feature importance via permutation
- Regression analysis (residuals, MAE, MSE)

Computations run via asyncio.to_thread to avoid blocking the event loop.
Results are cached in training_job.analysis_cache JSON column.
"""

import asyncio
import threading
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    r2_score,
    roc_curve,
)
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.orm import attributes
from sqlmodel import Session, select

from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob
from app.shared.logging_config import get_logger
from app.utils.df_cache import read_csv_cached

logger = get_logger(__name__)

EXPORTS_BASE = Path("./exports")

# Strong references to in-flight feature importance background tasks to prevent GC
_feature_importance_tasks: set[asyncio.Task] = set()

# Striped lock pool keyed by job_id to serialize read-modify-write updates to
# training_job.analysis_cache across concurrent requests and background workers.
_CACHE_LOCK_POOL_SIZE = 64
_CACHE_LOCKS = [threading.Lock() for _ in range(_CACHE_LOCK_POOL_SIZE)]


def _cache_lock_for(job_id: str) -> threading.Lock:
    """Return a deterministic striped lock for ``job_id``."""
    idx = zlib.crc32(str(job_id).encode("utf-8")) % _CACHE_LOCK_POOL_SIZE
    return _CACHE_LOCKS[idx]


def _resolve_classification_predictions(y_pred_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Resolve predicted class labels and probability distribution from raw model output.

    Handles multi-class models (softmax/logits over K classes, shape (N, K))
    as well as binary classification models with a single output unit (sigmoid/logit,
    shape (N, 1) or (N,)). Unnormalized logits (containing negative values, values > 1.0,
    or rows not summing to 1.0) are transformed to valid probabilities via numerically
    stable sigmoid (expit) or softmax.

    Returns:
        Tuple of (y_pred_classes, y_pred_probs):
        - y_pred_classes: 1D array of predicted class integers (shape (N,))
        - y_pred_probs: 2D array of class probabilities (shape (N, K))
    """
    if y_pred_raw.ndim == 1 or (y_pred_raw.ndim == 2 and y_pred_raw.shape[1] == 1):
        raw = y_pred_raw.flatten()
        has_logits = np.any(raw < 0.0) or np.any(raw > 1.0)
        p1 = np.clip(expit(raw), 0.0, 1.0) if has_logits else np.clip(raw, 0.0, 1.0)
        p0 = 1.0 - p1
        y_pred_probs = np.column_stack([p0, p1])
        y_pred_classes = (p1 >= 0.5).astype(int)
    else:
        is_prob = (
            np.all(y_pred_raw >= 0.0)
            and np.all(y_pred_raw <= 1.0)
            and np.allclose(np.sum(y_pred_raw, axis=1), 1.0, atol=1e-2)
        )
        if is_prob:
            y_pred_probs = np.clip(y_pred_raw, 0.0, 1.0)
            row_sums = y_pred_probs.sum(axis=1, keepdims=True)
            if not np.allclose(row_sums, 1.0, atol=1e-6):
                row_sums = np.where(row_sums == 0, 1.0, row_sums)
                y_pred_probs = y_pred_probs / row_sums
        else:
            y_pred_probs = softmax(y_pred_raw, axis=1)
        y_pred_classes = np.argmax(y_pred_probs, axis=1)
    return y_pred_classes, y_pred_probs


def _resolve_ground_truth_classes(y_true: np.ndarray) -> np.ndarray:
    """Resolve ground truth class integer labels from y_true array.

    Handles 1D label vectors (N,), 2D single-column vectors (N, 1),
    and 2D one-hot encoded label matrices (N, K).
    """
    if y_true.ndim == 1 or (y_true.ndim == 2 and y_true.shape[1] == 1):
        return y_true.flatten().astype(int)
    return np.argmax(y_true, axis=1).astype(int)


def _clean_coord(v: float) -> float:
    """Sanitize float coordinate for JSON compliance (handles inf and nan)."""
    if np.isinf(v):
        return 1.0 if v > 0 else 0.0
    if np.isnan(v):
        return 0.0
    return round(float(v), 5)


def _clean_metric(val: float | None) -> float | None:
    """Sanitize metric score for JSON compliance (handles inf and nan)."""
    if val is None or np.isnan(val) or np.isinf(val):
        return None
    return round(float(val), 5)


def _downsample_curve(
    x: np.ndarray, y: np.ndarray, thresholds: np.ndarray, max_points: int = 100
) -> tuple[list[float], list[float], list[float]]:
    """Downsample ROC curve coordinates to at most max_points, preserving endpoints."""
    n = len(x)
    if n <= max_points:
        return (
            [_clean_coord(v) for v in x],
            [_clean_coord(v) for v in y],
            [_clean_coord(v) for v in thresholds],
        )
    indices = np.unique(np.linspace(0, n - 1, max_points, dtype=int))
    return (
        [_clean_coord(x[i]) for i in indices],
        [_clean_coord(y[i]) for i in indices],
        [_clean_coord(thresholds[i]) for i in indices],
    )


def _downsample_pr_curve(
    precision: np.ndarray, recall: np.ndarray, thresholds: np.ndarray, max_points: int = 100
) -> tuple[list[float], list[float], list[float]]:
    """Downsample Precision-Recall curve coordinates to at most max_points, preserving endpoints."""
    n = len(precision)
    if n <= max_points:
        return (
            [_clean_coord(v) for v in precision],
            [_clean_coord(v) for v in recall],
            [_clean_coord(v) for v in thresholds],
        )
    indices = np.unique(np.linspace(0, n - 1, max_points, dtype=int))
    thresh_coords = (
        [_clean_coord(thresholds[min(i, len(thresholds) - 1)]) for i in indices] if len(thresholds) > 0 else []
    )
    return (
        [_clean_coord(precision[i]) for i in indices],
        [_clean_coord(recall[i]) for i in indices],
        thresh_coords,
    )


class AnalysisCache:
    """Manages caching of analysis results in training_job.analysis_cache JSON column.

    The analysis_cache column stores results keyed by analysis type:
    {
        "confusion_matrix": {...},
        "feature_importance": {...},
        "predictions": {...}
    }
    """

    @staticmethod
    def _load_fresh_job(job_id: str, session: Session, *, for_update: bool = False) -> TrainingJob | None:
        """Load ``TrainingJob`` bypassing any stale state in the session identity map."""
        stmt = select(TrainingJob).where(TrainingJob.id == job_id).execution_options(populate_existing=True)
        if for_update:
            stmt = stmt.with_for_update()
        return session.exec(stmt).first()

    def get_cached(self, job_id: str, analysis_type: str, session: Session) -> dict | None:
        """Returns cached analysis result or None if not cached.

        Args:
            job_id: Training job ID
            analysis_type: Type of analysis (confusion_matrix, feature_importance, predictions)
            session: Database session

        Returns:
            Cached result dict or None if not found
        """
        job = self._load_fresh_job(job_id, session)
        if not job or not job.analysis_cache:
            return None

        return job.analysis_cache.get(analysis_type)

    def update_cached(self, job_id: str, updates: dict[str, Any], session: Session) -> None:
        """Atomically merge ``updates`` into ``training_job.analysis_cache``."""
        if not updates:
            return

        with _cache_lock_for(job_id):
            job = self._load_fresh_job(job_id, session, for_update=True)
            if not job:
                logger.warning("Cannot cache analysis for non-existent job %s", job_id)
                return

            merged = dict(job.analysis_cache or {})
            merged.update(updates)
            job.analysis_cache = merged
            attributes.flag_modified(job, "analysis_cache")

            session.add(job)
            session.commit()
            logger.info("Cached %s analysis for job %s", ", ".join(sorted(updates)), job_id)

    def set_cached(self, job_id: str, analysis_type: str, result: dict, session: Session) -> None:
        """Stores analysis result in training_job.analysis_cache.

        Args:
            job_id: Training job ID
            analysis_type: Type of analysis (confusion_matrix, feature_importance, predictions)
            result: Analysis result to cache
            session: Database session
        """
        self.update_cached(job_id, {analysis_type: result}, session)

    def clear_cached(self, job_id: str, analysis_type: str, session: Session) -> None:
        """Removes an analysis entry from training_job.analysis_cache.

        Args:
            job_id: Training job ID
            analysis_type: Type of analysis to remove
            session: Database session
        """
        with _cache_lock_for(job_id):
            job = self._load_fresh_job(job_id, session, for_update=True)
            if not job or not job.analysis_cache or analysis_type not in job.analysis_cache:
                session.rollback()
                return

            updated = dict(job.analysis_cache)
            del updated[analysis_type]
            job.analysis_cache = updated
            attributes.flag_modified(job, "analysis_cache")
            session.add(job)
            session.commit()
            logger.info("Cleared %s from analysis cache for job %s", analysis_type, job_id)

    def claim_feature_importance(self, job_id: str, session: Session) -> tuple[str, dict | None]:
        """Atomically inspect or claim the feature-importance computation slot.

        Returns a ``(state, payload)`` tuple where ``state`` is one of:
        ``"cached"``, ``"failed"``, ``"computing"``, ``"started"``, or ``"missing"``.
        """
        with _cache_lock_for(job_id):
            job = self._load_fresh_job(job_id, session, for_update=True)
            if not job:
                session.rollback()
                return "missing", None

            cache = dict(job.analysis_cache or {})
            cached_result = cache.get("feature_importance")
            if cached_result:
                session.rollback()
                return "cached", cached_result

            sentinel = cache.get("feature_importance_status")
            if isinstance(sentinel, dict) and sentinel.get("status") == "failed":
                cache.pop("feature_importance_status", None)
                job.analysis_cache = cache
                attributes.flag_modified(job, "analysis_cache")
                session.add(job)
                session.commit()
                return "failed", None

            if isinstance(sentinel, dict) and sentinel.get("status") == "computing":
                session.rollback()
                return "computing", None

            cache["feature_importance_status"] = {"status": "computing"}
            job.analysis_cache = cache
            attributes.flag_modified(job, "analysis_cache")
            session.add(job)
            session.commit()
            return "started", None


def _extract_layer_bias(layer: Any) -> np.ndarray | None:
    """Return the layer's actual bias tensor as a numpy array, if present.

    Checks ``layer.bias`` (and ``layer.cell.bias`` for RNN wrappers such as
    LSTM/GRU) rather than assuming ``weights[1]`` is always a bias tensor.
    """
    for target in (layer, getattr(layer, "cell", None)):
        if target is None or not getattr(target, "use_bias", True):
            continue
        bias_var = getattr(target, "bias", None)
        if bias_var is not None:
            return bias_var.numpy() if hasattr(bias_var, "numpy") else np.asarray(bias_var)
    return None


class InterpretabilityService:
    """Computes interpretability analyses for trained models.

    Supports classification (confusion matrix, classification report),
    regression (residuals, MAE, MSE), and feature importance (permutation).
    All heavy computations run in thread pools via asyncio.to_thread.
    """

    def __init__(self):
        self.cache = AnalysisCache()

    @staticmethod
    def _get_session_engine(session: Session) -> Engine:
        bind = session.get_bind()
        return bind.engine if isinstance(bind, Connection) else bind

    @staticmethod
    def _run_sync_with_session(compute: Callable[..., Any], engine: Engine, *args: Any, **kwargs: Any) -> Any:
        with Session(bind=engine) as worker_session:
            return compute(*args, session=worker_session, **kwargs)

    async def _offload_sync_with_session(
        self, compute: Callable[..., Any], session: Session, *args: Any, **kwargs: Any
    ) -> Any:
        bind = session.get_bind()
        engine = bind.engine if isinstance(bind, Connection) else bind
        # Release the request session's pooled connection before the worker
        # checks out a dedicated session (skip when bound to an external
        # Connection so caller-managed transactions stay intact).
        if not isinstance(bind, Connection) and session.in_transaction():
            session.commit()
        return await asyncio.to_thread(self._run_sync_with_session, compute, engine, *args, **kwargs)

    # ------------------------------------------------------------------
    # Data loading helpers
    # ------------------------------------------------------------------

    def _resolve_image_dataset_params(self, image_properties: Any, model: Any) -> dict[str, Any]:
        """Resolve canonical image dataset parameters matching training configuration."""
        color_mode = image_properties.color_mode if image_properties and image_properties.color_mode else "rgb"
        img_dim = image_properties.image_size if image_properties and image_properties.image_size else 28
        batch_size_val = image_properties.batch_size if image_properties and image_properties.batch_size else 32
        effective_batch_size = model.batch_size if model.batch_size is not None else batch_size_val
        label_mode = image_properties.label_mode if image_properties and image_properties.label_mode else "categorical"
        training_split = model.training_split if model.training_split is not None else 80.0
        validation_split = max(0.01, min(0.99, 1.0 - (float(training_split) / 100.0)))
        return {
            "image_size": (img_dim, img_dim),
            "batch_size": effective_batch_size,
            "color_mode": color_mode,
            "label_mode": label_mode,
            "validation_split": validation_split,
        }

    def _load_image_test_dataset(self, job_id: str, session: Session) -> tuple[Any, list[str]]:
        """Loads test/validation tf.data.Dataset for an image classification job.

        Finds data_file via: training_job -> model_basic -> data_file
        Loads ImageProperties and builds image_dataset_from_directory for the validation
        subset using seed=123 matching model_run training parameters.

        Args:
            job_id: Training job ID
            session: Database session

        Returns:
            Tuple of (test_dataset, class_names)
        """
        import tensorflow as tf

        from app.models.data import DataFile, ImageProperties
        from app.models.ml import ModelBasic
        from app.models.training_job import TrainingJob
        from app.services.model_run import _helper_generate_file_location

        job = session.get(TrainingJob, job_id)
        if not job:
            raise ValueError(f"Training job not found: {job_id}")

        model = session.get(ModelBasic, job.model_id)
        if not model:
            raise ValueError(f"Model not found for job: {job_id}")

        if not model.file_id:
            raise ValueError(f"No dataset linked to model {model.model_name}")

        data_file = session.get(DataFile, model.file_id)
        if not data_file:
            raise ValueError(f"Data file not found for model {model.model_name}")

        if data_file.file_type != "zip":
            raise ValueError(f"Image dataset must be a ZIP archive, got '{data_file.file_type}'")

        directory = _helper_generate_file_location(session, file_id=model.file_id)
        if not Path(directory).is_dir():
            raise FileNotFoundError(f"Extracted image directory not found: {directory}")

        image_properties = session.get(ImageProperties, data_file.id)
        params = self._resolve_image_dataset_params(image_properties, model)

        test_data = tf.keras.utils.image_dataset_from_directory(
            directory,
            validation_split=params["validation_split"],
            subset="validation",
            seed=123,
            image_size=params["image_size"],
            batch_size=params["batch_size"],
            color_mode=params["color_mode"],
            label_mode=params["label_mode"],
        )
        class_names = list(test_data.class_names)
        return test_data, class_names

    @staticmethod
    def get_analysis_type(job_id: str, session: Session) -> str:
        """Return 'classification', 'regression', or 'image_classification' for a job."""
        from app.models.ml import ModelBasic
        from app.models.training_job import TrainingJob
        from app.shared.enums import ProblemType

        if not session:
            raise ValueError("Database session is required")

        job = session.get(TrainingJob, job_id)
        if not job:
            raise LookupError("Training job not found")

        model = session.get(ModelBasic, job.model_id) if job.model_id is not None else None
        if not model:
            raise LookupError("Model not found")

        type_map = {
            ProblemType.CLASSIFICATION: "classification",
            ProblemType.REGRESSION: "regression",
            ProblemType.IMAGE_CLASSIFICATION: "image_classification",
        }
        return type_map.get(model.model_type, "classification")

    def _load_keras_model(self, job_id: str) -> Any:
        """Load trained Keras model for ``job_id``, raising FileNotFoundError if absent."""
        import tensorflow as tf

        model_path = EXPORTS_BASE / job_id / "model.keras"
        try:
            return tf.keras.models.load_model(model_path)
        except FileNotFoundError:
            raise
        except ValueError as exc:
            # Keras 3 raises ValueError("File not found: filepath=...") when model.keras is missing.
            if not model_path.exists():
                raise FileNotFoundError(f"model.keras not found for job: {job_id}") from exc
            raise

    def _evaluate_model_on_test_data(
        self,
        job_id: str,
        session: Session,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], str]:
        """Evaluate the job's trained model on its holdout test dataset.

        Supports both tabular classification and image classification.

        Returns:
            Tuple of (y_true_classes, y_pred_classes, y_pred_probs, class_names, analysis_type)
        """
        model = self._load_keras_model(job_id)
        analysis_type = self.get_analysis_type(job_id, session)

        if analysis_type == "image_classification":
            test_dataset, class_names = self._load_image_test_dataset(job_id, session)
            # Collect predictions and labels in a single pass so tf.data shuffling
            # across separate iterations cannot misalign y_pred and y_true.
            y_pred_batches = []
            y_true_batches = []
            for x_batch, y_batch in test_dataset:
                y_pred_batches.append(np.asarray(model.predict(x_batch, verbose=0)))
                y_true_batches.append(y_batch.numpy() if hasattr(y_batch, "numpy") else np.asarray(y_batch))
            if not y_true_batches:
                raise ValueError("Validation image dataset yielded no samples")
            y_pred = np.concatenate(y_pred_batches, axis=0)
            y_pred_classes, y_pred_probs = _resolve_classification_predictions(y_pred)
            y_true = np.concatenate(y_true_batches, axis=0)
            y_true_classes = _resolve_ground_truth_classes(y_true)
        else:
            X_test, y_test, class_names = self._load_test_data(job_id, session)
            y_pred = model.predict(X_test, verbose=0)
            y_pred_classes, y_pred_probs = _resolve_classification_predictions(y_pred)
            y_true_classes = _resolve_ground_truth_classes(y_test)

        return y_true_classes, y_pred_classes, y_pred_probs, class_names, analysis_type

    def _load_split_dataset(
        self, job_id: str, session: Session, *, encode_categoricals: bool = False, require_non_empty_test: bool = False
    ) -> tuple[np.ndarray, np.ndarray, list[str], list[str], pd.DataFrame]:
        """Loads and prepares test split of the dataset used for a training job.

        Finds data_file via: training_job -> model_basic -> data_file.
        Applies same preprocessing used during training (dropna, shuffle random_state=42,
        deterministic split at training_split).

        Returns:
            Tuple of (X_test, y_test, class_names, feature_names, raw_test_df)
        """
        from app.config import get_settings
        from app.models.data import DataFile
        from app.models.ml import ModelBasic
        from app.models.training_job import TrainingJob

        job = session.get(TrainingJob, job_id)
        if not job:
            raise ValueError(f"Training job not found: {job_id}")

        model = session.get(ModelBasic, job.model_id)
        if not model:
            raise ValueError(f"Model not found for job: {job_id}")

        if not model.file_id:
            raise ValueError(f"No dataset linked to model {model.model_name}")

        data_file = session.get(DataFile, model.file_id)
        if not data_file:
            raise ValueError(f"Data file not found for model {model.model_name}")

        if data_file.file_type != "csv":
            raise ValueError(f"Analysis is only supported for tabular CSV datasets, but got '{data_file.file_type}'")

        upload_folder = get_settings().upload_folder
        file_path = f"{upload_folder}/{data_file.disk_name}"

        features = read_csv_cached(file_path)

        target_field = model.target_field
        if target_field not in features.columns:
            raise ValueError(f"Target field '{target_field}' not found in dataset")

        # Mirror model_run._prepare_training_data: drop rows with NaN or inf/-inf
        # before deterministic shuffling and splitting so test rows stay aligned.
        numeric_cols = features.select_dtypes(include=[np.number]).columns
        has_inf = (
            np.isinf(features[numeric_cols]).any(axis=1)
            if len(numeric_cols) > 0
            else pd.Series(False, index=features.index)
        )
        has_missing = features.isnull().any(axis=1)
        features = features[~(has_missing | has_inf)]
        features = features.sample(frac=1, random_state=42).reset_index(drop=True)

        training_split = model.training_split if model.training_split else 80
        split_index = int(len(features) * float(training_split) / 100)

        if require_non_empty_test and split_index >= len(features):
            raise ValueError(
                f"Training split of {training_split}% leaves no test samples in dataset with "
                f"{len(features)} usable rows."
            )

        raw_test_df = features.iloc[split_index:].copy().reset_index(drop=True)

        X = features.drop(target_field, axis=1)
        y = features[target_field]

        from app.shared.enums import ProblemType

        if model.model_type == ProblemType.REGRESSION:
            class_names = []
        elif not pd.api.types.is_numeric_dtype(y) or (job.hyperparams or {}).get("target_encoding") == "categorical":
            categorical_y = pd.Categorical(y)
            class_names = [str(c) for c in categorical_y.categories]
            y = categorical_y.codes
        else:
            # Jobs without target_encoding predate numeric-label encoding and
            # were trained with raw numeric targets.
            class_names = [str(c) for c in sorted(pd.unique(y).tolist())]

        if encode_categoricals:
            for col in X.columns:
                if not pd.api.types.is_numeric_dtype(X[col]):
                    X[col] = pd.Categorical(X[col]).codes

        feature_names = list(X.columns)
        X_test = X.iloc[split_index:].values.astype(np.float32)
        y_test = y.iloc[split_index:].values if hasattr(y, "iloc") else y[split_index:]

        return X_test, y_test, class_names, feature_names, raw_test_df

    def _load_test_data(self, job_id: str, session: Session) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Loads test split of dataset returning (X_test, y_test, class_names)."""
        X_test, y_test, class_names, _, _ = self._load_split_dataset(job_id, session, require_non_empty_test=True)
        return X_test, y_test, class_names

    def _load_test_data_with_features(self, job_id: str, session: Session) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Loads test split returning (X_test, y_test, feature_names)."""
        X_test, y_test, _, feature_names, _ = self._load_split_dataset(job_id, session, require_non_empty_test=True)
        return X_test, y_test, feature_names

    def _load_test_data_complete(
        self, job_id: str, session: Session
    ) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
        """Loads test split returning (X_test, y_test, class_names, feature_names)."""
        X_test, y_test, class_names, feature_names, _ = self._load_split_dataset(
            job_id, session, require_non_empty_test=True
        )
        return X_test, y_test, class_names, feature_names

    def _load_test_data_with_raw_features(
        self, job_id: str, session: Session
    ) -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame]:
        """Loads test split returning (X_test, y_test, class_names, raw_test_df) for fairness audit."""
        X_test, y_test, class_names, _, raw_test_df = self._load_split_dataset(
            job_id, session, encode_categoricals=True, require_non_empty_test=True
        )
        return X_test, y_test, class_names, raw_test_df

    # ------------------------------------------------------------------
    # Confusion matrix + classification report
    # ------------------------------------------------------------------

    async def compute_confusion_matrix_async(self, job_id: str, session: Session) -> dict:
        """Async wrapper — runs blocking sklearn computation in thread pool.

        Returns cached result if available.

        Args:
            job_id: Training job ID
            session: Database session

        Returns:
            Dictionary with confusion matrix and classification metrics
        """
        cache = self.cache.get_cached(job_id, "confusion_matrix", session)
        if cache:
            return cache

        result = await self._offload_sync_with_session(self._compute_confusion_matrix_sync, session, job_id)
        self.cache.set_cached(job_id, "confusion_matrix", result, session)
        return result

    def _compute_confusion_matrix_sync(self, job_id: str, session: Session) -> dict:
        """Compute confusion matrix and classification report (blocking).

        Loads the trained model from exports, runs predictions on the test split,
        and computes sklearn metrics. Supports tabular and image classification.

        Args:
            job_id: Training job ID
            session: Database session

        Returns:
            Dictionary with confusion_matrix, classification_report, class_names,
            overall_accuracy, n_samples, and analysis_type
        """
        y_true_classes, y_pred_classes, _, class_names, analysis_type = self._evaluate_model_on_test_data(
            job_id, session
        )

        job = session.get(TrainingJob, job_id)
        target_encoding = (job.hyperparams or {}).get("target_encoding") if job else None
        labels = list(range(len(class_names))) if class_names else None
        y_true_classes = np.asarray(y_true_classes).flatten()
        y_pred_classes = np.asarray(y_pred_classes).flatten()

        if class_names and target_encoding != "categorical":
            numeric_class_names: list[int | float] = []
            for name in class_names:
                try:
                    numeric_value = float(name)
                    numeric_class_names.append(int(numeric_value) if numeric_value.is_integer() else numeric_value)
                except (TypeError, ValueError):
                    numeric_class_names.clear()
                    break
            if numeric_class_names:
                labels = numeric_class_names

        if labels and labels != list(range(len(class_names))):
            observed_labels = np.concatenate([y_true_classes, y_pred_classes])
            if np.any(~np.isfinite(observed_labels.astype(float))) or np.any(
                np.asarray([label not in labels for label in observed_labels])
            ):
                raise ValueError(
                    f"Evaluated labels are inconsistent with {len(labels)} class names (valid labels: {labels})."
                )
        elif labels:
            observed_labels = np.concatenate([y_true_classes, y_pred_classes])
            if (
                not np.issubdtype(observed_labels.dtype, np.integer)
                or np.any(~np.isfinite(observed_labels.astype(float)))
                or np.any(observed_labels < 0)
                or np.any(observed_labels >= len(labels))
            ):
                raise ValueError(
                    f"Evaluated labels are inconsistent with {len(labels)} class names "
                    f"(valid index range: 0-{len(labels) - 1})."
                )

        cm = confusion_matrix(y_true_classes, y_pred_classes, labels=labels)
        report = classification_report(
            y_true_classes,
            y_pred_classes,
            labels=labels,
            target_names=class_names if class_names else None,
            output_dict=True,
            zero_division=0,
        )
        overall_accuracy = (
            float(report["accuracy"]) if "accuracy" in report else float(np.mean(y_true_classes == y_pred_classes))
        )

        return {
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
            "class_names": class_names,
            "overall_accuracy": overall_accuracy,
            "n_samples": len(y_true_classes),
            "analysis_type": analysis_type,
        }

    # ------------------------------------------------------------------
    # ROC and Precision-Recall curve analysis
    # ------------------------------------------------------------------

    async def compute_roc_curve_async(self, job_id: str, session: Session) -> dict:
        """Async wrapper — runs blocking sklearn ROC computation in thread pool.

        Returns cached result if available.

        Args:
            job_id: Training job ID
            session: Database session

        Returns:
            Dictionary with per-class ROC and PR curves, AUC scores, and macro averages.
        """
        cache = self.cache.get_cached(job_id, "roc_curve", session)
        if cache:
            return cache

        result = await self._offload_sync_with_session(self._compute_roc_curve_sync, session, job_id)
        self.cache.set_cached(job_id, "roc_curve", result, session)
        return result

    def _compute_roc_curve_sync(self, job_id: str, session: Session) -> dict:
        """Compute ROC and Precision-Recall curves and AUC metrics (blocking).

        Loads the trained model from exports, runs inference on the test split,
        and computes sklearn ROC, PR, and AUC scores with One-vs-Rest support.
        Supports tabular and image classification.

        Args:
            job_id: Training job ID
            session: Database session

        Returns:
            Dictionary containing per-class curves and AUC metrics.
        """
        y_true, _, y_pred_probs, class_names, analysis_type = self._evaluate_model_on_test_data(job_id, session)

        n_classes = len(class_names)
        is_binary = n_classes == 2 or (y_pred_probs.ndim == 2 and y_pred_probs.shape[1] == 2)

        classes_data = []
        class_roc_aucs: list[float] = []
        class_pr_aucs: list[float] = []

        for c in range(n_classes):
            y_binary = (y_true == c).astype(int)
            prob_c = (
                y_pred_probs[:, c]
                if (y_pred_probs.ndim == 2 and c < y_pred_probs.shape[1])
                else np.zeros_like(y_true, dtype=float)
            )

            # Defensive guard against single-class in test set split
            if len(np.unique(y_binary)) < 2:
                classes_data.append(
                    {
                        "class_index": c,
                        "class_name": class_names[c],
                        "insufficient_data": True,
                        "roc": {
                            "fpr": [],
                            "tpr": [],
                            "thresholds": [],
                            "auc": None,
                        },
                        "pr": {
                            "precision": [],
                            "recall": [],
                            "thresholds": [],
                            "auc": None,
                        },
                    }
                )
                continue

            # Compute ROC curve and AUC
            fpr, tpr, roc_thresh = roc_curve(y_binary, prob_c)
            roc_auc_val = _clean_metric(auc(fpr, tpr)) if len(fpr) > 1 else None
            if roc_auc_val is not None:
                class_roc_aucs.append(roc_auc_val)
            down_fpr, down_tpr, down_roc_thresh = _downsample_curve(fpr, tpr, roc_thresh, max_points=100)

            # Compute Precision-Recall curve and Average Precision (PR-AUC)
            prec, rec, pr_thresh = precision_recall_curve(y_binary, prob_c)
            pr_auc_val = _clean_metric(average_precision_score(y_binary, prob_c))
            if pr_auc_val is not None:
                class_pr_aucs.append(pr_auc_val)
            down_prec, down_rec, down_pr_thresh = _downsample_pr_curve(prec, rec, pr_thresh, max_points=100)

            classes_data.append(
                {
                    "class_index": c,
                    "class_name": class_names[c],
                    "insufficient_data": False,
                    "roc": {
                        "fpr": down_fpr,
                        "tpr": down_tpr,
                        "thresholds": down_roc_thresh,
                        "auc": roc_auc_val,
                    },
                    "pr": {
                        "precision": down_prec,
                        "recall": down_rec,
                        "thresholds": down_pr_thresh,
                        "auc": pr_auc_val,
                    },
                }
            )

        macro_roc_auc = _clean_metric(np.mean(class_roc_aucs)) if class_roc_aucs else None
        macro_pr_auc = _clean_metric(np.mean(class_pr_aucs)) if class_pr_aucs else None

        return {
            "classes": classes_data,
            "macro_roc_auc": macro_roc_auc,
            "macro_pr_auc": macro_pr_auc,
            "is_binary": is_binary,
            "class_names": class_names,
            "n_samples": len(y_true),
            "analysis_type": analysis_type,
        }

    # ------------------------------------------------------------------
    # Calibration Curve (Reliability Diagram)
    # ------------------------------------------------------------------

    async def compute_calibration_curve_async(self, job_id: str, session: Session, n_bins: int = 10) -> dict:
        """Async wrapper for probability calibration and reliability curve analysis.

        Returns cached result if available.

        Args:
            job_id: Training job ID
            session: Database session
            n_bins: Number of confidence bins (default: 10)

        Returns:
            Dictionary with per-class reliability curve points, Brier score, ECE, MCE,
            confidence histograms, and macro metrics.
        """
        cache_key = f"calibration_curve_{n_bins}"
        cache = self.cache.get_cached(job_id, cache_key, session)
        if cache:
            return cache

        result = await self._offload_sync_with_session(
            self._compute_calibration_curve_sync, session, job_id, n_bins=n_bins
        )
        self.cache.set_cached(job_id, cache_key, result, session)
        return result

    def _compute_calibration_curve_sync(self, job_id: str, session: Session, n_bins: int = 10) -> dict:
        """Compute reliability diagram, Brier score, ECE, and MCE (blocking).

        Supports tabular and image classification.

        Args:
            job_id: Training job ID
            session: Database session
            n_bins: Number of confidence bins (default: 10)

        Returns:
            Dictionary with per-class calibration metrics, curve points, and confidence histograms.
        """
        y_true, _, y_pred_probs, class_names, analysis_type = self._evaluate_model_on_test_data(job_id, session)

        n_classes = len(class_names)
        is_binary = n_classes == 2 or (y_pred_probs.ndim == 2 and y_pred_probs.shape[1] == 2)
        n_samples = len(y_true)

        classes_data = []
        class_brier_scores: list[float] = []
        class_eces: list[float] = []
        class_mces: list[float] = []

        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

        for c in range(n_classes):
            y_binary = (y_true == c).astype(int)
            prob_c = (
                y_pred_probs[:, c]
                if (y_pred_probs.ndim == 2 and c < y_pred_probs.shape[1])
                else np.zeros_like(y_true, dtype=float)
            )

            # Defensive guard against single-class in test set split
            if len(np.unique(y_binary)) < 2:
                classes_data.append(
                    {
                        "class_index": c,
                        "class_name": class_names[c],
                        "insufficient_data": True,
                        "brier_score": None,
                        "ece": None,
                        "mce": None,
                        "points": [],
                        "histogram": [],
                    }
                )
                continue

            # Brier Score Loss: mean squared error of predicted probabilities
            brier = float(brier_score_loss(y_binary, prob_c))
            class_brier_scores.append(brier)

            points = []
            histogram = []
            bin_errors: list[float] = []
            bin_weights: list[float] = []

            for b in range(n_bins):
                b_start = float(bin_edges[b])
                b_end = float(bin_edges[b + 1])
                is_last = b == n_bins - 1
                mask = (prob_c >= b_start) & (prob_c <= b_end) if is_last else (prob_c >= b_start) & (prob_c < b_end)
                count = int(np.sum(mask))
                label = f"{b_start:.1f} - {b_end:.1f}"

                histogram.append(
                    {
                        "bin_index": b,
                        "bin_start": round(b_start, 4),
                        "bin_end": round(b_end, 4),
                        "bin_label": label,
                        "count": count,
                        "frequency": round((count / n_samples), 4) if n_samples > 0 else 0.0,
                    }
                )

                if count > 0:
                    mean_pred = float(np.mean(prob_c[mask]))
                    frac_pos = float(np.mean(y_binary[mask]))
                    abs_diff = abs(frac_pos - mean_pred)
                    bin_errors.append(abs_diff)
                    bin_weights.append(count / n_samples)

                    rounded_mean_pred = round(mean_pred, 4)
                    rounded_frac_pos = round(frac_pos, 4)
                    points.append(
                        {
                            "bin_index": b,
                            "bin_label": label,
                            "mean_predicted": rounded_mean_pred,
                            "fraction_positives": rounded_frac_pos,
                            "count": count,
                            "error": round(abs(rounded_frac_pos - rounded_mean_pred), 4),
                        }
                    )
                else:
                    points.append(
                        {
                            "bin_index": b,
                            "bin_label": label,
                            "mean_predicted": round((b_start + b_end) / 2.0, 4),
                            "fraction_positives": None,
                            "count": 0,
                            "error": None,
                        }
                    )

            ece = float(np.sum(np.array(bin_errors) * np.array(bin_weights))) if bin_errors else 0.0
            mce = float(np.max(bin_errors)) if bin_errors else 0.0

            class_eces.append(ece)
            class_mces.append(mce)

            classes_data.append(
                {
                    "class_index": c,
                    "class_name": class_names[c],
                    "insufficient_data": False,
                    "brier_score": round(brier, 4),
                    "ece": round(ece, 4),
                    "mce": round(mce, 4),
                    "points": points,
                    "histogram": histogram,
                }
            )

        macro_brier = _clean_metric(round(float(np.mean(class_brier_scores)), 4)) if class_brier_scores else None
        macro_ece = _clean_metric(round(float(np.mean(class_eces)), 4)) if class_eces else None
        macro_mce = _clean_metric(round(float(np.mean(class_mces)), 4)) if class_mces else None

        return {
            "classes": classes_data,
            "macro_brier_score": macro_brier,
            "macro_ece": macro_ece,
            "macro_mce": macro_mce,
            "is_binary": is_binary,
            "class_names": class_names,
            "n_samples": n_samples,
            "n_bins": n_bins,
            "analysis_type": analysis_type,
        }

    # ------------------------------------------------------------------
    # Regression analysis
    # ------------------------------------------------------------------

    async def compute_regression_analysis_async(self, job_id: str, session: Session) -> dict:
        """Async wrapper for regression analysis.

        Returns cached result if available.

        Args:
            job_id: Training job ID
            session: Database session

        Returns:
            Dictionary with residuals, predictions, actuals, MAE, MSE
        """
        cache = self.cache.get_cached(job_id, "regression_analysis", session)
        if cache:
            return cache

        result = await self._offload_sync_with_session(self._compute_regression_analysis_sync, session, job_id)
        self.cache.set_cached(job_id, "regression_analysis", result, session)
        return result

    def _compute_regression_analysis_sync(self, job_id: str, session: Session) -> dict:
        """Compute regression analysis metrics (blocking).

        Args:
            job_id: Training job ID
            session: Database session

        Returns:
            Dictionary with residuals, y_pred, y_true, mae, mse, analysis_type
        """
        model = self._load_keras_model(job_id)

        X_test, y_test, _ = self._load_test_data(job_id, session)

        raw_pred = model.predict(X_test, verbose=0)
        # For regression models the output is (n_samples, 1) → flatten to 1D.
        # Guard against classification models used in regression context.
        if raw_pred.ndim == 2 and raw_pred.shape[1] == 1:
            y_pred = raw_pred.flatten()
        elif raw_pred.ndim == 2:
            # Multi-output: use first column as regression output
            y_pred = raw_pred[:, 0]
        else:
            y_pred = raw_pred.flatten()

        y_true = y_test.astype(float)
        # Ensure shapes match
        y_pred = y_pred[: len(y_true)]

        residuals = (y_pred - y_true).tolist()
        mae = float(mean_absolute_error(y_true, y_pred))
        mse = float(mean_squared_error(y_true, y_pred))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 and float(np.var(y_true)) > 0.0 else None

        return {
            "residuals": residuals,
            "y_pred": y_pred.tolist(),
            "y_true": y_true.tolist(),
            "mae": mae,
            "mse": mse,
            "rmse": rmse,
            "r2": r2,
            "analysis_type": "regression",
        }

    # ------------------------------------------------------------------
    # Permutation feature importance (202 polling pattern)
    # ------------------------------------------------------------------

    async def compute_feature_importance_async(
        self, job_id: str, session: Session, session_factory=None
    ) -> dict | None:
        """Returns None if computation is in progress (202 case).

        Returns dict if cached.
        Fires background asyncio.to_thread computation if not started.

        Args:
            job_id: Training job ID
            session: Database session

        Returns:
            Feature importance dict if cached/computed, None if still computing
        """
        state, payload = self.cache.claim_feature_importance(job_id, session)
        if state == "cached":
            return payload
        if state == "failed":
            raise RuntimeError("Feature importance computation failed")
        if state in ("computing", "missing"):
            return None

        # Fire background computation with task tracking
        task = asyncio.create_task(self._compute_and_cache_feature_importance(job_id, session_factory=session_factory))
        _feature_importance_tasks.add(task)
        task.add_done_callback(_feature_importance_tasks.discard)
        return None  # Will be 202

    async def _compute_and_cache_feature_importance(self, job_id: str, session_factory=None) -> None:
        """Background task that computes feature importance and caches the result.

        Uses session_factory (defaulting to get_session) to ensure safety after the HTTP
        request completes and closes the request-scoped session.
        """
        from app.database import get_session

        factory = session_factory or get_session

        try:
            result = await asyncio.to_thread(self._run_feature_importance_sync, job_id, factory)
            with factory() as session:
                self.cache.update_cached(
                    job_id,
                    {
                        "feature_importance": result,
                        "feature_importance_status": {"status": "completed"},
                    },
                    session,
                )
            logger.info("Feature importance computation completed for job %s", job_id)
        except Exception:
            logger.exception("Feature importance computation failed for job %s", job_id)
            try:
                with factory() as session:
                    self.cache.set_cached(job_id, "feature_importance_status", {"status": "failed"}, session)
            except Exception:
                logger.exception("Failed to mark feature importance status as failed for job %s", job_id)

    def _run_feature_importance_sync(self, job_id: str, factory=None) -> dict:
        """Thread helper to execute feature importance with a dedicated session."""
        from app.database import get_session

        f = factory or get_session
        with f() as session:
            return self._compute_feature_importance_sync(job_id, session)

    def _compute_feature_importance_sync(self, job_id: str, session: Session) -> dict:
        """Compute permutation feature importance (blocking).

        Guardrails:
        - Sample capped at min(1000, len(X_test))
        - Feature count capped at 20 (top by variance)

        Supports:
        - Classification models: accuracy-based scoring using ClassifierMixin
        - Regression models: MSE-based scoring (neg_mean_squared_error) using RegressorMixin

        Args:
            job_id: Training job ID
            session: Database session

        Returns:
            Dictionary with features, importances_mean, importances_std,
            n_samples_used, n_repeats, analysis_type
        """
        from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
        from sklearn.inspection import permutation_importance

        from app.models.ml import ModelBasic
        from app.models.training_job import TrainingJob
        from app.shared.enums import ProblemType

        job = session.get(TrainingJob, job_id)
        if not job:
            raise ValueError(f"Training job not found: {job_id}")

        model_basic = session.get(ModelBasic, job.model_id)
        if not model_basic:
            raise ValueError(f"Model not found for job: {job_id}")

        is_regression = model_basic.model_type == ProblemType.REGRESSION

        keras_model = self._load_keras_model(job_id)

        X_test, y_test, feature_names = self._load_test_data_with_features(job_id, session)

        # Guardrails
        MAX_SAMPLES = 1000
        MAX_FEATURES = 20
        n_samples = min(MAX_SAMPLES, len(X_test))
        X_sample = X_test[:n_samples]

        # NOTE: Do NOT slice X_sample columns before evaluating the Keras model!
        # The neural network expects its full input tensor shape.
        # Feature capping is applied to the output importances.
        if is_regression:
            y_sample = y_test[:n_samples].astype(float)
            if y_sample.ndim > 1:
                y_sample = y_sample.ravel()

            class _KerasRegressorWrapper(BaseEstimator, RegressorMixin):
                """Minimal sklearn wrapper around a trained Keras regression model."""

                def __init__(self, model):
                    self.model = model

                def fit(self, X, y=None):
                    return self  # Already trained

                def predict(self, X):
                    raw_pred = self.model.predict(X, verbose=0)
                    if raw_pred.ndim == 2 and raw_pred.shape[1] == 1:
                        return raw_pred.flatten()
                    elif raw_pred.ndim == 2:
                        return raw_pred[:, 0]
                    return raw_pred.flatten()

            estimator = _KerasRegressorWrapper(keras_model)
            scoring = "neg_mean_squared_error"
        else:
            y_sample = _resolve_ground_truth_classes(y_test[:n_samples])

            # Wrap Keras model in a sklearn-compatible estimator so
            # permutation_importance can call .predict() and .score()
            class _KerasEstimatorWrapper(BaseEstimator, ClassifierMixin):
                """Minimal sklearn wrapper around a trained Keras classification model."""

                def __init__(self, model):
                    self.model = model
                    self.classes_ = np.unique(y_sample)

                def fit(self, X, y=None):
                    return self  # Already trained

                def predict(self, X):
                    preds = self.model.predict(X, verbose=0)
                    pred_classes, _ = _resolve_classification_predictions(preds)
                    return pred_classes

            estimator = _KerasEstimatorWrapper(keras_model)
            scoring = "accuracy"

        result = permutation_importance(
            estimator,
            X_sample,
            y_sample,
            n_repeats=10,
            random_state=42,
            scoring=scoring,
        )

        importances_mean = np.nan_to_num(result.importances_mean)
        importances_std = np.nan_to_num(result.importances_std)

        if len(feature_names) > MAX_FEATURES:
            # Select top MAX_FEATURES by importance while preserving original feature order
            top_indices = np.argsort(importances_mean)[-MAX_FEATURES:]
            top_indices = np.sort(top_indices)  # Keep original order
            selected_features = [feature_names[i] for i in top_indices]
            selected_means = importances_mean[top_indices].tolist()
            selected_stds = importances_std[top_indices].tolist()
        else:
            selected_features = feature_names
            selected_means = importances_mean.tolist()
            selected_stds = importances_std.tolist()

        return {
            "features": selected_features,
            "importances_mean": selected_means,
            "importances_std": selected_stds,
            "analysis_type": "feature_importance",
            "n_samples_used": n_samples,
            "n_repeats": 10,
        }

    # ------------------------------------------------------------------
    # Predictions explorer (Week 10)
    # ------------------------------------------------------------------

    async def get_predictions_async(
        self, job_id: str, offset: int, limit: int, filter_correct: bool | None, session: Session
    ) -> dict:
        """Returns paginated predictions for the prediction explorer.

        Computes all predictions once and caches them. Subsequent calls
        serve from cache. This avoids running model.predict() on every
        page request.

        Args:
            job_id: Training job ID
            offset: Pagination offset (0-indexed)
            limit: Number of predictions to return per page
            filter_correct: Filter by correctness
                - True: only correct predictions
                - False: only incorrect predictions
                - None: all predictions
            session: Database session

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
                        "features": {"sepal_length": 5.1, "sepal_width": 3.5, ...},
                        "is_correct": true
                    },
                    ...
                ]
            }
        """
        # Check cache first
        cached = self.cache.get_cached(job_id, "predictions", session)
        if not cached:
            # Compute all predictions and cache (offload to thread pool)
            cached = await self._offload_sync_with_session(self._compute_all_predictions_sync, session, job_id)
            self.cache.set_cached(job_id, "predictions", cached, session)

        # Filter
        all_predictions = cached["predictions"]
        if filter_correct is True:
            filtered = [p for p in all_predictions if p["is_correct"]]
        elif filter_correct is False:
            filtered = [p for p in all_predictions if not p["is_correct"]]
        else:
            filtered = all_predictions

        # Paginate
        paginated = filtered[offset : offset + limit]

        return {
            "total": len(filtered),
            "offset": offset,
            "limit": limit,
            "predictions": paginated,
        }

    def _compute_all_predictions_sync(self, job_id: str, session: Session) -> dict:
        """Compute predictions for all test samples.

        Args:
            job_id: Training job ID
            session: Database session

        Returns:
            Dictionary with all predictions (not paginated)
        """
        model = self._load_keras_model(job_id)

        # Load test data with both class names and feature names in a single pass
        X_test, y_test, class_names, feature_names = self._load_test_data_complete(job_id, session)

        # Run predictions
        y_pred_raw = model.predict(X_test, verbose=0)
        y_pred_classes, y_pred_probs = _resolve_classification_predictions(y_pred_raw)
        y_true_classes = _resolve_ground_truth_classes(y_test)

        # Build prediction records
        predictions = []
        for i in range(len(X_test)):
            actual_class = int(y_true_classes[i])
            predicted_class = int(y_pred_classes[i])
            probabilities = y_pred_probs[i].tolist()
            confidence = float(max(probabilities))

            # Build feature dict
            features = {feature_names[j]: float(X_test[i][j]) for j in range(len(feature_names))}

            predictions.append(
                {
                    "index": i,
                    "actual_class": actual_class,
                    "actual_class_name": class_names[actual_class]
                    if actual_class < len(class_names)
                    else str(actual_class),
                    "predicted_class": predicted_class,
                    "predicted_class_name": class_names[predicted_class]
                    if predicted_class < len(class_names)
                    else str(predicted_class),
                    "confidence": confidence,
                    "probabilities": probabilities,
                    "features": features,
                    "is_correct": actual_class == predicted_class,
                }
            )

        # Sort by confidence DESC (most confident first)
        predictions.sort(key=lambda p: p["confidence"], reverse=True)

        return {"predictions": predictions}

    # ------------------------------------------------------------------
    # Algorithmic Fairness & Demographic Parity Diagnostics
    # ------------------------------------------------------------------

    async def compute_fairness_audit_async(
        self,
        job_id: str,
        sensitive_feature: str,
        privileged_group: str | None,
        session: Session,
        positive_label: str | None = None,
    ) -> dict:
        """Compute algorithmic fairness and demographic parity metrics (async)."""
        import hashlib

        key_raw = f"{sensitive_feature}:{privileged_group or 'auto'}:{positive_label or 'default'}"
        key_hash = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:16]
        cache_key = f"fairness_{key_hash}"
        cached = self.cache.get_cached(job_id, cache_key, session)
        if cached:
            return cached

        result = await self._offload_sync_with_session(
            self._compute_fairness_audit_sync,
            session,
            job_id,
            sensitive_feature,
            privileged_group,
            positive_label=positive_label,
        )
        self.cache.set_cached(job_id, cache_key, result, session)
        return result

    def _compute_fairness_audit_sync(
        self,
        job_id: str,
        sensitive_feature: str,
        privileged_group: str | None,
        session: Session,
        positive_label: str | None = None,
    ) -> dict:
        """Compute disparate impact and demographic disparity metrics (blocking)."""
        job = session.get(TrainingJob, job_id)
        if not job:
            raise ValueError(f"Training job not found: {job_id}")
        model_obj = session.get(ModelBasic, job.model_id)
        if model_obj and model_obj.target_field and sensitive_feature == model_obj.target_field:
            raise ValueError(f"Sensitive feature '{sensitive_feature}' cannot be the target column.")

        X_test, y_test, class_names, raw_test_df = self._load_test_data_with_raw_features(job_id, session)

        if len(class_names) != 2:
            raise ValueError("Fairness audit is currently supported only for binary classification models.")

        if sensitive_feature not in raw_test_df.columns:
            available = list(raw_test_df.columns)
            raise ValueError(f"Sensitive feature '{sensitive_feature}' not found in dataset. Available: {available}")

        model = self._load_keras_model(job_id)

        y_pred_raw = model.predict(X_test, verbose=0)
        y_pred_classes, _ = _resolve_classification_predictions(y_pred_raw)
        y_true_classes = _resolve_ground_truth_classes(y_test)

        groups = raw_test_df[sensitive_feature].astype(str).values
        unique_groups = sorted(list(set(groups)))

        if len(unique_groups) < 2:
            raise ValueError(
                f"Sensitive feature '{sensitive_feature}' has only 1 unique group ({unique_groups}). "
                "At least 2 groups are required for fairness comparison."
            )
        if len(unique_groups) > 30:
            raise ValueError(
                f"Sensitive feature '{sensitive_feature}' has {len(unique_groups)} unique values. "
                "Fairness audit requires categorical demographic attributes with at most 30 unique subgroups."
            )

        if positive_label is not None:
            if positive_label in class_names:
                pos_label = class_names.index(positive_label)
            else:
                raise ValueError(f"Positive label '{positive_label}' not found in class names: {class_names}")
        else:
            # Default positive outcome is class index 1 (second class) for binary classification
            pos_label = 1 if (1 in y_true_classes or len(class_names) == 2) else y_true_classes[0]

        group_metrics: dict[str, dict[str, Any]] = {}
        for g in unique_groups:
            mask = groups == g
            n_g = int(np.sum(mask))
            if n_g == 0:
                continue

            y_t_g = y_true_classes[mask]
            y_p_g = y_pred_classes[mask]

            pos_pred_count = int(np.sum(y_p_g == pos_label))
            selection_rate = float(pos_pred_count / n_g) if n_g > 0 else 0.0

            tp = int(np.sum((y_p_g == pos_label) & (y_t_g == pos_label)))
            fp = int(np.sum((y_p_g == pos_label) & (y_t_g != pos_label)))
            fn = int(np.sum((y_p_g != pos_label) & (y_t_g == pos_label)))
            tn = int(np.sum((y_p_g != pos_label) & (y_t_g != pos_label)))

            total_pos = tp + fn
            total_neg = tn + fp

            tpr = float(tp / total_pos) if total_pos > 0 else 0.0
            fpr = float(fp / total_neg) if total_neg > 0 else 0.0
            acc = float(np.mean(y_p_g == y_t_g)) if n_g > 0 else 0.0
            precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            f1 = float(2 * precision * tpr / (precision + tpr)) if (precision + tpr) > 0 else 0.0

            group_metrics[g] = {
                "group": g,
                "sample_count": n_g,
                "selection_rate": round(selection_rate, 4),
                "accuracy": round(acc, 4),
                "precision": round(precision, 4),
                "recall": round(tpr, 4),
                "f1_score": round(f1, 4),
                "true_positive_rate": round(tpr, 4),
                "false_positive_rate": round(fpr, 4),
            }

        # Resolve privileged group
        if privileged_group is not None:
            if privileged_group not in unique_groups:
                msg = (
                    f"Specified privileged group '{privileged_group}' not found in "
                    f"sensitive feature values: {unique_groups}"
                )
                raise ValueError(msg)
            priv_group = privileged_group
        else:
            priv_group = max(unique_groups, key=lambda g: group_metrics[g]["selection_rate"])

        priv_m = group_metrics[priv_group]
        priv_sr = priv_m["selection_rate"]
        priv_tpr = priv_m["true_positive_rate"]
        priv_fpr = priv_m["false_positive_rate"]

        disparities: dict[str, dict[str, Any]] = {}
        for g in unique_groups:
            if g == priv_group:
                continue
            gm = group_metrics[g]
            g_sr = gm["selection_rate"]
            g_tpr = gm["true_positive_rate"]
            g_fpr = gm["false_positive_rate"]

            dir_val = round(float(g_sr / priv_sr), 4) if priv_sr > 0 else (1.0 if g_sr == 0 else 0.0)
            dpd_val = round(float(g_sr - priv_sr), 4)
            eod_val = round(float(g_tpr - priv_tpr), 4)
            aod_val = round(float(0.5 * ((g_fpr - priv_fpr) + (g_tpr - priv_tpr))), 4)
            passes_80 = bool(dir_val >= 0.8)

            disparities[g] = {
                "group": g,
                "compared_to": priv_group,
                "disparate_impact_ratio": dir_val,
                "demographic_parity_difference": dpd_val,
                "equal_opportunity_difference": eod_val,
                "average_odds_difference": aod_val,
                "passes_80_percent_rule": passes_80,
            }

        all_pass = all(d["passes_80_percent_rule"] for d in disparities.values()) if disparities else True

        return {
            "job_id": job_id,
            "sensitive_feature": sensitive_feature,
            "privileged_group": priv_group,
            "group_metrics": group_metrics,
            "disparities": disparities,
            "overall_summary": {
                "compliant_with_80_percent_rule": all_pass,
                "groups_evaluated": len(unique_groups),
                "total_samples": len(y_true_classes),
            },
        }

    # ------------------------------------------------------------------
    # Layer-wise Weight & Activation Diagnostics
    # ------------------------------------------------------------------

    async def compute_layer_diagnostics_async(self, job_id: str, session: Session) -> dict:
        """Compute layer-wise weight statistics, sparsity, and health status (async)."""
        cached = self.cache.get_cached(job_id, "layer_diagnostics", session)
        if cached:
            return cached

        result = await self._offload_sync_with_session(self._compute_layer_diagnostics_sync, session, job_id)
        self.cache.set_cached(job_id, "layer_diagnostics", result, session)
        return result

    def _compute_layer_diagnostics_sync(self, job_id: str, session: Session) -> dict:
        """Analyze trainable weights for each layer in the trained model (blocking)."""
        model = self._load_keras_model(job_id)

        layers_diag: list[dict[str, Any]] = []
        total_parameters = 0
        healthy_count = 0
        has_critical = False
        has_warning = False

        for layer in model.layers:
            weights = layer.get_weights()
            if not weights:
                continue

            param_count = sum(int(wt.size) for wt in weights)
            total_parameters += param_count

            # Inspect all weight tensors (kernels, biases, extra tensors) consistently
            all_w = np.concatenate([wt.ravel() for wt in weights])
            has_non_finite = bool(np.any(~np.isfinite(all_w)))
            has_exploding = any(np.max(np.abs(wt)) > 100.0 for wt in weights if wt.size > 0)
            all_vanishing = all(np.linalg.norm(wt) < 1e-4 for wt in weights if wt.size > 0)

            dead_ratio = float(np.mean(np.abs(all_w) < 1e-6))
            l2_norm = float(np.linalg.norm(all_w))
            w_mean = float(np.mean(all_w))
            w_std = float(np.std(all_w))
            w_min = float(np.min(all_w))
            w_max = float(np.max(all_w))

            if has_non_finite:
                status = "NAN_OR_INF"
                has_critical = True
                histogram = []
            else:
                if all_vanishing:
                    status = "VANISHING_WEIGHTS"
                    has_warning = True
                elif has_exploding:
                    status = "EXPLODING_WEIGHTS"
                    has_warning = True
                elif dead_ratio > 0.8:
                    status = "HIGH_SPARSITY"
                    has_warning = True
                else:
                    status = "HEALTHY"
                    healthy_count += 1

                counts, bin_edges = np.histogram(all_w, bins=10)
                histogram = [
                    {
                        "bin_start": round(float(bin_edges[i]), 4),
                        "bin_end": round(float(bin_edges[i + 1]), 4),
                        "count": int(counts[i]),
                    }
                    for i in range(len(counts))
                ]

            layer_info: dict[str, Any] = {
                "layer_name": layer.name,
                "layer_type": layer.__class__.__name__,
                "shape": list(weights[0].shape),
                "param_count": param_count,
                "l2_norm": round(l2_norm, 4) if np.isfinite(l2_norm) else None,
                "mean": round(w_mean, 4) if np.isfinite(w_mean) else None,
                "std": round(w_std, 4) if np.isfinite(w_std) else None,
                "min": round(w_min, 4) if np.isfinite(w_min) else None,
                "max": round(w_max, 4) if np.isfinite(w_max) else None,
                "dead_weights_ratio": round(dead_ratio, 4) if np.isfinite(dead_ratio) else None,
                "status": status,
                "histogram": histogram,
            }

            bias_tensor = _extract_layer_bias(layer)
            if bias_tensor is not None:
                b = bias_tensor.flatten()
                bias_has_non_finite = np.any(np.isnan(b)) or np.any(np.isinf(b))
                layer_info["bias_l2_norm"] = round(float(np.linalg.norm(b)), 4) if not bias_has_non_finite else None
                layer_info["bias_mean"] = round(float(np.mean(b)), 4) if not bias_has_non_finite else None

            layers_diag.append(layer_info)

        overall_status = "CRITICAL" if has_critical else ("WARNING" if has_warning else "HEALTHY")

        return {
            "job_id": job_id,
            "overall_status": overall_status,
            "total_layers": len(layers_diag),
            "healthy_layers": healthy_count,
            "total_parameters": total_parameters,
            "layers": layers_diag,
        }

    # ------------------------------------------------------------------
    # Prediction Uncertainty and Entropy Analysis
    # ------------------------------------------------------------------

    _MAX_UNCERTAINTY_SAMPLES = 100
    _UNCERTAINTY_LOW_THRESHOLD = 0.33
    _UNCERTAINTY_HIGH_THRESHOLD = 0.67

    async def compute_prediction_uncertainty_async(self, job_id: str, session: Session) -> tuple[dict, bool]:
        """Async wrapper — runs prediction uncertainty and entropy computation in thread pool.

        Returns `(result, was_cached)` using the canonical 'uncertainty' cache key.
        """
        cache = self.cache.get_cached(job_id, "uncertainty", session)
        if cache:
            return cache, True

        result = await self._offload_sync_with_session(self._compute_prediction_uncertainty_sync, session, job_id)
        self.cache.set_cached(job_id, "uncertainty", result, session)
        return result, False

    def _compute_prediction_uncertainty_sync(self, job_id: str, session: Session) -> dict:
        """Compute Shannon entropy, margin uncertainty, least confidence, and distribution profile.

        Loads the trained model from exports, runs predictions on the test split,
        and computes prediction uncertainty metrics.
        """
        model = self._load_keras_model(job_id)

        X_test, y_test, class_names = self._load_test_data(job_id, session)
        if len(X_test) == 0:
            raise ValueError("Test partition contains no evaluation samples for uncertainty analysis")

        y_pred = model.predict(X_test, verbose=0)
        y_pred_arr = np.asarray(y_pred)
        if (
            y_pred_arr.ndim == 2
            and y_pred_arr.shape[1] > 1
            and np.all((y_pred_arr >= 0.0) & (y_pred_arr <= 1.0))
            and not np.allclose(y_pred_arr.sum(axis=1), 1.0, atol=0.05)
        ):
            raise ValueError(
                "Model outputs must form a valid probability distribution per sample "
                "(multi-label or unnormalized outputs are not supported for uncertainty analysis)"
            )

        y_pred_classes, y_pred_probs = _resolve_classification_predictions(y_pred)
        y_true_classes = _resolve_ground_truth_classes(y_test)

        # Ensure y_pred_probs is a valid 2D probability distribution with at least 2 classes
        if y_pred_probs.ndim == 1:
            p1 = np.clip(y_pred_probs, 0.0, 1.0)
            y_pred_probs = np.column_stack([1.0 - p1, p1])
        elif y_pred_probs.ndim == 2 and y_pred_probs.shape[1] == 1:
            p1 = np.clip(y_pred_probs[:, 0], 0.0, 1.0)
            y_pred_probs = np.column_stack([1.0 - p1, p1])

        # Reject multi-label sigmoid or unnormalized outputs whose rows do not sum to ~1.0
        if np.any((y_pred_probs < -1e-4) | (y_pred_probs > 1.0 + 1e-4)) or not np.allclose(
            y_pred_probs.sum(axis=1), 1.0, atol=0.05
        ):
            raise ValueError(
                "Model outputs must form a valid probability distribution per sample "
                "(multi-label or unnormalized outputs are not supported for uncertainty analysis)"
            )

        # Normalize row probabilities and clip non-negative for floating-point precision
        y_pred_probs = np.clip(y_pred_probs, 0.0, 1.0)
        row_sums = y_pred_probs.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1.0, row_sums)
        y_pred_probs = y_pred_probs / row_sums

        n_samples = len(y_true_classes)
        # Use probability distribution width as K
        num_classes = max(2, y_pred_probs.shape[1])
        if class_names and len(class_names) != y_pred_probs.shape[1]:
            logger.warning(
                "Prediction width (%d) differs from class_names length (%d) for job %s",
                y_pred_probs.shape[1],
                len(class_names),
                job_id,
            )

        # 1. Shannon Entropy: H(p) = -sum(p * log2(p + eps)) / log2(K)
        eps = 1e-12
        entropy_raw = -np.sum(y_pred_probs * np.log2(y_pred_probs + eps), axis=1)
        max_entropy = np.log2(num_classes) if num_classes > 1 else 1.0
        normalized_entropy = np.clip(entropy_raw / max_entropy, 0.0, 1.0)

        # 2. Margin Uncertainty: 1.0 - (p_top1 - p_top2)
        sorted_probs = np.sort(y_pred_probs, axis=1)
        top1 = sorted_probs[:, -1]
        top2 = sorted_probs[:, -2] if y_pred_probs.shape[1] > 1 else np.zeros_like(top1)
        margin_uncertainty = np.clip(1.0 - (top1 - top2), 0.0, 1.0)

        # 3. Least Confidence Uncertainty: (K / (K - 1)) * (1.0 - top1)
        scaling = (num_classes / (num_classes - 1)) if num_classes > 1 else 1.0
        least_confidence = np.clip(scaling * (1.0 - top1), 0.0, 1.0)

        # 4. Summary Statistics
        mean_entropy = _clean_metric(float(np.mean(normalized_entropy)))
        median_entropy = _clean_metric(float(np.median(normalized_entropy)))
        std_entropy = _clean_metric(float(np.std(normalized_entropy)))
        p90_entropy = _clean_metric(float(np.percentile(normalized_entropy, 90)))
        mean_margin = _clean_metric(float(np.mean(margin_uncertainty)))
        mean_least_conf = _clean_metric(float(np.mean(least_confidence)))

        # 5. Uncertainty Tiers: Low (<0.33), Moderate (0.33 to 0.67), High (>=0.67)
        low_count = int(np.sum(normalized_entropy < self._UNCERTAINTY_LOW_THRESHOLD))
        mod_count = int(
            np.sum(
                (normalized_entropy >= self._UNCERTAINTY_LOW_THRESHOLD)
                & (normalized_entropy < self._UNCERTAINTY_HIGH_THRESHOLD)
            )
        )
        high_count = int(np.sum(normalized_entropy >= self._UNCERTAINTY_HIGH_THRESHOLD))

        tiers = {
            "low": {
                "count": low_count,
                "percentage": _clean_metric(float(low_count / n_samples * 100)) if n_samples > 0 else 0.0,
            },
            "moderate": {
                "count": mod_count,
                "percentage": _clean_metric(float(mod_count / n_samples * 100)) if n_samples > 0 else 0.0,
            },
            "high": {
                "count": high_count,
                "percentage": _clean_metric(float(high_count / n_samples * 100)) if n_samples > 0 else 0.0,
            },
        }

        # 6. Distribution Histogram (10 bins from 0.0 to 1.0)
        counts, bin_edges = np.histogram(normalized_entropy, bins=10, range=(0.0, 1.0))
        histogram = [
            {
                "bin_start": _clean_coord(bin_edges[i]),
                "bin_end": _clean_coord(bin_edges[i + 1]),
                "count": int(counts[i]),
                "frequency": _clean_metric(float(counts[i] / n_samples)) if n_samples > 0 else 0.0,
            }
            for i in range(len(counts))
        ]

        # 7. Ranked Ambiguous / Uncertain Samples (capped at _MAX_UNCERTAINTY_SAMPLES)
        sorted_indices = np.argsort(-normalized_entropy)[: self._MAX_UNCERTAINTY_SAMPLES]
        ambiguous_samples = []
        for idx in sorted_indices:
            i = int(idx)
            pred_c = int(y_pred_classes[i])
            true_c = int(y_true_classes[i])
            ambiguous_samples.append(
                {
                    "sample_index": i,
                    "true_class": class_names[true_c] if true_c < len(class_names) else str(true_c),
                    "predicted_class": class_names[pred_c] if pred_c < len(class_names) else str(pred_c),
                    "predicted_probability": _clean_metric(float(top1[i])),
                    "second_probability": _clean_metric(float(top2[i])),
                    "entropy": _clean_metric(float(normalized_entropy[i])),
                    "margin_uncertainty": _clean_metric(float(margin_uncertainty[i])),
                    "is_correct": bool(pred_c == true_c),
                }
            )

        return {
            "summary": {
                "mean_entropy": mean_entropy,
                "median_entropy": median_entropy,
                "std_entropy": std_entropy,
                "p90_entropy": p90_entropy,
                "mean_margin_uncertainty": mean_margin,
                "mean_least_confidence": mean_least_conf,
            },
            "tiers": tiers,
            "histogram": histogram,
            "top_ambiguous_samples": ambiguous_samples,
            "n_samples": n_samples,
            "num_classes": num_classes,
            "class_names": class_names,
            "analysis_type": "classification",
        }
