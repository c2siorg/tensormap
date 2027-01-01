"""Tests for AnalysisCache concurrency safety and confusion-matrix missing-class handling."""

import asyncio
import threading
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlmodel import Session, SQLModel

from app.database import get_db
from app.main import app
from app.models.data import DataFile
from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob, TrainingStatus
from app.services.interpretability import AnalysisCache, InterpretabilityService
from app.shared.enums import ProblemType


@pytest.fixture
def isolated_session_factory(tmp_path):
    """Return a thread-safe session factory backed by an isolated SQLite DB file."""
    db_path = tmp_path / "analysis_cache.db"
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    SQLModel.metadata.create_all(engine)

    def factory() -> Session:
        return Session(engine)

    yield factory
    engine.dispose()


def _seed_completed_job(
    factory, *, model_type: int = int(ProblemType.CLASSIFICATION), hyperparams: dict | None = None
) -> str:
    with factory() as session:
        model = ModelBasic(
            model_name=f"analysis_test_{uuid4().hex[:8]}",
            model_type=model_type,
            graph_ir={},
        )
        session.add(model)
        session.commit()
        session.refresh(model)

        job = TrainingJob(
            id=str(uuid4()),
            model_id=model.id,
            status=TrainingStatus.COMPLETED,
            hyperparams=hyperparams or {},
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
        )
        session.add(job)
        session.commit()
        session.refresh(job)
        return job.id


class TestAnalysisCacheConcurrency:
    def test_stale_identity_map_sessions_preserve_all_cached_keys(self, isolated_session_factory):
        job_id = _seed_completed_job(isolated_session_factory)
        cache = AnalysisCache()

        with isolated_session_factory() as session_a, isolated_session_factory() as session_b:
            # Both sessions load TrainingJob into their identity map before any write.
            assert cache.get_cached(job_id, "confusion_matrix", session_a) is None
            assert cache.get_cached(job_id, "roc_curve", session_b) is None

            cache.set_cached(job_id, "confusion_matrix", {"overall_accuracy": 0.9}, session_a)
            # Session B still holds the pre-write TrainingJob in its identity map;
            # writing roc_curve must merge rather than clobber confusion_matrix.
            cache.set_cached(job_id, "roc_curve", {"macro_roc_auc": 0.95}, session_b)

            # Session A's get_cached must also bypass its stale identity map.
            assert cache.get_cached(job_id, "roc_curve", session_a) == {"macro_roc_auc": 0.95}

        with isolated_session_factory() as verify_session:
            job = verify_session.get(TrainingJob, job_id)
            assert job.analysis_cache["confusion_matrix"] == {"overall_accuracy": 0.9}
            assert job.analysis_cache["roc_curve"] == {"macro_roc_auc": 0.95}

    def test_parallel_threads_writing_distinct_keys_lose_no_updates(self, isolated_session_factory):
        job_id = _seed_completed_job(isolated_session_factory)
        cache = AnalysisCache()
        keys = [
            "confusion_matrix",
            "roc_curve",
            "calibration_curve_10",
            "predictions",
            "layer_diagnostics",
            "regression_analysis",
        ]
        barrier = threading.Barrier(len(keys))
        errors: list[Exception] = []

        def _worker(key: str) -> None:
            try:
                with isolated_session_factory() as session:
                    # Pre-load stale state before synchronizing writes.
                    cache.get_cached(job_id, key, session)
                    barrier.wait(timeout=5)
                    cache.set_cached(job_id, key, {"key": key}, session)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(k,)) for k in keys]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert not errors
        with isolated_session_factory() as session:
            job = session.get(TrainingJob, job_id)
            assert set(job.analysis_cache.keys()) == set(keys)
            for k in keys:
                assert job.analysis_cache[k] == {"key": k}

    @pytest.mark.asyncio
    async def test_concurrent_async_analyses_preserve_both_cached_results(self, isolated_session_factory):
        job_id = _seed_completed_job(isolated_session_factory)
        service = InterpretabilityService()

        def _slow_cm(_jid, session=None):
            import time

            time.sleep(0.05)
            return {"confusion_matrix": [[2, 0], [0, 3]], "analysis_type": "classification"}

        def _slow_roc(_jid, session=None):
            import time

            time.sleep(0.02)
            return {"macro_roc_auc": 0.92, "analysis_type": "classification"}

        with (
            patch.object(service, "_compute_confusion_matrix_sync", side_effect=_slow_cm),
            patch.object(service, "_compute_roc_curve_sync", side_effect=_slow_roc),
            isolated_session_factory() as s1,
            isolated_session_factory() as s2,
        ):
            # Pre-populate both sessions' identity maps before concurrent execution.
            assert service.cache.get_cached(job_id, "confusion_matrix", s1) is None
            assert service.cache.get_cached(job_id, "roc_curve", s2) is None

            cm_res, roc_res = await asyncio.gather(
                service.compute_confusion_matrix_async(job_id, s1),
                service.compute_roc_curve_async(job_id, s2),
            )

        assert cm_res["confusion_matrix"] == [[2, 0], [0, 3]]
        assert roc_res["macro_roc_auc"] == 0.92

        with isolated_session_factory() as verify_session:
            job = verify_session.get(TrainingJob, job_id)
            assert job.analysis_cache["confusion_matrix"] == cm_res
            assert job.analysis_cache["roc_curve"] == roc_res

    @pytest.mark.asyncio
    async def test_concurrent_feature_importance_requests_spawn_single_background_task(self, isolated_session_factory):
        job_id = _seed_completed_job(isolated_session_factory)
        service = InterpretabilityService()
        call_count = 0

        def _fake_fi_sync(_jid, _factory):
            nonlocal call_count
            call_count += 1
            return {
                "features": ["f1", "f2"],
                "importances_mean": [0.3, 0.1],
                "importances_std": [0.01, 0.02],
                "analysis_type": "feature_importance",
                "n_samples_used": 10,
                "n_repeats": 10,
            }

        with (
            patch.object(service, "_run_feature_importance_sync", side_effect=_fake_fi_sync),
            isolated_session_factory() as s1,
            isolated_session_factory() as s2,
        ):
            r1, r2 = await asyncio.gather(
                service.compute_feature_importance_async(job_id, s1, session_factory=isolated_session_factory),
                service.compute_feature_importance_async(job_id, s2, session_factory=isolated_session_factory),
            )
            assert r1 is None
            assert r2 is None

            # Wait for the spawned background task to complete.
            from app.services.interpretability import _feature_importance_tasks

            if _feature_importance_tasks:
                await asyncio.gather(*list(_feature_importance_tasks))

        assert call_count == 1
        with isolated_session_factory() as verify_session:
            assert service.cache.get_cached(job_id, "feature_importance_status", verify_session) == {
                "status": "completed"
            }
            assert service.cache.get_cached(job_id, "feature_importance", verify_session)["features"] == ["f1", "f2"]


class TestNumericLabelAnalysisEncoding:
    def _seed_tabular_job(self, isolated_session_factory, tmp_path, *, hyperparams=None):
        disk_name = f"{uuid4().hex}.csv"
        pd.DataFrame({"feature": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "target": [1, 2, 3, 1, 2, 3]}).to_csv(
            tmp_path / disk_name, index=False
        )

        with isolated_session_factory() as session:
            data_file = DataFile(
                file_name=disk_name,
                file_type="csv",
                disk_name=disk_name,
            )
            session.add(data_file)
            session.commit()
            session.refresh(data_file)

            model = ModelBasic(
                model_name=f"numeric_label_{uuid4().hex[:8]}",
                model_type=ProblemType.CLASSIFICATION,
                file_id=data_file.id,
                target_field="target",
                training_split=50,
            )
            session.add(model)
            session.commit()
            session.refresh(model)

            job = TrainingJob(
                id=str(uuid4()),
                model_id=model.id,
                status=TrainingStatus.COMPLETED,
                hyperparams=hyperparams,
            )
            session.add(job)
            session.commit()
            session.refresh(job)
            return job.id

    def test_legacy_numeric_labels_keep_raw_values(self, isolated_session_factory, tmp_path):
        job_id = self._seed_tabular_job(isolated_session_factory, tmp_path, hyperparams=None)
        service = InterpretabilityService()

        with (
            patch(
                "app.config.get_settings",
                return_value=SimpleNamespace(upload_folder=str(tmp_path)),
            ),
            isolated_session_factory() as session,
        ):
            _, y_test, class_names, _, _ = service._load_split_dataset(job_id, session)

        assert set(np.unique(y_test).tolist()).issubset({1, 2, 3})
        assert class_names == ["1", "2", "3"]

    def test_categorical_numeric_labels_keep_dense_encoded_values(self, isolated_session_factory, tmp_path):
        job_id = self._seed_tabular_job(
            isolated_session_factory,
            tmp_path,
            hyperparams={"target_encoding": "categorical"},
        )
        service = InterpretabilityService()

        with (
            patch(
                "app.config.get_settings",
                return_value=SimpleNamespace(upload_folder=str(tmp_path)),
            ),
            isolated_session_factory() as session,
        ):
            _, y_test, class_names, _, _ = service._load_split_dataset(job_id, session)

        assert set(np.unique(y_test).tolist()).issubset({0, 1, 2})
        assert class_names == ["1", "2", "3"]


class TestConfusionMatrixMissingClasses:
    def test_evaluation_keeps_legacy_numeric_prediction_indices(self, isolated_session_factory):
        job_id = _seed_completed_job(isolated_session_factory)
        service = InterpretabilityService()
        model = SimpleNamespace(predict=lambda X, verbose: np.array([[0.9, 0.1, 0.0]]))

        with (
            patch("tensorflow.keras.models.load_model", return_value=model),
            patch.object(
                service,
                "_load_test_data",
                return_value=(np.zeros((1, 1)), np.array([1]), ["1", "2", "3"]),
            ),
            isolated_session_factory() as session,
        ):
            _, y_pred, _, _, _ = service._evaluate_model_on_test_data(job_id, session)

        assert y_pred.tolist() == [0]

    def test_categorical_numeric_names_keep_dense_label_space_with_missing_classes(self, isolated_session_factory):
        job_id = _seed_completed_job(isolated_session_factory, hyperparams={"target_encoding": "categorical"})
        service = InterpretabilityService()
        model = SimpleNamespace(predict=lambda X, verbose: np.array([[0.0, 0.9, 0.1], [0.0, 0.1, 0.9]]))

        with (
            isolated_session_factory() as session,
            patch("tensorflow.keras.models.load_model", return_value=model),
            patch.object(
                service,
                "_load_test_data",
                return_value=(np.zeros((2, 1)), np.array([1, 2]), ["1", "2", "3"]),
            ),
        ):
            result = service._compute_confusion_matrix_sync(job_id, session)

        assert result["confusion_matrix"] == [[0, 0, 0], [0, 1, 0], [0, 0, 1]]
        assert result["classification_report"]["1"]["support"] == 0.0
        assert result["classification_report"]["2"]["support"] == 1.0
        assert result["classification_report"]["3"]["support"] == 1.0

    def test_confusion_matrix_preserves_legacy_numeric_labels(self, isolated_session_factory):
        job_id = _seed_completed_job(isolated_session_factory)
        service = InterpretabilityService()

        with (
            patch.object(
                service,
                "_evaluate_model_on_test_data",
                return_value=(
                    np.array([1, 2, 3]),
                    np.array([1, 2, 3]),
                    np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
                    ["1", "2", "3"],
                    "classification",
                ),
            ),
            isolated_session_factory() as session,
        ):
            result = service._compute_confusion_matrix_sync(job_id, session)

        assert result["confusion_matrix"] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        assert result["class_names"] == ["1", "2", "3"]

    def test_confusion_matrix_rejects_out_of_range_observed_labels(self, isolated_session_factory):
        job_id = _seed_completed_job(isolated_session_factory)
        service = InterpretabilityService()

        with (
            patch.object(
                service,
                "_evaluate_model_on_test_data",
                return_value=(
                    np.array([0, 1]),
                    np.array([0, 3]),
                    np.array([[0.8, 0.2], [0.1, 0.9]]),
                    ["cat", "dog"],
                    "classification",
                ),
            ),
            isolated_session_factory() as session,
            pytest.raises(ValueError, match="inconsistent with 2 class names"),
        ):
            service._compute_confusion_matrix_sync(job_id, session)

    def test_confusion_matrix_succeeds_when_class_absent_from_test_split_and_predictions(
        self, isolated_session_factory
    ):
        job_id = _seed_completed_job(isolated_session_factory)
        service = InterpretabilityService()

        # 3 classes ["cat", "dog", "bird"], but test split only has class 0 and 2.
        y_true = np.array([0, 0, 2, 2])
        y_pred = np.array([0, 2, 2, 2])
        y_probs = np.array(
            [
                [0.9, 0.05, 0.05],
                [0.2, 0.1, 0.7],
                [0.1, 0.1, 0.8],
                [0.05, 0.05, 0.9],
            ]
        )
        class_names = ["cat", "dog", "bird"]

        with (
            patch.object(
                service,
                "_evaluate_model_on_test_data",
                return_value=(y_true, y_pred, y_probs, class_names, "classification"),
            ),
            isolated_session_factory() as session,
        ):
            result = service._compute_confusion_matrix_sync(job_id, session)

        assert result["confusion_matrix"] == [
            [1, 0, 1],
            [0, 0, 0],
            [0, 0, 2],
        ]
        assert result["class_names"] == ["cat", "dog", "bird"]
        assert result["overall_accuracy"] == pytest.approx(0.75)
        assert result["n_samples"] == 4
        assert set(class_names).issubset(result["classification_report"].keys())
        assert result["classification_report"]["dog"]["support"] == 0.0
        assert result["classification_report"]["dog"]["f1-score"] == 0.0

    def test_confusion_matrix_succeeds_when_only_one_class_present_in_binary_test_split(self, isolated_session_factory):
        job_id = _seed_completed_job(isolated_session_factory)
        service = InterpretabilityService()

        y_true = np.array([0, 0, 0])
        y_pred = np.array([0, 0, 0])
        y_probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.95, 0.05]])
        class_names = ["neg", "pos"]

        with (
            patch.object(
                service,
                "_evaluate_model_on_test_data",
                return_value=(y_true, y_pred, y_probs, class_names, "classification"),
            ),
            isolated_session_factory() as session,
        ):
            result = service._compute_confusion_matrix_sync(job_id, session)

        assert result["confusion_matrix"] == [[3, 0], [0, 0]]
        assert result["overall_accuracy"] == pytest.approx(1.0)
        assert result["classification_report"]["pos"]["support"] == 0.0

    def test_permutation_importance_keeps_prediction_indices_when_sample_lacks_class(self, isolated_session_factory):
        job_id = _seed_completed_job(isolated_session_factory)
        service = InterpretabilityService()
        model = SimpleNamespace(
            predict=lambda X, verbose: np.array([[0.0, 0.9, 0.1], [0.0, 0.1, 0.9], [0.0, 0.9, 0.1]])
        )

        def capture_predictions(estimator, X, y, **kwargs):
            assert y.tolist() == [0, 2, 0]
            assert estimator.predict(X).tolist() == [1, 2, 1]
            return SimpleNamespace(importances_mean=np.array([0.3]), importances_std=np.array([0.1]))

        with (
            isolated_session_factory() as session,
            patch("tensorflow.keras.models.load_model", return_value=model),
            patch.object(
                service,
                "_load_test_data_with_features",
                return_value=(np.zeros((3, 1)), np.array([0, 2, 0]), ["feature"]),
            ),
            patch("sklearn.inspection.permutation_importance", side_effect=capture_predictions),
        ):
            result = service._compute_feature_importance_sync(job_id, session)

        assert result["features"] == ["feature"]

    def test_confusion_matrix_endpoint_returns_200_with_missing_class(self, isolated_session_factory):
        job_id = _seed_completed_job(isolated_session_factory)

        def _override_db():
            with isolated_session_factory() as session:
                yield session

        app.dependency_overrides[get_db] = _override_db
        try:
            with (
                patch(
                    "app.routers.analysis._service._evaluate_model_on_test_data",
                    return_value=(
                        np.array([0, 2]),
                        np.array([0, 2]),
                        np.array([[0.9, 0.05, 0.05], [0.05, 0.05, 0.9]]),
                        ["a", "b", "c"],
                        "classification",
                    ),
                ),
                TestClient(app) as client,
            ):
                resp = client.get(f"/api/v1/model/analysis/{job_id}/confusion-matrix")
        finally:
            app.dependency_overrides.clear()

        assert resp.status_code == 200
        body = resp.json()
        assert body["confusion_matrix"] == [[1, 0, 0], [0, 0, 0], [0, 0, 1]]
        assert body["classification_report"]["b"]["support"] == 0.0
