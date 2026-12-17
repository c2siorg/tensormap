"""Tests for prediction uncertainty and entropy analysis endpoint."""

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

import numpy as np
import pytest
from sqlmodel import Session

from app.models.ml import ModelBasic
from app.models.training_job import TrainingJob, TrainingStatus
from app.services.interpretability import InterpretabilityService
from app.shared.enums import ProblemType
from tests.fixtures.create_test_model import create_test_training_job


@pytest.fixture
def export_dir(tmp_path):
    """Provide a temporary export directory."""
    return tmp_path / "exports"


@pytest.fixture
def trained_job(db_session: Session, export_dir: Path):
    """Create a completed training job with a trained 3-class model."""
    job_id, X_test, y_test, feature_names, model = create_test_training_job(
        session=db_session,
        export_dir=export_dir,
        model_name="test_clf_model",
        num_features=4,
        num_classes=3,
        epochs=5,
    )
    return {
        "job_id": job_id,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": feature_names,
        "class_names": [str(i) for i in range(3)],
        "model": model,
        "export_dir": export_dir,
    }


@pytest.fixture
def regression_job(db_session: Session):
    """Create a completed training job configured as regression."""
    model = ModelBasic(
        model_name="test_regression_model",
        model_type=ProblemType.REGRESSION,
        graph_ir={},
    )
    db_session.add(model)
    db_session.commit()
    db_session.refresh(model)

    job_id = str(uuid4())
    job = TrainingJob(
        id=job_id,
        model_id=model.id,
        status=TrainingStatus.COMPLETED,
        hyperparams={},
        started_at=datetime.now(UTC),
        completed_at=datetime.now(UTC),
    )
    db_session.add(job)
    db_session.commit()

    return job_id


@pytest.fixture
def pending_job(db_session: Session):
    """Create a pending (not completed) training job."""
    model = ModelBasic(model_name="test_pending_model", graph_ir={})
    db_session.add(model)
    db_session.commit()
    db_session.refresh(model)

    job_id = str(uuid4())
    job = TrainingJob(
        id=job_id,
        model_id=model.id,
        status=TrainingStatus.PENDING,
        hyperparams={},
    )
    db_session.add(job)
    db_session.commit()

    return job_id


class TestPredictionUncertainty:
    def test_compute_prediction_uncertainty_sync_3class(self, db_session: Session, trained_job):
        job_id = trained_job["job_id"]
        service = InterpretabilityService()

        with (
            patch.object(
                service,
                "_load_test_data",
                return_value=(trained_job["X_test"], trained_job["y_test"], trained_job["class_names"]),
            ),
            patch("app.services.interpretability.EXPORTS_BASE", trained_job["export_dir"]),
        ):
            result = service._compute_prediction_uncertainty_sync(job_id, db_session)

        assert result["analysis_type"] == "classification"
        assert result["n_samples"] > 0
        assert result["num_classes"] == 3
        assert len(result["class_names"]) == 3

        summary = result["summary"]
        assert 0.0 <= summary["mean_entropy"] <= 1.0
        assert 0.0 <= summary["median_entropy"] <= 1.0
        assert 0.0 <= summary["mean_margin_uncertainty"] <= 1.0
        assert 0.0 <= summary["mean_least_confidence"] <= 1.0

        tiers = result["tiers"]
        total_tier_samples = tiers["low"]["count"] + tiers["moderate"]["count"] + tiers["high"]["count"]
        assert total_tier_samples == result["n_samples"]

        assert len(result["histogram"]) == 10
        total_hist_count = sum(b["count"] for b in result["histogram"])
        assert total_hist_count == result["n_samples"]

        top_samples = result["top_ambiguous_samples"]
        assert len(top_samples) == result["n_samples"]
        entropies = [s["entropy"] for s in top_samples]
        assert entropies == sorted(entropies, reverse=True)

    def test_compute_prediction_uncertainty_binary_and_tier_boundaries(self, db_session: Session, trained_job):
        job_id = trained_job["job_id"]
        service = InterpretabilityService()

        # Synthetic 4 samples designed to hit low, moderate, and high boundary tiers
        mock_probs = np.array(
            [
                [1.0, 0.0],  # entropy = 0.0 -> low
                [0.9, 0.1],  # entropy ~ 0.469 -> moderate
                [0.7, 0.3],  # entropy ~ 0.881 -> high
                [0.5, 0.5],  # entropy = 1.0 -> high
            ]
        )
        mock_y = np.array([0, 0, 1, 1])
        mock_x = np.ones((4, 4), dtype=np.float32)

        mock_model = MagicMock()
        mock_model.predict.return_value = mock_probs

        with (
            patch.object(service, "_load_test_data", return_value=(mock_x, mock_y, ["neg", "pos"])),
            patch("tensorflow.keras.models.load_model", return_value=mock_model),
            patch("app.services.interpretability.EXPORTS_BASE", trained_job["export_dir"]),
        ):
            result = service._compute_prediction_uncertainty_sync(job_id, db_session)

        assert result["num_classes"] == 2
        assert result["n_samples"] == 4
        # First sample is completely certain
        assert result["top_ambiguous_samples"][-1]["entropy"] == pytest.approx(0.0, abs=1e-4)
        assert result["top_ambiguous_samples"][-1]["margin_uncertainty"] == pytest.approx(0.0, abs=1e-4)
        # Most ambiguous sample is uniform [0.5, 0.5]
        assert result["top_ambiguous_samples"][0]["entropy"] == pytest.approx(1.0, abs=1e-4)
        assert result["top_ambiguous_samples"][0]["margin_uncertainty"] == pytest.approx(1.0, abs=1e-4)

        tiers = result["tiers"]
        assert tiers["low"]["count"] == 1
        assert tiers["moderate"]["count"] == 1
        assert tiers["high"]["count"] == 2

    def test_empty_test_partition_raises_value_error(self, db_session: Session, trained_job):
        job_id = trained_job["job_id"]
        service = InterpretabilityService()

        empty_x = np.empty((0, 4), dtype=np.float32)
        empty_y = np.empty((0,), dtype=int)

        with (
            patch.object(service, "_load_test_data", return_value=(empty_x, empty_y, ["a", "b"])),
            patch("app.services.interpretability.EXPORTS_BASE", trained_job["export_dir"]),
            pytest.raises(ValueError, match="no evaluation samples"),
        ):
            service._compute_prediction_uncertainty_sync(job_id, db_session)

    @pytest.mark.asyncio
    async def test_compute_prediction_uncertainty_async_and_caching(self, db_session: Session, trained_job):
        job_id = trained_job["job_id"]
        service = InterpretabilityService()

        with (
            patch.object(
                service,
                "_load_test_data",
                return_value=(trained_job["X_test"], trained_job["y_test"], trained_job["class_names"]),
            ),
            patch("app.services.interpretability.EXPORTS_BASE", trained_job["export_dir"]),
        ):
            res1, cached1 = await service.compute_prediction_uncertainty_async(job_id, db_session)
            assert cached1 is False
            cached_val = service.cache.get_cached(job_id, "uncertainty", db_session)
            assert cached_val is not None
            assert cached_val["summary"] == res1["summary"]

            # Second call: returns cached without recomputation
            with patch.object(service, "_compute_prediction_uncertainty_sync") as mock_sync:
                res2, cached2 = await service.compute_prediction_uncertainty_async(job_id, db_session)
                mock_sync.assert_not_called()
                assert cached2 is True
                assert res2 == cached_val

    def test_uncertainty_endpoint_200_and_top_n_slicing(self, client, trained_job):
        job_id = trained_job["job_id"]

        with (
            patch(
                "app.routers.analysis._service._load_test_data",
                return_value=(trained_job["X_test"], trained_job["y_test"], trained_job["class_names"]),
            ),
            patch("app.services.interpretability.EXPORTS_BASE", trained_job["export_dir"]),
        ):
            response = client.get(f"/api/v1/model/analysis/{job_id}/uncertainty?top_n=3")

            assert response.status_code == 200
            body = response.json()
            assert body["cached"] is False
            assert "summary" in body
            assert "tiers" in body
            assert "histogram" in body
            assert len(body["top_ambiguous_samples"]) == 3

            # Calling with top_n > n_samples returns all samples from cache without error
            res_all = client.get(f"/api/v1/model/analysis/{job_id}/uncertainty?top_n=100")
            assert res_all.status_code == 200
            assert res_all.json()["cached"] is True
            assert len(res_all.json()["top_ambiguous_samples"]) <= 100

    def test_uncertainty_included_in_export(self, client, db_session: Session, trained_job):
        job_id = trained_job["job_id"]
        service = InterpretabilityService()

        # Seed the cache with uncertainty results
        with (
            patch.object(
                service,
                "_load_test_data",
                return_value=(trained_job["X_test"], trained_job["y_test"], trained_job["class_names"]),
            ),
            patch("app.services.interpretability.EXPORTS_BASE", trained_job["export_dir"]),
        ):
            sync_res = service._compute_prediction_uncertainty_sync(job_id, db_session)
            service.cache.set_cached(job_id, "uncertainty", sync_res, db_session)

        # Call export endpoint
        response = client.get(f"/api/v1/model/analysis/{job_id}/export?format=json")
        assert response.status_code == 200
        export_json = response.json()
        assert "results" in export_json
        assert "uncertainty" in export_json["results"]
        assert "summary" in export_json["results"]["uncertainty"]

    def test_uncertainty_endpoint_rejects_regression_model(self, client, regression_job):
        response = client.get(f"/api/v1/model/analysis/{regression_job}/uncertainty")
        assert response.status_code == 400
        assert "only available for classification" in response.json()["detail"]

    def test_uncertainty_endpoint_rejects_pending_job(self, client, pending_job):
        response = client.get(f"/api/v1/model/analysis/{pending_job}/uncertainty")
        assert response.status_code == 400
        assert "only available for completed jobs" in response.json()["detail"]

    def test_uncertainty_endpoint_nonexistent_job_404(self, client, db_session: Session):
        response = client.get("/api/v1/model/analysis/00000000-0000-0000-0000-000000000000/uncertainty")
        assert response.status_code == 404

    def test_multilabel_sigmoid_outputs_rejected(self, db_session: Session, trained_job):
        job_id = trained_job["job_id"]
        service = InterpretabilityService()

        # Multi-label sigmoid probabilities do not sum to ~1.0
        mock_probs = np.array([[0.85, 0.90, 0.75], [0.10, 0.15, 0.05]])
        mock_y = np.array([0, 1])
        mock_x = np.ones((2, 4), dtype=np.float32)

        mock_model = MagicMock()
        mock_model.predict.return_value = mock_probs

        with (
            patch.object(service, "_load_test_data", return_value=(mock_x, mock_y, ["a", "b", "c"])),
            patch("tensorflow.keras.models.load_model", return_value=mock_model),
            patch("app.services.interpretability.EXPORTS_BASE", trained_job["export_dir"]),
            pytest.raises(ValueError, match="valid probability distribution"),
        ):
            service._compute_prediction_uncertainty_sync(job_id, db_session)

    def test_top_ambiguous_samples_capped_at_100(self, db_session: Session, trained_job):
        job_id = trained_job["job_id"]
        service = InterpretabilityService()

        mock_probs = np.tile([0.7, 0.2, 0.1], (150, 1))
        mock_y = np.zeros(150, dtype=int)
        mock_x = np.ones((150, 4), dtype=np.float32)

        mock_model = MagicMock()
        mock_model.predict.return_value = mock_probs

        with (
            patch.object(service, "_load_test_data", return_value=(mock_x, mock_y, ["a", "b", "c"])),
            patch("tensorflow.keras.models.load_model", return_value=mock_model),
            patch("app.services.interpretability.EXPORTS_BASE", trained_job["export_dir"]),
        ):
            result = service._compute_prediction_uncertainty_sync(job_id, db_session)

        assert result["n_samples"] == 150
        assert len(result["top_ambiguous_samples"]) == 100

    def test_uncertainty_endpoint_rejects_image_classification(self, client, trained_job):
        job_id = trained_job["job_id"]
        with patch("app.routers.analysis.get_analysis_type", return_value="image_classification"):
            response = client.get(f"/api/v1/model/analysis/{job_id}/uncertainty")
        assert response.status_code == 400
        assert "image classification" in response.json()["detail"]

    def test_uncertainty_endpoint_missing_file_404_and_unexpected_500(self, client, trained_job):
        job_id = trained_job["job_id"]
        with patch("app.routers.analysis._service.compute_prediction_uncertainty_async", side_effect=FileNotFoundError):
            resp_404 = client.get(f"/api/v1/model/analysis/{job_id}/uncertainty")
        assert resp_404.status_code == 404

        with patch(
            "app.routers.analysis._service.compute_prediction_uncertainty_async",
            side_effect=RuntimeError("unexpected"),
        ):
            resp_500 = client.get(f"/api/v1/model/analysis/{job_id}/uncertainty")
        assert resp_500.status_code == 500

    def test_compute_prediction_uncertainty_sync_missing_model_raises_file_not_found(
        self, db_session: Session, tmp_path
    ):
        service = InterpretabilityService()
        with (
            patch("app.services.interpretability.EXPORTS_BASE", tmp_path),
            pytest.raises(FileNotFoundError, match="model.keras not found for job: missing-job"),
        ):
            service._compute_prediction_uncertainty_sync("missing-job", db_session)
