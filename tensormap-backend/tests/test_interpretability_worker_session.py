"""Tests verifying InterpretabilityService creates thread-local DB sessions in worker threads."""

import threading
from unittest.mock import MagicMock, patch

import pytest
from sqlmodel import Session, SQLModel, create_engine
from sqlmodel.pool import StaticPool

from app.models.training_job import TrainingJob, TrainingStatus
from app.services.interpretability import InterpretabilityService, _worker_session_factory


@pytest.fixture
def isolated_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        job = TrainingJob(id="job-thread-test", model_id=1, status=TrainingStatus.COMPLETED)
        session.add(job)
        session.commit()
        yield session
    SQLModel.metadata.drop_all(engine)
    engine.dispose()


class TestInterpretabilityWorkerSession:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("async_method", "sync_method", "extra_args", "extra_kwargs"),
        [
            ("compute_confusion_matrix_async", "_compute_confusion_matrix_sync", (), {}),
            ("compute_roc_curve_async", "_compute_roc_curve_sync", (), {}),
            ("compute_calibration_curve_async", "_compute_calibration_curve_sync", (), {"n_bins": 5}),
            ("compute_regression_analysis_async", "_compute_regression_analysis_sync", (), {}),
            ("get_predictions_async", "_compute_all_predictions_sync", (0, 10, None), {}),
            ("compute_fairness_audit_async", "_compute_fairness_audit_sync", ("gender", None), {}),
            ("compute_layer_diagnostics_async", "_compute_layer_diagnostics_sync", (), {}),
            ("compute_prediction_uncertainty_async", "_compute_prediction_uncertainty_sync", (), {}),
        ],
    )
    async def test_async_methods_use_thread_local_session(
        self,
        isolated_session: Session,
        async_method: str,
        sync_method: str,
        extra_args: tuple,
        extra_kwargs: dict,
    ):
        """Each async wrapper must pass a new Session to its sync worker, never the request session."""
        service = InterpretabilityService()
        main_tid = threading.get_ident()
        observed: dict[str, object] = {}

        def fake_sync(*args, **kwargs):
            worker_session = kwargs["session"]
            observed["tid"] = threading.get_ident()
            observed["session"] = worker_session
            observed["same_bind"] = worker_session.get_bind() is isolated_session.get_bind()
            if async_method == "get_predictions_async":
                return {"predictions": []}
            return {"ok": True}

        with patch.object(service, sync_method, side_effect=fake_sync):
            await getattr(service, async_method)(
                "job-thread-test",
                *extra_args,
                session=isolated_session,
                **extra_kwargs,
            )

        assert observed["tid"] != main_tid
        assert isinstance(observed["session"], Session)
        assert observed["session"] is not isolated_session
        assert observed["same_bind"] is True

    def test_worker_session_factory_falls_back_when_no_engine_bind(self, monkeypatch):
        """If session has no Engine bind, _worker_session_factory falls back to app.database.get_session."""
        monkeypatch.setenv("DATABASE_URL", "sqlite:///./test.db")
        monkeypatch.setenv("SECRET_KEY", "test-secret-key-for-testing-only")
        fake_session = MagicMock()
        fake_session.get_bind.return_value = None
        sentinel_factory = MagicMock()

        with patch("app.database.get_session", sentinel_factory):
            assert _worker_session_factory(fake_session) is sentinel_factory
