from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from app.models.training_job import TrainingJob, TrainingStatus
from app.services.code_generation import CodeGenerationError
from app.services.deep_learning import get_code_service, run_code_service
from app.services.model_run import (
    ModelRunError,
    _build_optimizer,
    _helper_generate_file_location,
    _prepare_training_data,
    _run,
    _validate_training_params,
    model_run,
)
from app.shared.enums import ProblemType


def _make_model_config(problem_type: int = ProblemType.CLASSIFICATION) -> MagicMock:
    cfg = MagicMock()
    cfg.model_type = problem_type
    cfg.target_field = "label"
    cfg.file_id = "fake-file-uuid"
    cfg.training_split = 80
    cfg.optimizer = "adam"
    cfg.metric = "accuracy"
    cfg.epochs = 1
    cfg.batch_size = 32  # Must be a real int so _validate_training_params accepts it.
    cfg.learning_rate = None  # No saved learning rate: the optimizer default applies.
    cfg.loss = "sparse_categorical_crossentropy"
    return cfg


def _make_db(model_config: MagicMock) -> MagicMock:
    db = MagicMock()
    db.exec.return_value.first.return_value = model_config
    return db


class TestModelRunEmitsErrorOnFailure:
    def test_job_failure_emits_structured_status_envelope_to_job_room(self):
        session_context = MagicMock()
        session_context.__enter__.return_value = MagicMock()
        with (
            patch("app.services.model_run._run", side_effect=RuntimeError("training failed")),
            patch("app.services.training_service.make_session", return_value=session_context),
            patch("app.services.training_service.update_job_status") as update_status,
            patch("app.callbacks.metrics_callback.schedule_room_emit") as emit,
            pytest.raises(RuntimeError, match="training failed"),
        ):
            model_run("my_model", MagicMock(), loop=None, job_id="job-123")

        update_status.assert_called_once()
        assert update_status.call_args.kwargs["allowed_statuses"] == (
            TrainingStatus.PENDING,
            TrainingStatus.RUNNING,
        )
        args = emit.call_args.args
        event = args[3]
        assert args[2] == "job-123"
        assert event["version"] == 1
        assert event["type"] == "status"
        assert event["job_id"] == "job-123"
        assert event["status"] == "failed"
        assert event["error"] == "training failed"
        assert event["phase"] is None
        assert event["epoch"] is None
        assert event["batch"] is None
        assert event["steps"] is None
        assert event["timestamp"]

    def test_emits_socketio_error_when_csv_read_fails(self):
        cfg = _make_model_config(ProblemType.CLASSIFICATION)
        db = _make_db(cfg)
        with (
            patch("app.services.model_run._model_result") as mock_emit,
            patch(
                "app.services.model_run._helper_generate_file_location",
                return_value="/fake/path",
            ),
            patch(
                "app.services.model_run.read_csv_cached",
                side_effect=FileNotFoundError("data file missing"),
            ),
            pytest.raises(FileNotFoundError),
        ):
            model_run("my_model", db)
        error_calls = [c for c in mock_emit.call_args_list if c.args[1] == -1]
        assert len(error_calls) == 1

    def test_error_message_contains_exception_text(self):
        cfg = _make_model_config(ProblemType.CLASSIFICATION)
        db = _make_db(cfg)
        with (
            patch("app.services.model_run._model_result") as mock_emit,
            patch(
                "app.services.model_run._helper_generate_file_location",
                return_value="/fake/path",
            ),
            patch(
                "app.services.model_run.read_csv_cached",
                side_effect=ValueError("shape mismatch"),
            ),
            pytest.raises(ValueError),
        ):
            model_run("my_model", db)
        error_calls = [c for c in mock_emit.call_args_list if c.args[1] == -1]
        assert "shape mismatch" in error_calls[0].args[0]

    def test_exception_is_reraised_after_emit(self):
        cfg = _make_model_config(ProblemType.CLASSIFICATION)
        db = _make_db(cfg)
        with (
            patch("app.services.model_run._model_result"),
            patch(
                "app.services.model_run._helper_generate_file_location",
                return_value="/fake/path",
            ),
            patch("app.services.model_run.read_csv_cached", side_effect=RuntimeError("OOM")),
            pytest.raises(RuntimeError, match="OOM"),
        ):
            model_run("my_model", db)


class TestRunCodeServiceOnFailure:
    def test_returns_http_400_when_model_run_raises(self):
        db = MagicMock()
        with patch(
            "app.services.deep_learning.model_run",
            side_effect=RuntimeError("bad config"),
        ):
            _, status_code = run_code_service(db, "my_model")
        assert status_code == 400

    def test_response_body_has_success_false(self):
        db = MagicMock()
        with patch(
            "app.services.deep_learning.model_run",
            side_effect=RuntimeError("bad config"),
        ):
            result, _ = run_code_service(db, "my_model")
        assert result["success"] is False

    def test_returns_400_when_training_split_not_configured(self):
        db = MagicMock()
        model = MagicMock()
        model.file_id = "some-file-id"
        model.epochs = 10
        model.training_split = None
        db.exec.return_value.first.return_value = model

        result, status_code = run_code_service(db, "my_model")
        assert status_code == 400
        assert result["success"] is False
        assert "Training configuration not set" in result["message"]


class TestGetCodeServiceOnFailure:
    def test_returns_http_400_when_generate_code_raises_value_error(self):
        db = MagicMock()
        with patch("app.services.deep_learning.generate_code", side_effect=ValueError("file missing")):
            _, status_code = get_code_service(db, "my_model")

        assert status_code == 400

    def test_response_body_has_error_message_from_value_error(self):
        db = MagicMock()
        with patch("app.services.deep_learning.generate_code", side_effect=ValueError("file missing")):
            result, _ = get_code_service(db, "my_model")

        assert result["success"] is False
        assert result["message"] == "file missing"

    def test_returns_http_500_when_generate_code_raises_code_generation_error_with_500(self):
        db = MagicMock()
        with patch(
            "app.services.deep_learning.generate_code",
            side_effect=CodeGenerationError("Template rendering failed", 500),
        ):
            result, status_code = get_code_service(db, "my_model")

        assert status_code == 500
        assert result["success"] is False
        assert result["message"] == "Template rendering failed"

    def test_returns_http_404_when_generate_code_raises_code_generation_error_default(self):
        db = MagicMock()
        with patch(
            "app.services.deep_learning.generate_code",
            side_effect=CodeGenerationError("Model not found: my_model"),
        ):
            result, status_code = get_code_service(db, "my_model")

        assert status_code == 404
        assert result["success"] is False
        assert result["message"] == "Model not found: my_model"


class TestHelperGenerateFileLocation:
    def test_returns_path_with_disk_name(self):
        mock_file = MagicMock()
        mock_file.disk_name = "my_data_a1b2c3d4.csv"
        mock_file.file_type = "csv"
        db = MagicMock()
        db.exec.return_value.first.return_value = mock_file

        with patch("app.services.model_run.get_settings") as mock_settings:
            mock_settings.return_value.upload_folder = "/uploads"
            result = _helper_generate_file_location(db, file_id="some-uuid")

        assert result == "/uploads/my_data_a1b2c3d4.csv"

    def test_returns_path_for_zip_without_extension(self):
        mock_file = MagicMock()
        mock_file.disk_name = "images_a1b2c3d4.zip"
        mock_file.file_type = "zip"
        db = MagicMock()
        db.exec.return_value.first.return_value = mock_file

        with patch("app.services.model_run.get_settings") as mock_settings:
            mock_settings.return_value.upload_folder = "/uploads"
            result = _helper_generate_file_location(db, file_id="some-uuid")

        assert result == "/uploads/images_a1b2c3d4"

    def test_raises_error_when_file_not_found(self):
        db = MagicMock()
        db.exec.return_value.first.return_value = None

        with pytest.raises(ModelRunError, match="Dataset file not found"):
            _helper_generate_file_location(db, file_id="missing-uuid")


class TestValidateTrainingParams:
    def test_valid_parameters_pass(self):
        # Should not raise
        _validate_training_params(batch_size=32, epochs=10, training_split=80)
        _validate_training_params(batch_size=None, epochs=5, training_split=75.5)

    def test_missing_training_split_raises(self):
        with pytest.raises(ValueError, match="training_split must be specified"):
            _validate_training_params(batch_size=32, epochs=10, training_split=None)

    def test_missing_epochs_raises(self):
        with pytest.raises(ValueError, match="epochs must be a positive integer, got None"):
            _validate_training_params(batch_size=32, epochs=None, training_split=80)

    def test_invalid_epochs_raises(self):
        with pytest.raises(ValueError, match="epochs must be a positive integer, got 0"):
            _validate_training_params(batch_size=32, epochs=0, training_split=80)
        with pytest.raises(ValueError, match="epochs must be a positive integer, got -2"):
            _validate_training_params(batch_size=32, epochs=-2, training_split=80)

    def test_invalid_batch_size_raises(self):
        with pytest.raises(ValueError, match="batch_size must be a positive integer, got 0"):
            _validate_training_params(batch_size=0, epochs=5, training_split=80)
        with pytest.raises(ValueError, match="batch_size must be a positive integer, got 'large'"):
            _validate_training_params(batch_size="large", epochs=5, training_split=80)

    def test_invalid_training_split_range_raises(self):
        with pytest.raises(ValueError, match="training_split must be between 0 and 100"):
            _validate_training_params(batch_size=32, epochs=5, training_split=0)
        with pytest.raises(ValueError, match="training_split must be between 0 and 100"):
            _validate_training_params(batch_size=32, epochs=5, training_split=100)
        with pytest.raises(ValueError, match="training_split must be a number"):
            _validate_training_params(batch_size=32, epochs=5, training_split="invalid")


class TestBuildOptimizer:
    def test_default_returns_string_when_no_lr(self):
        assert _build_optimizer("adam", lr=None) == "adam"
        assert _build_optimizer("SGD", lr=None) == "sgd"
        assert _build_optimizer(None, lr=None) == "adam"

    def test_non_string_optimizer_fallback(self):
        mock_opt = MagicMock()
        assert _build_optimizer(mock_opt, lr=None) is mock_opt

    def test_build_with_custom_lr(self):
        import tensorflow as tf

        opt = _build_optimizer("adam", lr=0.005)
        assert isinstance(opt, tf.keras.optimizers.Optimizer)
        assert abs(float(opt.learning_rate.numpy()) - 0.005) < 1e-6


class TestRunHyperparameterOverrides:
    def test_run_uses_job_hyperparams_overrides(self):
        cfg = _make_model_config(ProblemType.CLASSIFICATION)
        cfg.epochs = 1
        cfg.batch_size = 32
        cfg.optimizer = "adam"

        job = TrainingJob(
            id="job-override-1",
            model_id=1,
            hyperparams={
                "epochs": 12,
                "batch_size": 64,
                "optimizer": "sgd",
                "lr": 0.02,
            },
        )

        db = MagicMock()
        db.exec.return_value.first.return_value = cfg
        db.get.return_value = job

        mock_model = MagicMock()
        mock_model.stop_training = False
        with (
            patch("app.services.model_run._build_training_callbacks", return_value=[]),
            patch("app.services.model_run._helper_generate_file_location", return_value="/fake/data.csv"),
            patch("app.services.model_run.read_csv_cached", return_value=MagicMock()),
            patch(
                "app.services.model_run._prepare_training_data",
                return_value=(MagicMock(), MagicMock(), MagicMock(), MagicMock()),
            ),
            patch("builtins.open", MagicMock()),
            patch("app.services.model_run.tf.keras.models.model_from_json", return_value=mock_model),
            patch("app.services.model_run._emits_logits", return_value=False),
        ):
            _run("my_model", db, job_id="job-override-1")

        # Verify model.compile used sgd with lr
        mock_model.compile.assert_called_once()
        compile_kwargs = mock_model.compile.call_args.kwargs
        compiled_optimizer = compile_kwargs["optimizer"]
        assert hasattr(compiled_optimizer, "learning_rate")
        assert abs(float(compiled_optimizer.learning_rate.numpy()) - 0.02) < 1e-6

        # Verify model.fit received overridden epochs and batch_size
        mock_model.fit.assert_called_once()
        fit_kwargs = mock_model.fit.call_args.kwargs
        assert fit_kwargs["epochs"] == 12
        assert fit_kwargs["batch_size"] == 64

    @staticmethod
    def _compiled_optimizer(cfg, hyperparams):
        job = TrainingJob(id="job-lr", model_id=1, hyperparams=hyperparams)
        db = MagicMock()
        db.exec.return_value.first.return_value = cfg
        db.get.return_value = job

        mock_model = MagicMock()
        mock_model.stop_training = False
        with (
            patch("app.services.model_run._build_training_callbacks", return_value=[]),
            patch("app.services.model_run._helper_generate_file_location", return_value="/fake/data.csv"),
            patch("app.services.model_run.pd.read_csv", return_value=MagicMock()),
            patch(
                "app.services.model_run._prepare_training_data",
                return_value=(MagicMock(), MagicMock(), MagicMock(), MagicMock()),
            ),
            patch("builtins.open", MagicMock()),
            patch("app.services.model_run.tf.keras.models.model_from_json", return_value=mock_model),
            patch("app.services.model_run._emits_logits", return_value=False),
        ):
            _run("my_model", db, job_id="job-lr")
        return mock_model.compile.call_args.kwargs["optimizer"]

    def test_run_uses_saved_learning_rate_when_job_has_none(self):
        cfg = _make_model_config(ProblemType.CLASSIFICATION)
        cfg.learning_rate = 0.03

        optimizer = self._compiled_optimizer(cfg, {"epochs": 1})

        assert abs(float(optimizer.learning_rate.numpy()) - 0.03) < 1e-6

    def test_job_learning_rate_overrides_saved_learning_rate(self):
        cfg = _make_model_config(ProblemType.CLASSIFICATION)
        cfg.learning_rate = 0.03

        optimizer = self._compiled_optimizer(cfg, {"epochs": 1, "lr": 0.004})

        assert abs(float(optimizer.learning_rate.numpy()) - 0.004) < 1e-6

    def test_run_keeps_optimizer_default_without_any_learning_rate(self):
        cfg = _make_model_config(ProblemType.CLASSIFICATION)

        optimizer = self._compiled_optimizer(cfg, {"epochs": 1})

        assert optimizer == "adam"


class TestImageClassCount:
    @pytest.mark.parametrize("empty_folder", [None, "dogs"])
    def test_image_run_requires_images_from_two_classes(self, tmp_path, empty_folder):
        (tmp_path / "pets").mkdir()
        (tmp_path / "pets" / "1.png").write_bytes(b"pngbytes")
        if empty_folder:
            (tmp_path / empty_folder).mkdir()
        db = _make_db(_make_model_config(ProblemType.IMAGE_CLASSIFICATION))

        with (
            patch("app.services.model_run._helper_generate_file_location", return_value=str(tmp_path)),
            patch("app.services.model_run.tf.keras.utils.image_dataset_from_directory") as mock_loader,
            pytest.raises(ModelRunError, match="at least two classes, but found: pets"),
        ):
            _run("test_model", db)

        mock_loader.assert_not_called()


class TestTabularValidationData:
    def test_tabular_model_run_passes_validation_data_to_fit(self):
        import pandas as pd

        cfg = _make_model_config(ProblemType.CLASSIFICATION)
        cfg.epochs = 3
        cfg.batch_size = 16

        mock_x_train = pd.DataFrame({"f1": [1.0, 2.0], "f2": [3.0, 4.0]})
        mock_y_train = pd.Series([0, 1])
        mock_x_test = pd.DataFrame({"f1": [5.0], "f2": [6.0]})
        mock_y_test = pd.Series([0])

        db = MagicMock()
        db.exec.return_value.first.return_value = cfg
        db.get.return_value = None

        mock_model = MagicMock()
        mock_model.stop_training = False
        with (
            patch("app.services.model_run._build_training_callbacks", return_value=[]),
            patch("app.services.model_run._helper_generate_file_location", return_value="/fake/data.csv"),
            patch("app.services.model_run.read_csv_cached", return_value=MagicMock()),
            patch(
                "app.services.model_run._prepare_training_data",
                return_value=(mock_x_train, mock_y_train, mock_x_test, mock_y_test),
            ),
            patch("builtins.open", MagicMock()),
            patch("app.services.model_run.tf.keras.models.model_from_json", return_value=mock_model),
            patch("app.services.model_run._emits_logits", return_value=False),
        ):
            _run("tabular_model", db, job_id=None)

        mock_model.fit.assert_called_once()
        fit_kwargs = mock_model.fit.call_args.kwargs
        assert fit_kwargs["validation_data"] == (mock_x_test, mock_y_test)
        mock_model.evaluate.assert_called_once_with(mock_x_test, mock_y_test, callbacks=[], verbose=0)

    def test_tabular_model_run_omits_validation_data_when_testing_data_is_empty(self):
        import pandas as pd

        cfg = _make_model_config(ProblemType.REGRESSION)
        cfg.epochs = 2

        mock_x_train = pd.DataFrame({"f1": [1.0, 2.0]})
        mock_y_train = pd.Series([10.0, 20.0])
        mock_x_test = pd.DataFrame({"f1": []})
        mock_y_test = pd.Series([], dtype="float64")

        db = MagicMock()
        db.exec.return_value.first.return_value = cfg
        db.get.return_value = None

        mock_model = MagicMock()
        mock_model.stop_training = False
        with (
            patch("app.services.model_run._build_training_callbacks", return_value=[]),
            patch("app.services.model_run._helper_generate_file_location", return_value="/fake/data.csv"),
            patch("app.services.model_run.read_csv_cached", return_value=MagicMock()),
            patch(
                "app.services.model_run._prepare_training_data",
                return_value=(mock_x_train, mock_y_train, mock_x_test, mock_y_test),
            ),
            patch("builtins.open", MagicMock()),
            patch("app.services.model_run.tf.keras.models.model_from_json", return_value=mock_model),
            patch("app.services.model_run._emits_logits", return_value=False),
        ):
            _run("tabular_empty_test", db, job_id=None)

        mock_model.fit.assert_called_once()
        fit_kwargs = mock_model.fit.call_args.kwargs
        assert fit_kwargs["validation_data"] is None
        mock_model.evaluate.assert_not_called()

    def test_custom_progress_bar_ignores_epoch_validation_events(self):
        from app.services.model_run import CustomProgressBar

        cb = CustomProgressBar()
        with patch("app.services.model_run._model_result") as mock_emit:
            cb.on_train_begin()
            # In-training validation callback events triggered by Keras during fit
            cb.on_test_begin()
            cb.on_test_end({"loss": 0.25, "accuracy": 0.9})
            assert mock_emit.call_count == 0

            # Training finishes
            cb.on_train_end()

            # Post-training evaluation triggered by model.evaluate()
            cb.on_test_begin()
            cb.on_test_end({"loss": 0.25, "accuracy": 0.9})

            calls = mock_emit.call_args_list
            assert len(calls) == 3
            assert calls[0].args == ("Evaluating...", 2)
            assert "Evaluation Results: Accuracy- 0.9000 Loss - 0.2500" in calls[1].args[0]
            assert calls[2].args == ("Finish", 4)

    def test_prepare_training_data_removes_infinite_and_nan_values(self):
        from app.services.model_run import _prepare_training_data

        df = pd.DataFrame(
            {
                "feat1": [1.0, 2.0, np.inf, 4.0, 5.0, 6.0],
                "feat2": [10.0, -np.inf, 30.0, np.nan, 50.0, 60.0],
                "target": [0, 1, 0, 1, 0, 1],
            }
        )

        with patch("app.services.model_run._model_result"):
            x_train, y_train, x_test, y_test = _prepare_training_data(df, "target", training_split=60)

        # Total 6 rows: row 1 has -inf, row 2 has inf, row 3 has nan ->
        # 3 rows dropped, 3 clean rows retained (rows 0, 4, 5)
        total_samples = len(x_train) + len(x_test)
        assert total_samples == 3
        # Ensure no infinite or NaN values exist in training and test splits
        assert np.isfinite(x_train.values).all()
        assert np.isfinite(x_test.values).all()
        assert len(y_train) == len(x_train)
        assert len(y_test) == len(x_test)


class TestPrepareTrainingDataBoundaryChecks:
    def test_prepare_training_data_raises_on_empty_dataset(self):
        df = pd.DataFrame({"feat": [None, None], "target": [1, 2]})
        with (
            patch("app.services.model_run._model_result"),
            pytest.raises(ValueError, match="No usable rows remaining in dataset"),
        ):
            _prepare_training_data(df, "target", training_split=80)

    def test_prepare_training_data_raises_on_zero_training_samples(self):
        # 5 rows with 5% split -> int(5 * 0.05) = 0 training samples
        df = pd.DataFrame({"feat": [1, 2, 3, 4, 5], "target": [0, 1, 0, 1, 0]})
        with (
            patch("app.services.model_run._model_result"),
            pytest.raises(ValueError, match="resulted in 0 training samples"),
        ):
            _prepare_training_data(df, "target", training_split=5)

    def test_prepare_training_data_allows_100_percent_split_without_evaluation_samples(self):
        df = pd.DataFrame({"feat": [1, 2, 3, 4], "target": [0, 1, 0, 1]})
        with patch("app.services.model_run._model_result"):
            x_tr, y_tr, x_te, y_te = _prepare_training_data(df, "target", training_split=100)
            assert len(x_tr) == 4
            assert len(x_te) == 0

        df_one = pd.DataFrame({"feat": [1], "target": [0]})
        with patch("app.services.model_run._model_result"):
            x_tr, y_tr, x_te, y_te = _prepare_training_data(df_one, "target", training_split=100)
            assert len(x_tr) == 1
            assert len(x_te) == 0

    @pytest.mark.parametrize("bad_split", [0, -10, 105])
    def test_prepare_training_data_rejects_out_of_range_split(self, bad_split):
        df = pd.DataFrame({"feat": [1, 2, 3, 4], "target": [0, 1, 0, 1]})
        with (
            patch("app.services.model_run._model_result"),
            pytest.raises(ValueError, match="Training split must be in"),
        ):
            _prepare_training_data(df, "target", training_split=bad_split)

    def test_interpretability_loaders_reject_empty_evaluation_split(self, tmp_path):
        from app.models.data import DataFile
        from app.models.ml import ModelBasic
        from app.services.interpretability import InterpretabilityService

        csv_path = tmp_path / "split100.csv"
        csv_path.write_text("f1,target\n1.0,0\n2.0,1\n3.0,0\n", encoding="utf-8")

        mock_job = MagicMock(spec=TrainingJob, model_id=1)
        mock_model = MagicMock(spec=ModelBasic, file_id=1, target_field="target", training_split=100, model_name="m")
        mock_file = MagicMock(spec=DataFile, file_type="csv", disk_name="split100.csv")

        mock_session = MagicMock()
        rows = {TrainingJob: mock_job, ModelBasic: mock_model, DataFile: mock_file}
        mock_session.get.side_effect = lambda model_cls, _id: rows[model_cls]

        service = InterpretabilityService()
        mock_settings = MagicMock(upload_folder=str(tmp_path))

        with patch("app.config.get_settings", return_value=mock_settings):
            with pytest.raises(ValueError, match="leaves no test samples"):
                service._load_test_data("job-1", mock_session)
            with pytest.raises(ValueError, match="leaves no test samples"):
                service._load_test_data_with_features("job-1", mock_session)
            with pytest.raises(ValueError, match="leaves no test samples"):
                service._load_test_data_complete("job-1", mock_session)
