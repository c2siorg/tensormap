"""Tests for the user-selectable loss function (Issue #142).

Covers the name-to-Keras mapping in model_run, the request schema validation,
and the problem-type default applied when a training config omits the loss.
"""

import uuid as uuid_pkg
from unittest.mock import MagicMock

import pytest
import tensorflow as tf
from pydantic import ValidationError

from app.models.ml import ModelBasic
from app.schemas.deep_learning import TrainingConfigRequest
from app.services.deep_learning import _default_loss, update_training_config_service
from app.services.model_run import _LOSS_CLASSES, _emits_logits, resolve_loss, resolve_metric
from app.shared.enums import LossFunction, ProblemType, losses_for_problem_type

EXPECTED_LOSS_CLASSES = {
    "sparse_categorical_crossentropy": tf.keras.losses.SparseCategoricalCrossentropy,
    "categorical_crossentropy": tf.keras.losses.CategoricalCrossentropy,
    "binary_crossentropy": tf.keras.losses.BinaryCrossentropy,
    "mean_squared_error": tf.keras.losses.MeanSquaredError,
    "mean_absolute_error": tf.keras.losses.MeanAbsoluteError,
    "huber": tf.keras.losses.Huber,
}


def _training_config(**overrides) -> dict:
    config = {
        "model_name": "my_model",
        "file_id": "0d2a3f1e-7c4b-4b2a-9f2e-1c3d4e5f6a7b",
        "target_field": "label",
        "training_split": 80,
        "problem_type_id": ProblemType.CLASSIFICATION,
        "optimizer": "adam",
        "metric": "accuracy",
        "epochs": 5,
    }
    config.update(overrides)
    if "metric" not in overrides and config.get("problem_type_id") == ProblemType.REGRESSION:
        config["metric"] = "mse"
    return config


def _model_with_output(activation) -> tf.keras.Model:
    return tf.keras.Sequential([tf.keras.Input(shape=(4,)), tf.keras.layers.Dense(3, activation=activation)])


# ---------------------------------------------------------------------------
# resolve_loss / _emits_logits
# ---------------------------------------------------------------------------


class TestResolveLoss:
    def test_mapping_covers_every_supported_name(self):
        assert set(_LOSS_CLASSES) == set(LossFunction) == set(EXPECTED_LOSS_CLASSES)

    @pytest.mark.parametrize(("name", "loss_cls"), EXPECTED_LOSS_CLASSES.items())
    def test_resolves_each_name_to_its_keras_loss(self, name, loss_cls):
        assert isinstance(resolve_loss(name, from_logits=True), loss_cls)

    @pytest.mark.parametrize(
        "name",
        ["sparse_categorical_crossentropy", "categorical_crossentropy", "binary_crossentropy"],
    )
    @pytest.mark.parametrize("from_logits", [True, False])
    def test_crossentropy_losses_take_from_logits(self, name, from_logits):
        assert resolve_loss(name, from_logits=from_logits).from_logits is from_logits

    @pytest.mark.parametrize("name", ["mse", "MeanSquaredError", "", None])
    def test_unknown_name_raises_instead_of_falling_back(self, name):
        with pytest.raises(ValueError, match="Unsupported loss function"):
            resolve_loss(name, from_logits=True)


class TestEmitsLogits:
    @pytest.mark.parametrize("activation", ["softmax", "sigmoid"])
    def test_false_when_output_layer_already_normalises(self, activation):
        assert _emits_logits(_model_with_output(activation)) is False

    @pytest.mark.parametrize("activation", [None, "linear", "relu"])
    def test_true_for_raw_outputs(self, activation):
        assert _emits_logits(_model_with_output(activation)) is True

    def test_false_for_standalone_softmax_layer(self):
        model = tf.keras.Sequential([tf.keras.Input(shape=(4,)), tf.keras.layers.Dense(3), tf.keras.layers.Softmax()])
        assert _emits_logits(model) is False


class TestResolveMetric:
    def test_binary_logits_are_cut_off_at_zero(self):
        """Logits of 0.3 and -0.3 mean classes 1 and 0, since sigmoid(0) is 0.5 (Issue #1026)."""
        model = tf.keras.Sequential(
            [tf.keras.Input(shape=(1,)), tf.keras.layers.Dense(1, kernel_initializer="ones", use_bias=False)]
        )
        metric = resolve_metric("accuracy", "binary_crossentropy", model)
        model.compile(loss=resolve_loss("binary_crossentropy", from_logits=True), metrics=[metric])

        results = model.evaluate(tf.constant([[0.3], [-0.3]]), tf.constant([[1.0], [0.0]]), verbose=0, return_dict=True)

        assert results["accuracy"] == 1.0

    @pytest.mark.parametrize(
        ("metric", "loss", "units", "activation"),
        [
            ("accuracy", "binary_crossentropy", 1, "sigmoid"),
            ("accuracy", "binary_crossentropy", 2, None),
            ("accuracy", "sparse_categorical_crossentropy", 3, None),
            ("mse", "mean_squared_error", 1, None),
        ],
    )
    def test_other_models_keep_the_configured_metric(self, metric, loss, units, activation):
        model = tf.keras.Sequential([tf.keras.Input(shape=(4,)), tf.keras.layers.Dense(units, activation=activation)])
        assert resolve_metric(metric, loss, model) == metric


# ---------------------------------------------------------------------------
# TrainingConfigRequest
# ---------------------------------------------------------------------------


class TestTrainingConfigRequestLoss:
    @pytest.mark.parametrize("name", list(EXPECTED_LOSS_CLASSES))
    def test_accepts_each_supported_name(self, name):
        request = TrainingConfigRequest(**_training_config(loss=name))
        assert request.loss == name

    def test_loss_is_optional(self):
        assert TrainingConfigRequest(**_training_config()).loss is None

    def test_rejects_unknown_name(self):
        with pytest.raises(ValidationError) as exc_info:
            TrainingConfigRequest(**_training_config(loss="mse"))
        (error,) = exc_info.value.errors()
        assert error["loc"] == ("loss",)
        assert "sparse_categorical_crossentropy" in error["msg"]


def test_training_config_endpoint_rejects_unknown_loss(client):
    resp = client.patch("/api/v1/model/training-config", json=_training_config(loss="mse"))
    assert resp.status_code == 422
    body = resp.json()
    assert body["success"] is False
    assert body["data"][0]["loc"] == ["body", "loss"]


# ---------------------------------------------------------------------------
# update_training_config_service
# ---------------------------------------------------------------------------


def _db_returning(model: ModelBasic) -> MagicMock:
    db = MagicMock()
    db.exec.return_value.first.return_value = model
    fake_file = MagicMock()
    fake_file.file_type = "csv"
    fake_file.columns = ["label", "feature1"]
    fake_file.project_id = None
    db.get.return_value = fake_file
    return db


class TestUpdateTrainingConfigServiceLoss:
    def test_persists_submitted_loss(self):
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)

        _, status = update_training_config_service(
            db, "my_model", _training_config(problem_type_id=ProblemType.REGRESSION, loss=LossFunction.HUBER)
        )

        assert status == 200
        assert model.loss == "huber"

    @pytest.mark.parametrize(
        ("problem_type", "loss"),
        [
            (ProblemType.CLASSIFICATION, LossFunction.MEAN_SQUARED_ERROR),
            (ProblemType.CLASSIFICATION, LossFunction.HUBER),
            (ProblemType.IMAGE_CLASSIFICATION, LossFunction.MEAN_ABSOLUTE_ERROR),
            (ProblemType.REGRESSION, LossFunction.SPARSE_CATEGORICAL_CROSSENTROPY),
            (ProblemType.REGRESSION, LossFunction.CATEGORICAL_CROSSENTROPY),
            (ProblemType.REGRESSION, LossFunction.BINARY_CROSSENTROPY),
        ],
    )
    def test_rejects_a_loss_that_does_not_fit_the_problem_type(self, problem_type, loss):
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)

        body, status = update_training_config_service(
            db, "my_model", _training_config(problem_type_id=problem_type, loss=loss)
        )

        assert status == 400
        assert loss.value in body["message"]
        assert "Choose one of" in body["message"]
        assert model.loss is None
        db.commit.assert_not_called()

    @pytest.mark.parametrize("problem_type", list(ProblemType))
    def test_every_problem_type_default_is_an_allowed_loss(self, problem_type):
        assert _default_loss(problem_type) in {x.value for x in losses_for_problem_type(problem_type)}

    @pytest.mark.parametrize(
        ("problem_type", "expected"),
        [
            (ProblemType.CLASSIFICATION, "sparse_categorical_crossentropy"),
            (ProblemType.IMAGE_CLASSIFICATION, "sparse_categorical_crossentropy"),
            (ProblemType.REGRESSION, "mean_squared_error"),
        ],
    )
    def test_defaults_from_problem_type_when_loss_omitted(self, problem_type, expected):
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)
        if problem_type == ProblemType.IMAGE_CLASSIFICATION:
            db.get.return_value.file_type = "zip"

        _, status = update_training_config_service(
            db, "my_model", _training_config(problem_type_id=problem_type, loss=None)
        )

        assert status == 200
        assert model.loss == expected


class TestTrainingConfigOptimizerMetricValidation:
    def test_schema_accepts_supported_optimizers_and_metrics(self):
        from app.shared.enums import Metric, Optimizer

        for opt in Optimizer:
            for met in Metric:
                req = TrainingConfigRequest(
                    model_name="my_model",
                    file_id="0d2a3f1e-7c4b-4b2a-9f2e-1c3d4e5f6a7b",
                    training_split=80,
                    problem_type_id=1,
                    optimizer=opt,
                    metric=met,
                    epochs=5,
                )
                assert req.optimizer == opt
                assert req.metric == met

    def test_schema_rejects_unsupported_optimizer(self):
        with pytest.raises(ValidationError) as exc:
            TrainingConfigRequest(
                model_name="my_model",
                file_id="0d2a3f1e-7c4b-4b2a-9f2e-1c3d4e5f6a7b",
                training_split=80,
                problem_type_id=1,
                optimizer="unsupported_optimizer",
                metric="accuracy",
                epochs=5,
            )
        assert "optimizer" in str(exc.value)

    def test_schema_rejects_unsupported_metric(self):
        with pytest.raises(ValidationError) as exc:
            TrainingConfigRequest(
                model_name="my_model",
                file_id="0d2a3f1e-7c4b-4b2a-9f2e-1c3d4e5f6a7b",
                training_split=80,
                problem_type_id=1,
                optimizer="adam",
                metric="unsupported_metric",
                epochs=5,
            )
        assert "metric" in str(exc.value)

    def test_service_rejects_unsupported_optimizer(self):
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)

        body, status = update_training_config_service(db, "my_model", _training_config(optimizer="fake_opt"))
        assert status == 400
        assert "Optimizer 'fake_opt' is not supported" in body["message"]

    def test_service_rejects_unsupported_metric(self):
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)

        body, status = update_training_config_service(db, "my_model", _training_config(metric="fake_metric"))
        assert status == 400
        assert "Metric 'fake_metric' is not supported" in body["message"]

    @pytest.mark.parametrize(
        ("problem_type", "metric"),
        [
            (ProblemType.CLASSIFICATION, "mse"),
            (ProblemType.IMAGE_CLASSIFICATION, "mse"),
            (ProblemType.REGRESSION, "accuracy"),
        ],
    )
    def test_service_rejects_incompatible_metric(self, problem_type, metric):
        db = _db_returning(ModelBasic(model_name="my_model"))
        config = _training_config(problem_type_id=problem_type, metric=metric)
        body, status = update_training_config_service(db, "my_model", config)
        assert status == 400
        assert f"Metric '{metric}' cannot be used" in body["message"]
        db.commit.assert_not_called()

    def test_service_rejects_unsupported_loss(self):
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)

        body, status = update_training_config_service(db, "my_model", _training_config(loss="fake_loss"))
        assert status == 400
        assert body["success"] is False
        assert "Loss 'fake_loss' is not supported" in body["message"]

    def test_service_rejects_missing_file_id(self):
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)
        db.get.return_value = None

        missing_id = uuid_pkg.uuid4()
        body, status = update_training_config_service(db, "my_model", _training_config(file_id=missing_id))
        assert status == 400
        assert body["success"] is False
        assert f"Dataset file with ID '{missing_id}' not found" in body["message"]

    def test_service_rejects_file_from_different_project(self):
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)
        fake_file = MagicMock()
        fake_file.project_id = uuid_pkg.uuid4()
        db.get.return_value = fake_file

        different_proj_id = uuid_pkg.uuid4()
        body, status = update_training_config_service(db, "my_model", _training_config(), project_id=different_proj_id)
        assert status == 400
        assert body["success"] is False
        assert "Dataset file does not belong to this project" in body["message"]

    def test_service_rejects_csv_dataset_for_image_classification(self):
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)
        fake_file = MagicMock()
        fake_file.file_type = "csv"
        fake_file.project_id = None
        db.get.return_value = fake_file

        body, status = update_training_config_service(
            db,
            "my_model",
            _training_config(
                problem_type_id=ProblemType.IMAGE_CLASSIFICATION,
                loss=LossFunction.SPARSE_CATEGORICAL_CROSSENTROPY,
            ),
        )
        assert status == 400
        assert body["success"] is False
        assert "Image classification requires a ZIP image archive" in body["message"]

    def test_service_rejects_zip_dataset_for_tabular_classification(self):
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)
        fake_file = MagicMock()
        fake_file.file_type = "zip"
        fake_file.project_id = None
        db.get.return_value = fake_file

        body, status = update_training_config_service(
            db,
            "my_model",
            _training_config(
                problem_type_id=ProblemType.CLASSIFICATION,
            ),
        )
        assert status == 400
        assert body["success"] is False
        assert "Tabular models require a CSV dataset" in body["message"]

    def test_service_rejects_missing_file_type(self):
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)
        fake_file = MagicMock()
        fake_file.file_type = None
        fake_file.project_id = None
        db.get.return_value = fake_file

        body, status = update_training_config_service(
            db,
            "my_model",
            _training_config(
                problem_type_id=ProblemType.CLASSIFICATION,
            ),
        )
        assert status == 400
        assert body["success"] is False
        assert "invalid or missing file type" in body["message"]

    @pytest.mark.parametrize("bad_target", [None, "", "   "])
    def test_service_rejects_missing_or_blank_target_for_tabular(self, bad_target):
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)
        fake_file = MagicMock()
        fake_file.file_type = "csv"
        fake_file.project_id = None
        db.get.return_value = fake_file

        body, status = update_training_config_service(
            db,
            "my_model",
            _training_config(
                problem_type_id=ProblemType.CLASSIFICATION,
                target_field=bad_target,
            ),
        )
        assert status == 400
        assert body["success"] is False
        assert "Target field is required for tabular datasets" in body["message"]

    def test_service_allows_saving_when_columns_metadata_is_none(self):
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)
        fake_file = MagicMock()
        fake_file.file_type = "csv"
        fake_file.columns = None
        fake_file.project_id = None
        db.get.return_value = fake_file

        body, status = update_training_config_service(
            db,
            "my_model",
            _training_config(
                problem_type_id=ProblemType.CLASSIFICATION,
                target_field="label",
            ),
        )
        assert status == 200
        assert body["success"] is True
        assert model.target_field == "label"

    @pytest.mark.parametrize("columns", [None, ["feature1", "label"]])
    def test_service_strips_padded_target_field(self, columns):
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)
        fake_file = MagicMock()
        fake_file.file_type = "csv"
        fake_file.columns = columns
        fake_file.project_id = None
        db.get.return_value = fake_file

        body, status = update_training_config_service(
            db,
            "my_model",
            _training_config(problem_type_id=ProblemType.CLASSIFICATION, target_field="  label  "),
        )
        assert status == 200, body
        assert model.target_field == "label"

    @pytest.mark.parametrize("target", [" label", " y"])
    def test_service_keeps_target_matching_padded_column(self, target):
        # pandas keeps the space in a header like "x, y, label".
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)
        fake_file = MagicMock()
        fake_file.file_type = "csv"
        fake_file.columns = ["x", " y", " label"]
        fake_file.project_id = None
        db.get.return_value = fake_file

        body, status = update_training_config_service(
            db,
            "my_model",
            _training_config(problem_type_id=ProblemType.CLASSIFICATION, target_field=target),
        )
        assert status == 200, body
        assert model.target_field == target

    def test_service_rejects_target_field_not_in_dataset_columns(self):
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)
        fake_file = MagicMock()
        fake_file.file_type = "csv"
        fake_file.columns = ["feature1", "feature2", "label"]
        fake_file.project_id = None
        db.get.return_value = fake_file

        body, status = update_training_config_service(
            db,
            "my_model",
            _training_config(
                problem_type_id=ProblemType.CLASSIFICATION,
                target_field="nonexistent_column",
            ),
        )
        assert status == 400
        assert body["success"] is False
        assert "Target field 'nonexistent_column' not found in dataset columns" in body["message"]

    def test_service_rejects_mismatched_whitespace_in_target_field(self):
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)
        fake_file = MagicMock()
        fake_file.file_type = "csv"
        fake_file.columns = ["feature1", "feature2", "  label  "]
        fake_file.project_id = None
        db.get.return_value = fake_file

        body, status = update_training_config_service(
            db,
            "my_model",
            _training_config(
                problem_type_id=ProblemType.CLASSIFICATION,
                target_field="label",
            ),
        )
        assert status == 400
        assert body["success"] is False
        assert "Target field 'label' not found in dataset columns" in body["message"]

    def test_service_allows_saving_when_columns_metadata_empty(self):
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)
        fake_file = MagicMock()
        fake_file.file_type = "csv"
        fake_file.columns = []
        fake_file.project_id = None
        db.get.return_value = fake_file

        body, status = update_training_config_service(
            db,
            "my_model",
            _training_config(
                problem_type_id=ProblemType.CLASSIFICATION,
                target_field="label",
                batch_size=None,
            ),
        )
        assert status == 200
        assert body["success"] is True
        assert model.target_field == "label"
        assert model.batch_size == 32

    @pytest.mark.parametrize(
        ("bad_split", "expected_msg"),
        [
            (0, "training_split must be between 0 and 100"),
            (-10, "training_split must be between 0 and 100"),
            (100, "training_split must be between 0 and 100"),
            (150, "training_split must be between 0 and 100"),
            ("abc", "training_split must be a number"),
            ("nan", "training_split must be between 0 and 100"),
            ("inf", "training_split must be between 0 and 100"),
            ("-inf", "training_split must be between 0 and 100"),
            (True, "Training split is required and must be a valid number"),
            (False, "Training split is required and must be a valid number"),
            (None, "Training split is required and must be a valid number"),
        ],
    )
    def test_service_rejects_invalid_training_split(self, bad_split, expected_msg):
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)
        fake_file = MagicMock()
        fake_file.file_type = "csv"
        fake_file.columns = ["a", "b", "label"]
        fake_file.project_id = None
        db.get.return_value = fake_file

        body, status = update_training_config_service(
            db,
            "my_model",
            _training_config(
                training_split=bad_split,
            ),
        )
        assert status == 400
        assert body["success"] is False
        assert expected_msg in body["message"]

    @pytest.mark.parametrize(
        ("bad_epochs", "expected_msg"),
        [
            (0, "epochs must be a positive integer"),
            (-1, "epochs must be a positive integer"),
            ("abc", "epochs must be an integer"),
            (3.7, "epochs must be an integer"),
            ("3.7", "epochs must be an integer"),
            (True, "epochs must be a positive integer"),
            (False, "epochs must be a positive integer"),
            (None, "epochs is required"),
        ],
    )
    def test_service_rejects_invalid_epochs(self, bad_epochs, expected_msg):
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)
        fake_file = MagicMock()
        fake_file.file_type = "csv"
        fake_file.columns = ["a", "b", "label"]
        fake_file.project_id = None
        db.get.return_value = fake_file

        body, status = update_training_config_service(
            db,
            "my_model",
            _training_config(
                epochs=bad_epochs,
            ),
        )
        assert status == 400
        assert body["success"] is False
        assert expected_msg in body["message"]

    @pytest.mark.parametrize(
        ("bad_batch_size", "expected_msg"),
        [
            (0, "batch_size must be a positive integer"),
            (-1, "batch_size must be a positive integer"),
            ("abc", "batch_size must be an integer"),
            (32.5, "batch_size must be an integer"),
            ("32.5", "batch_size must be an integer"),
            (True, "batch_size must be a positive integer"),
            (False, "batch_size must be a positive integer"),
        ],
    )
    def test_service_rejects_invalid_batch_size(self, bad_batch_size, expected_msg):
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)
        fake_file = MagicMock()
        fake_file.file_type = "csv"
        fake_file.columns = ["a", "b", "label"]
        fake_file.project_id = None
        db.get.return_value = fake_file

        body, status = update_training_config_service(
            db,
            "my_model",
            _training_config(
                batch_size=bad_batch_size,
            ),
        )
        assert status == 400
        assert body["success"] is False
        assert expected_msg in body["message"]

    def test_service_accepts_valid_image_classification_config(self):
        model = ModelBasic(model_name="my_model")
        db = _db_returning(model)
        fake_file = MagicMock()
        fake_file.file_type = "zip"
        fake_file.project_id = None
        db.get.return_value = fake_file

        body, status = update_training_config_service(
            db,
            "my_model",
            _training_config(
                problem_type_id=ProblemType.IMAGE_CLASSIFICATION,
                loss=LossFunction.SPARSE_CATEGORICAL_CROSSENTROPY,
                target_field="unexpected_field",
            ),
        )
        assert status == 200
        assert body["success"] is True
        assert model.target_field is None
