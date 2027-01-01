"""Tests for parity between generated code templates and model_run execution."""

import json
import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

from app.services.code_generation import generate_code
from app.services.model_run import _run
from app.shared.enums import LossFunction, ProblemType


def _mock_db_sequence(*items):
    db = MagicMock()
    db.exec.return_value.first.side_effect = list(items)
    return db


def _make_model_config(
    *,
    model_name: str,
    model_type: int,
    file_id: int = 1,
    target_field: str | None = "label",
    training_split: float | None = 80,
    optimizer: str | None = "adam",
    metric: str | None = "accuracy",
    epochs: int | None = 1,
    loss: str | None = None,
    batch_size: int | None = 8,
    class_weight_mode: str | None = None,
    graph_json: dict | None = None,
):
    return SimpleNamespace(
        model_name=model_name,
        model_type=model_type,
        file_id=file_id,
        target_field=target_field,
        training_split=training_split,
        optimizer=optimizer,
        metric=metric,
        epochs=epochs,
        loss=loss,
        batch_size=batch_size,
        class_weight_mode=class_weight_mode,
        graph_json=graph_json,
    )


def _write_sequential_model_json(
    directory,
    model_name: str,
    input_dim: int | tuple[int, ...],
    output_units: int,
    activation: str | None,
) -> str:
    layers = [tf.keras.layers.Input(shape=input_dim if isinstance(input_dim, tuple) else (input_dim,))]
    if isinstance(input_dim, tuple):
        layers.append(tf.keras.layers.Flatten())
    layers.append(tf.keras.layers.Dense(output_units, activation=activation))
    model = tf.keras.Sequential(layers)
    model_json = model.to_json()
    json_path = directory / f"{model_name}.json"
    json_path.write_text(model_json)
    return model_json


class TestCodeGenerationImageParity:
    """Verify code generation resolves image label_mode and fallback defaults consistently with model_run."""

    @pytest.mark.parametrize(
        ("configured_label_mode", "loss", "expected_label_mode"),
        [
            ("int", LossFunction.CATEGORICAL_CROSSENTROPY, "categorical"),
            ("categorical", LossFunction.SPARSE_CATEGORICAL_CROSSENTROPY, "int"),
            ("binary", LossFunction.BINARY_CROSSENTROPY, "binary"),
            ("int", LossFunction.BINARY_CROSSENTROPY, "int"),
        ],
    )
    def test_generated_image_script_resolves_label_mode_from_loss(
        self, configured_label_mode, loss, expected_label_mode
    ):
        model = _make_model_config(
            model_name="img_parity_model",
            model_type=ProblemType.IMAGE_CLASSIFICATION,
            target_field=None,
            loss=loss,
        )
        file = SimpleNamespace(file_name="images.zip", file_type="zip")
        image_props = SimpleNamespace(
            image_size=64,
            batch_size=16,
            color_mode="rgb",
            label_mode=configured_label_mode,
        )
        db = _mock_db_sequence(model, file, image_props)

        code = generate_code("img_parity_model", db)

        compile(code, "<generated_image_script>", "exec")
        assert f'label_mode = "{expected_label_mode}"' in code

    def test_generated_image_script_compiles_without_image_properties_row(self, tmp_path, monkeypatch):
        img_root = tmp_path / "dataset"
        for cls_name, color in (("red", (220, 20, 20)), ("blue", (20, 20, 220))):
            cls_dir = img_root / cls_name
            cls_dir.mkdir(parents=True)
            img_arr = np.broadcast_to(np.array(color, dtype=np.uint8), (224, 224, 3))
            png_bytes = tf.image.encode_png(tf.constant(img_arr, dtype=tf.uint8)).numpy()
            for idx in range(5):
                (cls_dir / f"{cls_name}_{idx}.png").write_bytes(png_bytes)

        model_json = _write_sequential_model_json(
            tmp_path, "img_no_props", input_dim=(224, 224, 3), output_units=2, activation="softmax"
        )
        model = _make_model_config(
            model_name="img_no_props",
            model_type=ProblemType.IMAGE_CLASSIFICATION,
            target_field=None,
            loss=LossFunction.CATEGORICAL_CROSSENTROPY,
            batch_size=4,
            graph_json=json.loads(model_json),
        )
        file = SimpleNamespace(file_name="dataset.zip", file_type="zip")
        db = _mock_db_sequence(model, file, None)

        code = generate_code("img_no_props", db)

        assert "image_size = (224, 224)" in code
        assert "batch_size = 4" in code
        assert 'color_mode = "rgb"' in code

        monkeypatch.chdir(tmp_path)
        ns: dict = {}
        exec(compile(code, "<generated_image_no_props>", "exec"), ns, ns)
        assert math.isfinite(ns["test_loss"])


class TestGeneratedCodeEndToEndExecution:
    """Execute generated scripts end-to-end against real datasets and Keras models."""

    def test_classification_sparse_loss_handles_sorted_csv_inf_and_string_labels(self, tmp_path, monkeypatch):
        rng = np.random.default_rng(7)
        rows = []
        for cls_idx, label in enumerate(("alpha", "beta", "gamma")):
            for _ in range(12):
                rows.append(
                    {
                        "f1": float(rng.normal(loc=cls_idx * 3.0)),
                        "f2": float(rng.normal(loc=-cls_idx * 2.0)),
                        "bucket": f"grp_{cls_idx}",
                        "label": label,
                    }
                )
        # Sorted by class, with inf and NaN rows that must be scrubbed cleanly
        rows.append({"f1": np.inf, "f2": 1.0, "bucket": "grp_0", "label": "alpha"})
        rows.append({"f1": 1.0, "f2": -np.inf, "bucket": "grp_1", "label": "beta"})
        rows.append({"f1": np.nan, "f2": 2.0, "bucket": "grp_2", "label": "gamma"})
        pd.DataFrame(rows).to_csv(tmp_path / "sorted_iris.csv", index=False)

        model_json = _write_sequential_model_json(tmp_path, "cls_sparse", input_dim=5, output_units=3, activation=None)
        model = _make_model_config(
            model_name="cls_sparse",
            model_type=ProblemType.CLASSIFICATION,
            target_field="label",
            training_split=75,
            loss=LossFunction.SPARSE_CATEGORICAL_CROSSENTROPY,
            graph_json=json.loads(model_json),
        )
        file = SimpleNamespace(file_name="sorted_iris.csv", file_type="csv")
        db = _mock_db_sequence(model, file)

        code = generate_code("cls_sparse", db)
        assert "np.linalg.norm" not in code

        monkeypatch.chdir(tmp_path)
        ns: dict = {}
        exec(compile(code, "<cls_sparse>", "exec"), ns, ns)

        assert math.isfinite(ns["test_loss"])
        assert len(ns["history"].history["loss"]) == 1

    def test_classification_categorical_loss_with_balanced_weights_executes(self, tmp_path, monkeypatch):
        rng = np.random.default_rng(11)
        df = pd.DataFrame(
            {
                "f1": np.concatenate([rng.normal(0.0, 0.5, 24), rng.normal(3.0, 0.5, 12)]),
                "f2": np.concatenate([rng.normal(1.0, 0.5, 24), rng.normal(-2.0, 0.5, 12)]),
                "label": ["neg"] * 24 + ["pos"] * 12,
            }
        )
        df.to_csv(tmp_path / "binary_cat.csv", index=False)

        model_json = _write_sequential_model_json(
            tmp_path, "cls_cat_balanced", input_dim=2, output_units=2, activation="softmax"
        )
        model = _make_model_config(
            model_name="cls_cat_balanced",
            model_type=ProblemType.CLASSIFICATION,
            target_field="label",
            training_split=80,
            loss=LossFunction.CATEGORICAL_CROSSENTROPY,
            class_weight_mode="balanced",
            graph_json=json.loads(model_json),
        )
        file = SimpleNamespace(file_name="binary_cat.csv", file_type="csv")
        db = _mock_db_sequence(model, file)

        code = generate_code("cls_cat_balanced", db)
        monkeypatch.chdir(tmp_path)
        ns: dict = {}
        exec(compile(code, "<cls_cat_balanced>", "exec"), ns, ns)

        assert math.isfinite(ns["test_loss"])
        assert math.isfinite(ns["test_acc"])

    def test_regression_script_handles_inf_bad_target_and_categorical_feature(self, tmp_path, monkeypatch):
        rng = np.random.default_rng(19)
        x1 = rng.normal(size=30)
        cats = ["a", "b", "c"] * 10
        y = 2.0 * x1 + np.array([0.0 if c == "a" else 1.0 for c in cats])
        df = pd.DataFrame({"x1": x1, "cat": cats, "price": [f"{v:.4f}" for v in y]})
        df.loc[len(df)] = {"x1": np.inf, "cat": "a", "price": "1.5"}
        df.loc[len(df)] = {"x1": 0.5, "cat": "b", "price": "not_a_number"}
        df.to_csv(tmp_path / "housing.csv", index=False)

        model_json = _write_sequential_model_json(
            tmp_path, "reg_model", input_dim=4, output_units=1, activation="linear"
        )
        model = _make_model_config(
            model_name="reg_model",
            model_type=ProblemType.REGRESSION,
            target_field="price",
            training_split=80,
            metric="mae",
            loss=LossFunction.HUBER,
            graph_json=json.loads(model_json),
        )
        file = SimpleNamespace(file_name="housing.csv", file_type="csv")
        db = _mock_db_sequence(model, file)

        code = generate_code("reg_model", db)
        monkeypatch.chdir(tmp_path)
        ns: dict = {}
        exec(compile(code, "<reg_model>", "exec"), ns, ns)

        assert isinstance(ns["test_loss"], list) and math.isfinite(ns["test_loss"][0])

    def test_image_classification_categorical_loss_with_int_image_props_executes(self, tmp_path, monkeypatch):
        img_root = tmp_path / "shapes"
        for cls_name, color in (("red", (220, 20, 20)), ("blue", (20, 20, 220))):
            cls_dir = img_root / cls_name
            cls_dir.mkdir(parents=True)
            img_arr = np.broadcast_to(np.array(color, dtype=np.uint8), (16, 16, 3))
            png_bytes = tf.image.encode_png(tf.constant(img_arr, dtype=tf.uint8)).numpy()
            for idx in range(5):
                (cls_dir / f"{cls_name}_{idx}.png").write_bytes(png_bytes)

        model_json = _write_sequential_model_json(
            tmp_path, "img_cat_exec", input_dim=(16, 16, 3), output_units=2, activation="softmax"
        )
        model = _make_model_config(
            model_name="img_cat_exec",
            model_type=ProblemType.IMAGE_CLASSIFICATION,
            target_field=None,
            training_split=80,
            loss=LossFunction.CATEGORICAL_CROSSENTROPY,
            batch_size=4,
            class_weight_mode="balanced",
            graph_json=json.loads(model_json),
        )
        file = SimpleNamespace(file_name="shapes.zip", file_type="zip")
        image_props = SimpleNamespace(image_size=16, batch_size=4, color_mode="rgb", label_mode="int")
        db = _mock_db_sequence(model, file, image_props)

        code = generate_code("img_cat_exec", db)
        assert 'label_mode = "categorical"' in code

        monkeypatch.chdir(tmp_path)
        ns: dict = {}
        exec(compile(code, "<img_cat_exec>", "exec"), ns, ns)

        assert math.isfinite(ns["test_loss"])
        assert math.isfinite(ns["test_acc"])

    def test_classification_categorical_loss_missing_class_uses_model_output_width(self, tmp_path, monkeypatch):
        rng = np.random.default_rng(29)
        df = pd.DataFrame(
            {
                "f1": np.concatenate([rng.normal(0.0, 0.4, 15), rng.normal(3.0, 0.4, 15)]),
                "f2": np.concatenate([rng.normal(1.0, 0.4, 15), rng.normal(-2.0, 0.4, 15)]),
                # Label 1 intentionally absent; three-output model must keep label 2 in column 2.
                "label": [0] * 15 + [2] * 15,
            }
        )
        df.to_csv(tmp_path / "missing_cls.csv", index=False)

        model_json = _write_sequential_model_json(
            tmp_path, "cls_missing_class", input_dim=2, output_units=3, activation="softmax"
        )
        model = _make_model_config(
            model_name="cls_missing_class",
            model_type=ProblemType.CLASSIFICATION,
            target_field="label",
            training_split=80,
            loss=LossFunction.CATEGORICAL_CROSSENTROPY,
            class_weight_mode="balanced",
            graph_json=json.loads(model_json),
        )
        file = SimpleNamespace(file_name="missing_cls.csv", file_type="csv")
        db = _mock_db_sequence(model, file)

        code = generate_code("cls_missing_class", db)
        captured: dict[str, np.ndarray] = {}
        orig_fit = tf.keras.Model.fit

        def _spy_fit(self, x=None, y=None, **kwargs):
            captured["y_train"] = np.asarray(y)
            return orig_fit(self, x=x, y=y, **kwargs)

        monkeypatch.setattr(tf.keras.Model, "fit", _spy_fit)
        monkeypatch.chdir(tmp_path)
        ns: dict = {}
        exec(compile(code, "<cls_missing_class>", "exec"), ns, ns)

        assert captured["y_train"].shape == (24, 3)
        assert np.all(captured["y_train"][:, 1] == 0.0)
        assert np.any(captured["y_train"][:, 2] == 1.0)
        assert math.isfinite(ns["test_loss"])
        assert math.isfinite(ns["test_acc"])

    def test_image_classification_full_training_split_skips_validation_subset(self, tmp_path, monkeypatch):
        img_root = tmp_path / "full_split_imgs"
        for cls_name, color in (("red", (220, 20, 20)), ("blue", (20, 20, 220))):
            cls_dir = img_root / cls_name
            cls_dir.mkdir(parents=True)
            img_arr = np.broadcast_to(np.array(color, dtype=np.uint8), (16, 16, 3))
            png_bytes = tf.image.encode_png(tf.constant(img_arr, dtype=tf.uint8)).numpy()
            for idx in range(4):
                (cls_dir / f"{cls_name}_{idx}.png").write_bytes(png_bytes)

        model_json = _write_sequential_model_json(
            tmp_path, "img_full_split", input_dim=(16, 16, 3), output_units=2, activation="softmax"
        )
        model = _make_model_config(
            model_name="img_full_split",
            model_type=ProblemType.IMAGE_CLASSIFICATION,
            target_field=None,
            training_split=100,
            loss=LossFunction.CATEGORICAL_CROSSENTROPY,
            batch_size=4,
            graph_json=json.loads(model_json),
        )
        file = SimpleNamespace(file_name="full_split_imgs.zip", file_type="zip")
        image_props = SimpleNamespace(image_size=16, batch_size=4, color_mode="rgb", label_mode="int")
        db = _mock_db_sequence(model, file, image_props)

        code = generate_code("img_full_split", db)
        monkeypatch.chdir(tmp_path)
        ns: dict = {}
        exec(compile(code, "<img_full_split>", "exec"), ns, ns)

        assert len(ns["history"].history["loss"]) == 1
        assert ns["test_loss"] is None
        assert ns["test_acc"] is None


class TestBinaryLogitAccuracy:
    """A single logit between 0 and 0.5 is class 1, in training and in generated scripts (Issue #1026)."""

    @staticmethod
    def _write_model(directory, name: str, input_shape: tuple[int, ...]) -> dict:
        """Write a model whose output starts at 0.3 for every row, so every prediction is class 1."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=input_shape),
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dense(
                    1, kernel_initializer="zeros", bias_initializer=tf.keras.initializers.Constant(0.3)
                ),
            ]
        )
        (directory / f"{name}.json").write_text(model.to_json())
        return json.loads(model.to_json())

    def _tabular_setup(self, tmp_path):
        pd.DataFrame({"f1": [0.0] * 20, "f2": [0.0] * 20, "label": [1] * 20}).to_csv(
            tmp_path / "binary.csv", index=False
        )
        graph = self._write_model(tmp_path, "binary_logit", (2,))
        model = _make_model_config(
            model_name="binary_logit",
            model_type=ProblemType.CLASSIFICATION,
            loss=LossFunction.BINARY_CROSSENTROPY,
            graph_json=graph,
        )
        return model, SimpleNamespace(file_name="binary.csv", disk_name="binary.csv", file_type="csv")

    def test_training_run(self, tmp_path, monkeypatch):
        model, file = self._tabular_setup(tmp_path)
        monkeypatch.setattr("app.services.model_run.MODEL_GENERATION_LOCATION", str(tmp_path))
        monkeypatch.setattr("app.services.model_run.get_settings", lambda: SimpleNamespace(upload_folder=str(tmp_path)))
        histories = []
        original_fit = tf.keras.Model.fit

        def _recording_fit(self, *args, **kwargs):
            histories.append(original_fit(self, *args, **kwargs))
            return histories[-1]

        monkeypatch.setattr(tf.keras.Model, "fit", _recording_fit)

        _run("binary_logit", _mock_db_sequence(model, file))

        assert histories[0].history["accuracy"] == [1.0]
        assert histories[0].history["val_accuracy"] == [1.0]

    def test_generated_csv_script(self, tmp_path, monkeypatch):
        model, file = self._tabular_setup(tmp_path)
        code = generate_code("binary_logit", _mock_db_sequence(model, file))

        monkeypatch.chdir(tmp_path)
        ns: dict = {}
        exec(compile(code, "<binary_logit_csv>", "exec"), ns, ns)

        assert ns["test_acc"] == 1.0

    def test_generated_image_script(self, tmp_path, monkeypatch):
        png_bytes = tf.image.encode_png(tf.zeros((8, 8, 3), dtype=tf.uint8)).numpy()
        for cls_name, count in (("a", 2), ("b", 18)):
            (tmp_path / "images" / cls_name).mkdir(parents=True)
            for idx in range(count):
                (tmp_path / "images" / cls_name / f"{idx}.png").write_bytes(png_bytes)
        model = _make_model_config(
            model_name="binary_logit_img",
            model_type=ProblemType.IMAGE_CLASSIFICATION,
            target_field=None,
            loss=LossFunction.BINARY_CROSSENTROPY,
            graph_json=self._write_model(tmp_path, "binary_logit_img", (8, 8, 3)),
        )
        file = SimpleNamespace(file_name="images.zip", file_type="zip")
        props = SimpleNamespace(image_size=8, batch_size=8, color_mode="rgb", label_mode="int")
        code = generate_code("binary_logit_img", _mock_db_sequence(model, file, props))

        monkeypatch.chdir(tmp_path)
        ns: dict = {}
        exec(compile(code, "<binary_logit_image>", "exec"), ns, ns)

        # At most 2 of the 4 validation images belong to class "a".
        assert ns["test_acc"] >= 0.5
