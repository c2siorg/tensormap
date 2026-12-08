"""The downloaded classification script must prepare data the same way the app does.

Renders the classification template, runs its data-preparation statements on a CSV
that is sorted by class, and compares the result with model_run._prepare_training_data.
"""

import ast

import numpy as np
import pandas as pd
import pytest
from jinja2 import Environment, FileSystemLoader

from app.services.model_run import _prepare_training_data
from app.shared.constants import CODE_TEMPLATE_FOLDER, TEMPLATE_ROOT

TEMPLATE = CODE_TEMPLATE_FOLDER + "multi-class-all-float-classification-csv.py"
SPLIT = 80


def _sorted_csv(tmp_path, labels):
    """15 rows sorted by class, like tensormap-backend/data/iris_sample.csv."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.random((15, 4)), columns=["a", "b", "c", "d"])
    df["species"] = [label for label in labels for _ in range(15 // len(labels))]
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return path, df


def _run_template_data_prep(csv_path, loss):
    """Run the rendered script up to the train/test split and return its variables."""
    data = {
        "dataset": {"file_name": str(csv_path), "target_field": "species", "training_split": SPLIT},
        # Only "loss" matters here; the rest keeps the rendered script valid Python.
        # json_file (current templates) and model_json (after #648) are both set so this works with either.
        "dl_model": {
            "loss": loss,
            "loss_expression": f'"{loss}"',
            "optimizer": "adam",
            "metric": "accuracy",
            "epochs": 1,
            "batch_size": 4,
            "json_file": "model.json",
            "model_json": "'{}'",
        },
    }
    code = Environment(loader=FileSystemLoader(TEMPLATE_ROOT)).get_template(TEMPLATE).render(data=data)
    func = next(n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.name == "deep_learning_model")
    end = next(
        i for i, stmt in enumerate(func.body) if isinstance(stmt, ast.Assign) and stmt.targets[0].id == "y_testing"
    )
    module = ast.Module(body=func.body[: end + 1], type_ignores=[])
    namespace = {"np": np, "pd": pd}
    exec(compile(module, "rendered_template", "exec"), namespace)  # noqa: S102 - our own rendered template
    return namespace


@pytest.mark.parametrize("labels", [["setosa", "versicolor", "virginica"], [0, 1, 2]], ids=["text", "integer"])
@pytest.mark.parametrize("loss", ["sparse_categorical_crossentropy", "binary_crossentropy"])
def test_integer_targets_match_the_app(tmp_path, labels, loss):
    csv_path, df = _sorted_csv(tmp_path, labels)
    ns = _run_template_data_prep(csv_path, loss)
    x_train, y_train, x_test, y_test = _prepare_training_data(df, "species", SPLIT)

    assert np.asarray(ns["y_training"]).dtype.kind in "iu"
    np.testing.assert_array_equal(np.asarray(ns["y_training"]), np.asarray(y_train))
    np.testing.assert_array_equal(np.asarray(ns["y_testing"]), np.asarray(y_test))
    np.testing.assert_allclose(ns["x_training"].to_numpy(), x_train.to_numpy())
    np.testing.assert_allclose(ns["x_testing"].to_numpy(), x_test.to_numpy())


@pytest.mark.parametrize("labels", [["setosa", "versicolor", "virginica"], [0, 1, 2]], ids=["text", "integer"])
def test_categorical_targets_are_one_hot_of_the_app_codes(tmp_path, labels):
    csv_path, df = _sorted_csv(tmp_path, labels)
    ns = _run_template_data_prep(csv_path, "categorical_crossentropy")
    _, y_train, _, y_test = _prepare_training_data(df, "species", SPLIT)

    y_training = np.asarray(ns["y_training"], dtype=int)
    y_testing = np.asarray(ns["y_testing"], dtype=int)
    assert y_training.shape == (len(y_train), 3)
    np.testing.assert_array_equal(y_training.argmax(axis=1), np.asarray(y_train))
    np.testing.assert_array_equal(y_testing.argmax(axis=1), np.asarray(y_test))


def test_sorted_csv_is_not_split_by_row_order(tmp_path):
    csv_path, _ = _sorted_csv(tmp_path, [0, 1, 2])
    ns = _run_template_data_prep(csv_path, "sparse_categorical_crossentropy")

    # Without the shuffle the last 20% of this CSV is only the last class (2).
    assert set(np.asarray(ns["y_testing"]).tolist()) != {2}
