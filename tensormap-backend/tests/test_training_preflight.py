from types import SimpleNamespace

import pytest

from app.models.ml import ModelBasic
from app.services.training_preflight import _single_input_shape, model_dataset_shape_error
from app.shared.enums import ProblemType


def _report(columns: int) -> dict:
    return {"status": "clean", "summary": {"columns": columns}}


def _graph(*shapes) -> dict:
    return {
        "nodes": [
            {"id": f"n{i}", "node_params": {"layer_type": "input", "shape": shape}} for i, shape in enumerate(shapes)
        ],
        "edges": [],
    }


def test_multidimensional_tabular_input_is_rejected():
    model = ModelBasic(
        model_type=1,
        target_field="label",
        graph_ir=_graph([4, 2]),
    )

    error = model_dataset_shape_error(model, _report(5))

    assert error is not None
    assert "multi-dimensional input shape" in error
    assert "flat feature vector" in error


def test_legacy_graph_ir_is_loaded_from_model_configs(monkeypatch):
    model = ModelBasic(id=7, model_type=1, target_field="label", graph_ir=None)
    legacy = SimpleNamespace(model_dump=lambda: _graph(4))
    monkeypatch.setattr(
        "app.services.deep_learning.get_model_graph_ir",
        lambda model_id, session: legacy,
    )

    error = model_dataset_shape_error(model, _report(6), session=object())

    assert error is not None
    assert "expects 4 input features" in error
    assert "5 feature columns" in error


def test_image_and_multi_input_models_are_skipped():
    image = ModelBasic(model_type=3, target_field="label", graph_ir=_graph([28, 28, 3]))
    assert model_dataset_shape_error(image, _report(5)) is None

    multi = ModelBasic(model_type=1, target_field="label", graph_ir=_graph(4, 6))
    assert model_dataset_shape_error(multi, _report(5)) is None


@pytest.mark.parametrize("shape", [True, False, [True], [False], [0], [-3], [2, 3], "4", None])
def test_single_input_shape_rejects_invalid_and_bool_shapes(shape):
    assert _single_input_shape(_graph(shape)) == (False, None, shape)


@pytest.mark.parametrize(("shape", "expected"), [(4, 4), ([4], 4), ([1], 1)])
def test_single_input_shape_accepts_positive_int_shapes(shape, expected):
    assert _single_input_shape(_graph(shape)) == (True, expected, shape)


@pytest.mark.parametrize("shape", [True, False, [True], [False]])
def test_model_dataset_shape_error_rejects_bool_shapes(shape):
    model = ModelBasic(
        model_type=ProblemType.CLASSIFICATION,
        graph_ir=_graph(shape),
        target_field="label",
    )
    error = model_dataset_shape_error(model, _report(5))
    assert error is not None
    assert "invalid input shape" in error
    assert repr(shape) in error
