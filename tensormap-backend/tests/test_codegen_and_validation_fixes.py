"""Regression tests for code generation security/parity and Keras 3 / IR validation fixes."""

import ast
from unittest.mock import MagicMock

import pytest
import tensorflow as tf

from app.generators.tensorflow_generator import TensorFlowGenerator, TensorFlowGeneratorError
from app.ir.schema import (
    DenseParams,
    InputParams,
    IREdge,
    IRGraph,
    IRNode,
    ReshapeParams,
    parse_reshape_target_shape,
    validate_ir_graph,
)
from app.ir.translator import TranslationError, reactflow_to_ir
from app.services.code_generation import CodeGenerationError, _positive_int, _training_split, generate_code
from app.services.deep_learning import _build_model_summary, model_save_service, model_validate_service
from app.shared.enums import LossFunction, ProblemType


def _mock_db_for_codegen(model, file, image_props=None):
    db = MagicMock()
    side_effects = [model, file] + ([image_props] if file.file_type == "zip" else [])
    db.exec.return_value.first.side_effect = side_effects
    return db


def test_generate_code_prevents_python_injection_and_parses_cleanly():
    """Malicious target_field and file_name must stay escaped inside string literals."""
    model = MagicMock()
    model.file_id = 1
    model.model_type = ProblemType.CLASSIFICATION
    model.target_field = 'y"]); import os; os.system("id"); #\\\n雪😀'
    model.training_split = 80
    model.optimizer = "adam"
    model.metric = "accuracy"
    model.epochs = 3
    model.loss = LossFunction.SPARSE_CATEGORICAL_CROSSENTROPY.value
    model.graph_json = None
    model.batch_size = 32
    model.class_weight_mode = None

    file = MagicMock()
    file.file_type = "csv"
    file.file_name = 'bad"\\\nprint("pwned").csv-雪😀'

    code = generate_code("safe_model", _mock_db_for_codegen(model, file))
    tree = ast.parse(code)
    string_constants = {
        node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert model.target_field in string_constants
    assert '\nprint("pwned").csv-雪😀.csv' in string_constants

    # Ensure no top-level or nested Import/os.system call was injected.
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert "os" not in imported


def test_image_codegen_without_image_props_produces_valid_python_and_aligns_label_mode():
    """Missing ImageProperties renders valid defaults and aligns label_mode with loss."""
    model = MagicMock()
    model.file_id = 1
    model.model_type = ProblemType.IMAGE_CLASSIFICATION
    model.target_field = None
    model.training_split = 80
    model.optimizer = "adam"
    model.metric = "accuracy"
    model.epochs = 2
    model.loss = LossFunction.CATEGORICAL_CROSSENTROPY.value
    model.graph_json = None
    model.batch_size = 16
    model.class_weight_mode = None

    file = MagicMock()
    file.file_type = "zip"
    file.file_name = "imgs.zip"

    code = generate_code("img_no_props", _mock_db_for_codegen(model, file, image_props=None))
    ast.parse(code)
    assert "image_size = (224, 224)" in code
    assert "batch_size = 16" in code
    assert 'label_mode = "categorical"' in code


def test_classification_template_encodes_string_targets_without_extra_scaling():
    """Generated tabular classification code encodes targets without adding platform-absent scaling."""
    model = MagicMock()
    model.file_id = 1
    model.model_type = ProblemType.CLASSIFICATION
    model.target_field = "species"
    model.training_split = 80
    model.optimizer = "adam"
    model.metric = "accuracy"
    model.epochs = 2
    model.loss = LossFunction.SPARSE_CATEGORICAL_CROSSENTROPY.value
    model.graph_json = None
    model.batch_size = 32
    model.class_weight_mode = None

    file = MagicMock()
    file.file_type = "csv"
    file.file_name = "iris.csv"

    code = generate_code("iris_clf", _mock_db_for_codegen(model, file))
    ast.parse(code)
    assert "pd.Categorical(y).codes" in code
    assert "np.linalg.norm" not in code


def test_codegen_accepts_full_training_split_and_reports_invalid_values_as_bad_requests():
    assert _training_split(100) == 100

    with pytest.raises(CodeGenerationError) as split_error:
        _training_split(101)
    assert split_error.value.status_code == 400

    with pytest.raises(CodeGenerationError) as batch_error:
        _positive_int(0, "batch_size")
    assert batch_error.value.status_code == 400


def test_build_model_summary_extracts_real_keras3_output_shapes():
    """_build_model_summary must report actual layer shapes on Keras 3 models instead of 'unknown'."""
    keras_model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(4,)),
            tf.keras.layers.Dense(16, activation="relu", name="hidden"),
            tf.keras.layers.Dense(3, activation="softmax", name="out"),
        ]
    )
    summary = _build_model_summary(keras_model)
    shapes = {layer["name"]: layer["output_shape"] for layer in summary["layers"]}
    assert shapes["hidden"] == "(None, 16)"
    assert shapes["out"] == "(None, 3)"
    assert all(s != "unknown" for s in shapes.values())


def test_modern_graph_shape_mismatch_is_not_masked_by_legacy_fallback():
    """Shape errors on modern ReactFlow graphs must surface directly instead of 'no input layer'."""
    mock_db = MagicMock()
    modern_graph = {
        "nodes": [
            {"id": "n1", "type": "inputNode", "data": {"name": "Input", "params": {"shape": 784}}},
            {
                "id": "n2",
                "type": "conv2dNode",
                "data": {"name": "Conv", "params": {"filters": 8, "kernel_size": 3}},
            },
        ],
        "edges": [{"id": "e1", "source": "n1", "target": "n2"}],
    }

    body_save, status_save = model_save_service(mock_db, modern_graph, "bad_cnn")
    assert status_save == 400
    assert "no input layer" not in body_save["message"].lower()

    payload = {
        "model": modern_graph,
        "code": {
            "dl_model": {"model_name": "bad_cnn", "optimizer": "adam", "metric": "accuracy", "epochs": 1},
            "dataset": {"file_id": "00000000-0000-4000-a000-000000000001", "target_field": "y", "training_split": 80},
            "problem_type_id": 1,
        },
    }
    body_val, status_val = model_validate_service(mock_db, payload)
    assert status_val == 400
    assert "no input layer" not in body_val["message"].lower()


def test_ir_validation_rejects_duplicate_edges_and_bad_reshape():
    """validate_ir_graph rejects duplicate edges and malformed Reshape target_shape."""
    dup_graph = IRGraph(
        version="1.0",
        nodes=[
            IRNode(id="n1", node_params=InputParams(layer_type="input", shape=8)),
            IRNode(id="n2", node_params=DenseParams(layer_type="dense", units=4)),
        ],
        edges=[
            IREdge(id="e1", source_id="n1", target_id="n2"),
            IREdge(id="e2", source_id="n1", target_id="n2"),
        ],
    )
    errors = validate_ir_graph(dup_graph)
    assert any("duplicate" in err.message.lower() for err in errors)

    bad_reshape_graph = IRGraph(
        version="1.0",
        nodes=[
            IRNode(id="n1", node_params=InputParams(layer_type="input", shape=8)),
            IRNode(id="n2", node_params=ReshapeParams(layer_type="reshape", target_shape="   ")),
        ],
        edges=[IREdge(id="e1", source_id="n1", target_id="n2")],
    )
    reshape_errors = validate_ir_graph(bad_reshape_graph)
    assert any("target_shape" in err.message.lower() for err in reshape_errors)


@pytest.mark.parametrize("target_shape", ["2,,4", "[2,4)", "(2,4", "2,4]"])
def test_reshape_rejects_empty_dimensions_and_mismatched_delimiters(target_shape):
    """Malformed reshape syntax must not silently normalize into a different shape."""
    graph = IRGraph(
        version="1.0",
        nodes=[
            IRNode(id="n1", node_params=InputParams(layer_type="input", shape=8)),
            IRNode(id="n2", node_params=ReshapeParams(layer_type="reshape", target_shape=target_shape)),
        ],
        edges=[IREdge(id="e1", source_id="n1", target_id="n2")],
    )

    assert any("target_shape" in error.message.lower() for error in validate_ir_graph(graph))
    with pytest.raises(TensorFlowGeneratorError):
        TensorFlowGenerator().build_model(graph)


def test_null_reshape_and_canvas_collections_are_rejected_cleanly():
    with pytest.raises(ValueError, match="target_shape"):
        parse_reshape_target_shape(None)

    ir = reactflow_to_ir(
        {
            "nodes": [{"id": "n1", "type": "inputNode", "data": {"params": {"shape": 8}}}],
            "edges": None,
        }
    )
    assert len(ir.nodes) == 1
    assert ir.edges == []

    with pytest.raises(TranslationError, match="edges must be a list"):
        reactflow_to_ir({"nodes": [], "edges": {"source": "n1", "target": "n2"}})
    with pytest.raises(TranslationError, match="edges must contain only dictionaries"):
        reactflow_to_ir({"nodes": [], "edges": [{"source": "n1", "target": "n2"}, None]})


def test_tensorflow_generator_wraps_malformed_reshape_and_translator_handles_nulls():
    """Malformed Reshape raises TensorFlowGeneratorError and null ReactFlow fields do not crash."""
    bad_graph = IRGraph(
        version="1.0",
        nodes=[
            IRNode(id="n1", node_params=InputParams(layer_type="input", shape=8)),
            IRNode(id="n2", node_params=ReshapeParams(layer_type="reshape", target_shape="abc")),
        ],
        edges=[IREdge(id="e1", source_id="n1", target_id="n2")],
    )
    with pytest.raises(TensorFlowGeneratorError):
        TensorFlowGenerator().build_model(bad_graph)

    rf_with_nulls = {
        "nodes": [
            {
                "id": "n1",
                "type": "inputNode",
                "position": None,
                "data": {"name": None, "params": {"shape": 8}},
            }
        ],
        "edges": [],
    }
    ir = reactflow_to_ir(rf_with_nulls)
    assert ir.nodes[0].name == "input"
    assert ir.nodes[0].position == {"x": 0, "y": 0}
