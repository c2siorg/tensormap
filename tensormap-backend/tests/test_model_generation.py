"""
Unit and integration tests for the model_generation service.

Covers:
  - _build_layer() for each supported node type (Dense, Flatten, Conv2D)
  - _build_layer() error handling for unknown node types
  - model_generation() end-to-end: linear, branching, multi-input, conv
  - Integration: generated JSON round-trips through tf.keras.models.model_from_json
"""

import json

import pytest
import tensorflow as tf

from app.services.model_generation import _build_layer, model_generation

# ---------------------------------------------------------------------------
# Node / edge builder helpers
# ---------------------------------------------------------------------------


def _input_node(node_id: str, dims: list[int]) -> dict:
    """Create a custominput node."""
    params = {f"dim-{i + 1}": d for i, d in enumerate(dims)}
    return {"id": node_id, "type": "custominput", "data": {"params": params}}


def _dense_node(node_id: str, units: int = 32, activation: str = "relu") -> dict:
    return {
        "id": node_id,
        "type": "customdense",
        "data": {"params": {"units": units, "activation": activation}},
    }


def _flatten_node(node_id: str) -> dict:
    return {"id": node_id, "type": "customflatten", "data": {"params": {}}}


def _conv_node(
    node_id: str,
    filters: int = 16,
    kernel: tuple[int, int] = (3, 3),
    stride: tuple[int, int] = (1, 1),
    padding: str = "valid",
    activation: str = "relu",
) -> dict:
    return {
        "id": node_id,
        "type": "customconv",
        "data": {
            "params": {
                "filter": filters,
                "kernelX": kernel[0],
                "kernelY": kernel[1],
                "strideX": stride[0],
                "strideY": stride[1],
                "padding": padding,
                "activation": activation,
            }
        },
    }


def _edge(source: str, target: str) -> dict:
    return {"source": source, "target": target}


# ===================================================================
# Tests for _build_layer()
# ===================================================================


class TestBuildLayer:
    """Unit tests for the per-node Keras layer builder."""

    def test_dense_layer_output_shape(self):
        input_t = tf.keras.Input(shape=(10,), name="inp")
        node = _dense_node("d1", units=64, activation="relu")
        output = _build_layer(node, input_t)
        assert output.shape == (None, 64)

    def test_dense_layer_sigmoid(self):
        input_t = tf.keras.Input(shape=(5,), name="inp")
        node = _dense_node("d1", units=1, activation="sigmoid")
        output = _build_layer(node, input_t)
        assert output.shape == (None, 1)

    def test_flatten_layer_output_shape(self):
        """Flatten (4, 4, 3) → (48,)."""
        input_t = tf.keras.Input(shape=(4, 4, 3), name="inp")
        node = _flatten_node("f1")
        output = _build_layer(node, input_t)
        assert output.shape == (None, 48)

    def test_conv2d_layer_output_shape(self):
        """Conv2D valid-padding: (28,28,1) with 3×3 kernel → (26,26,16)."""
        input_t = tf.keras.Input(shape=(28, 28, 1), name="inp")
        node = _conv_node("c1", filters=16, kernel=(3, 3), stride=(1, 1), padding="valid")
        output = _build_layer(node, input_t)
        assert output.shape == (None, 26, 26, 16)

    def test_conv2d_same_padding_preserves_spatial_dims(self):
        input_t = tf.keras.Input(shape=(16, 16, 1), name="inp")
        node = _conv_node("c1", filters=8, kernel=(3, 3), stride=(1, 1), padding="same")
        output = _build_layer(node, input_t)
        assert output.shape == (None, 16, 16, 8)

    def test_conv2d_activation_none_becomes_linear(self):
        """'none' activation string should be silently converted to 'linear'."""
        input_t = tf.keras.Input(shape=(8, 8, 1), name="inp")
        node = _conv_node("c1", activation="none")
        output = _build_layer(node, input_t)
        assert output is not None

    def test_unknown_node_type_raises_value_error(self):
        input_t = tf.keras.Input(shape=(5,), name="inp")
        node = {"id": "x", "type": "custom_unknown", "data": {"params": {}}}
        with pytest.raises(ValueError, match="Unknown node type"):
            _build_layer(node, input_t)


# ===================================================================
# Tests for model_generation()
# ===================================================================


class TestModelGeneration:
    """End-to-end tests for the full model construction pipeline."""

    def test_simple_input_dense_returns_dict(self):
        """Return value must be a dict (valid JSON-serialisable model config)."""
        params = {
            "nodes": [_input_node("in", [10]), _dense_node("out", 1, "linear")],
            "edges": [_edge("in", "out")],
        }
        result = model_generation(params)
        assert isinstance(result, dict)

    def test_simple_input_to_dense_shapes(self):
        """input(10) → dense(1) — verify shapes survive round-trip."""
        params = {
            "nodes": [_input_node("in", [10]), _dense_node("out", 1, "linear")],
            "edges": [_edge("in", "out")],
        }
        result = model_generation(params)
        model = tf.keras.models.model_from_json(json.dumps(result))
        assert model.input_shape == (None, 10)
        assert model.output_shape == (None, 1)

    def test_multi_layer_linear_chain(self):
        """input(20) → dense(64) → dense(32) → dense(1)."""
        params = {
            "nodes": [
                _input_node("x", [20]),
                _dense_node("h1", 64, "relu"),
                _dense_node("h2", 32, "relu"),
                _dense_node("out", 1, "sigmoid"),
            ],
            "edges": [_edge("x", "h1"), _edge("h1", "h2"), _edge("h2", "out")],
        }
        result = model_generation(params)
        model = tf.keras.models.model_from_json(json.dumps(result))
        assert model.output_shape == (None, 1)
        assert len(model.layers) == 4

    def test_conv_flatten_dense(self):
        """input(28,28,1) → conv(16) → flatten → dense(10)."""
        params = {
            "nodes": [
                _input_node("img", [28, 28, 1]),
                _conv_node("c1", filters=16, kernel=(3, 3), stride=(1, 1), padding="valid"),
                _flatten_node("flat"),
                _dense_node("out", 10, "softmax"),
            ],
            "edges": [_edge("img", "c1"), _edge("c1", "flat"), _edge("flat", "out")],
        }
        result = model_generation(params)
        model = tf.keras.models.model_from_json(json.dumps(result))
        assert model.output_shape == (None, 10)

    def test_multi_input_concatenation(self):
        """
        Two inputs merged into a single Dense:
            in1 ─┐
                  ├→ dense_out
            in2 ─┘
        """
        params = {
            "nodes": [
                _input_node("in1", [5]),
                _input_node("in2", [5]),
                _dense_node("out", 1, "sigmoid"),
            ],
            "edges": [_edge("in1", "out"), _edge("in2", "out")],
        }
        result = model_generation(params)
        model = tf.keras.models.model_from_json(json.dumps(result))
        assert len(model.inputs) == 2
        assert model.output_shape == (None, 1)

    def test_multiple_output_layers(self):
        """
        input → dense1 (output)
             └→ dense2 (output)
        """
        params = {
            "nodes": [
                _input_node("x", [10]),
                _dense_node("out1", 1, "sigmoid"),
                _dense_node("out2", 5, "softmax"),
            ],
            "edges": [_edge("x", "out1"), _edge("x", "out2")],
        }
        result = model_generation(params)
        model = tf.keras.models.model_from_json(json.dumps(result))
        assert len(model.outputs) == 2

    def test_single_input_no_edges(self):
        """A graph with only an input node has no output layer and is rejected
        with a clear message on every Keras version."""
        params = {
            "nodes": [_input_node("solo", [4])],
            "edges": [],
        }
        with pytest.raises(ValueError, match="no output layer"):
            model_generation(params)

    def test_unknown_layer_type_raises_value_error(self):
        """An unsupported node type in the graph must propagate a ValueError."""
        params = {
            "nodes": [
                _input_node("x", [5]),
                {"id": "bad", "type": "customunknown", "data": {"params": {}}},
            ],
            "edges": [_edge("x", "bad")],
        }
        with pytest.raises(ValueError, match="Unknown node type"):
            model_generation(params)

    def test_output_is_json_serialisable(self):
        """model_generation output must be JSON-serialisable without errors."""
        params = {
            "nodes": [_input_node("x", [8]), _dense_node("y", 4, "relu")],
            "edges": [_edge("x", "y")],
        }
        result = model_generation(params)
        serialised = json.dumps(result)
        assert isinstance(serialised, str)
        assert len(serialised) > 0

    def test_multi_dim_input_shape(self):
        """3-D input (28, 28, 1) is correctly passed through to Keras."""
        params = {
            "nodes": [
                _input_node("img", [28, 28, 1]),
                _dense_node("out", 10, "softmax"),
            ],
            "edges": [_edge("img", "out")],
        }
        result = model_generation(params)
        model = tf.keras.models.model_from_json(json.dumps(result))
        assert model.input_shape == (None, 28, 28, 1)


# ===================================================================
# Helper Builders for New Layer Types
# ===================================================================


def _maxpool_node(node_id: str, pool_size: int = 2, stride: int = 2, padding: str = "valid") -> dict:
    return {
        "id": node_id,
        "type": "custommaxpool",
        "data": {"params": {"pool_size": pool_size, "stride": stride, "padding": padding}},
    }


def _dropout_node(node_id: str, rate: float | str = 0.5) -> dict:
    return {"id": node_id, "type": "customdropout", "data": {"params": {"rate": rate}}}


# ===================================================================
# Tests for MaxPooling layer support
# ===================================================================


class TestMaxPoolingLayer:
    """Unit and integration tests for the MaxPooling2D layer."""

    def test_maxpool_output_shape(self):
        input_t = tf.keras.Input(shape=(28, 28, 16), name="inp")
        node = _maxpool_node("mp1")
        output = _build_layer(node, input_t)
        assert output.shape == (None, 14, 14, 16)

    def test_maxpool_default_params(self):
        input_t = tf.keras.Input(shape=(16, 16, 8), name="inp")
        node = _maxpool_node("mp1")
        output = _build_layer(node, input_t)
        assert output is not None

    def test_maxpool_in_model(self):
        """input → conv → maxpool → flatten → dense end-to-end."""
        params = {
            "nodes": [
                _input_node("x", [28, 28, 1]),
                _conv_node("c1", filters=16, kernel=(3, 3), stride=(1, 1), padding="same"),
                _maxpool_node("mp1"),
                _flatten_node("flat"),
                _dense_node("out", 10, "softmax"),
            ],
            "edges": [
                _edge("x", "c1"),
                _edge("c1", "mp1"),
                _edge("mp1", "flat"),
                _edge("flat", "out"),
            ],
        }
        result = model_generation(params)
        model = tf.keras.models.model_from_json(json.dumps(result))
        assert model.output_shape == (None, 10)


# ===================================================================
# Tests for Dropout layer support
# ===================================================================


class TestDropoutBuildLayer:
    """Unit tests for the Dropout node handler in _build_layer."""

    def test_dropout_preserves_output_shape(self):
        """Dropout must not change the tensor shape."""
        input_t = tf.keras.Input(shape=(10,), name="inp")
        node = _dropout_node("drop1", rate="0.5")
        output = _build_layer(node, input_t)
        assert output.shape == (None, 10)

    def test_dropout_default_rate_when_param_missing(self):
        """Dropout defaults to rate=0.5 when the key is absent from params."""
        input_t = tf.keras.Input(shape=(8,), name="inp")
        node = {"id": "drop2", "type": "customdropout", "data": {"params": {}}}
        output = _build_layer(node, input_t)
        assert output.shape == (None, 8)

    def test_dropout_rate_zero_is_valid(self):
        """Rate of 0.0 (no dropout) is a legal value."""
        input_t = tf.keras.Input(shape=(4,), name="inp")
        node = _dropout_node("drop3", rate=0.0)
        output = _build_layer(node, input_t)
        assert output.shape == (None, 4)

    def test_dropout_invalid_rate_raises_value_error(self):
        """Rate >= 1.0 must raise ValueError with a clear message."""
        input_t = tf.keras.Input(shape=(4,), name="inp")
        node = _dropout_node("drop4", rate="1.0")
        with pytest.raises(ValueError, match="rate"):
            _build_layer(node, input_t)

    def test_dropout_negative_rate_raises_value_error(self):
        """Negative rate must raise ValueError."""
        input_t = tf.keras.Input(shape=(4,), name="inp")
        node = _dropout_node("drop5", rate="-0.1")
        with pytest.raises(ValueError, match="rate"):
            _build_layer(node, input_t)


class TestDropoutInModelGeneration:
    """End-to-end tests for Dropout inside a full model graph."""

    def test_dense_dropout_dense_pipeline(self):
        """input → dense → dropout → dense should build and round-trip through JSON."""
        params = {
            "nodes": [
                _input_node("x", [20]),
                _dense_node("h1", 64, "relu"),
                _dropout_node("dropout1", rate=0.3),
                _dense_node("out", 1, "sigmoid"),
            ],
            "edges": [
                _edge("x", "h1"),
                _edge("h1", "dropout1"),
                _edge("dropout1", "out"),
            ],
        }
        result = model_generation(params)
        model = tf.keras.models.model_from_json(json.dumps(result))
        assert model.output_shape == (None, 1)
        assert any("dropout" in layer.name.lower() for layer in model.layers)

    def test_model_generation_raises_for_unknown_type(self):
        """An unsupported node type still raises ValueError (regression guard)."""
        params = {
            "nodes": [
                _input_node("x", [5]),
                _dense_node("out", 1),
                {"id": "bad", "type": "customunknown", "data": {"params": {}}},
            ],
            "edges": [
                _edge("x", "out"),
                _edge("out", "bad"),
            ],
        }
        with pytest.raises(ValueError, match="Unknown node type"):
            model_generation(params)


# ===================================================================
# Tests for graph connectivity validation (issue #244)
# ===================================================================


class TestGraphConnectivityValidation:
    """model_generation() must reject malformed graphs with a clear ValueError
    instead of crashing with a bare KeyError or silently building a bad model."""

    def test_orphan_node_raises_value_error_naming_the_node(self):
        """
        input → out      (dense "stray" left unconnected on the canvas)

        The BFS never reaches "stray", so it previously fell through to the
        output lookup and crashed with KeyError.
        """
        params = {
            "nodes": [
                _input_node("x", [10]),
                _dense_node("out", 1, "sigmoid"),
                _dense_node("stray", 8, "relu"),
            ],
            "edges": [_edge("x", "out")],
        }
        with pytest.raises(ValueError, match="not connected to any input layer") as exc_info:
            model_generation(params)
        assert "stray" in str(exc_info.value)

    def test_orphan_node_does_not_raise_key_error(self):
        """Regression guard: the failure mode must be ValueError, never KeyError."""
        params = {
            "nodes": [_input_node("x", [4]), _dense_node("out", 1), _flatten_node("orphan")],
            "edges": [_edge("x", "out")],
        }
        with pytest.raises(ValueError):
            model_generation(params)

    def test_disconnected_input_and_dense_raises_value_error(self):
        """The exact reproduction from the issue: an Input and a Dense node
        placed on the canvas but never connected."""
        params = {
            "nodes": [_input_node("x", [10]), _dense_node("d", 32, "relu")],
            "edges": [],
        }
        with pytest.raises(ValueError, match="not connected to any input layer") as exc_info:
            model_generation(params)
        assert "d" in str(exc_info.value)

    def test_all_orphans_are_listed_in_the_error(self):
        """Every unreachable node is named, so the user can fix them in one pass."""
        params = {
            "nodes": [
                _input_node("x", [10]),
                _dense_node("out", 1),
                _dense_node("orphan_a", 4),
                _dense_node("orphan_b", 4),
            ],
            "edges": [_edge("x", "out"), _edge("orphan_a", "orphan_b")],
        }
        with pytest.raises(ValueError) as exc_info:
            model_generation(params)
        message = str(exc_info.value)
        assert "orphan_a" in message
        assert "orphan_b" in message

    def test_cycle_raises_value_error(self):
        """Nodes in a cycle are never visited by the BFS and must be reported
        rather than silently dropped from the model."""
        params = {
            "nodes": [
                _input_node("x", [10]),
                _dense_node("out", 1),
                _dense_node("a", 4),
                _dense_node("b", 4),
            ],
            "edges": [_edge("x", "out"), _edge("a", "b"), _edge("b", "a")],
        }
        with pytest.raises(ValueError, match="not connected to any input layer"):
            model_generation(params)

    def test_graph_with_no_input_node_raises_value_error(self):
        """A graph without any custominput node has nothing to seed the BFS with."""
        params = {
            "nodes": [_dense_node("a", 8), _dense_node("b", 1)],
            "edges": [_edge("a", "b")],
        }
        with pytest.raises(ValueError, match="no input layer"):
            model_generation(params)

    def test_empty_graph_raises_value_error(self):
        with pytest.raises(ValueError, match="no input layer"):
            model_generation({"nodes": [], "edges": []})

    def test_dangling_input_node_is_not_treated_as_an_output(self):
        """
        in_used → out
        in_dangling            (connected to nothing)

        "in_dangling" has no outgoing edges, so it was previously collected as a
        model output, producing a model whose input was also its output.
        """
        params = {
            "nodes": [
                _input_node("in_used", [10]),
                _input_node("in_dangling", [5]),
                _dense_node("out", 1, "sigmoid"),
            ],
            "edges": [_edge("in_used", "out")],
        }
        with pytest.raises(ValueError, match="Input layers are not connected") as exc_info:
            model_generation(params)
        assert "in_dangling" in str(exc_info.value)
        assert "in_used" not in str(exc_info.value)

    def test_input_only_graph_raises_no_output_layer(self):
        """A lone input node is a dangling node, not a one-layer identity model."""
        params = {
            "nodes": [_input_node("solo", [4])],
            "edges": [],
        }
        with pytest.raises(ValueError, match="no output layer"):
            model_generation(params)

    def test_valid_graph_still_builds_after_validation(self):
        """The new guards must not reject well-formed graphs."""
        params = {
            "nodes": [
                _input_node("x", [28, 28, 1]),
                _flatten_node("f"),
                _dense_node("h", 32, "relu"),
                _dense_node("out", 10, "softmax"),
            ],
            "edges": [_edge("x", "f"), _edge("f", "h"), _edge("h", "out")],
        }
        result = model_generation(params)
        model = tf.keras.models.model_from_json(json.dumps(result))
        assert model.input_shape == (None, 28, 28, 1)
        assert model.output_shape == (None, 10)

    def test_multi_input_graph_still_builds_after_validation(self):
        """Both inputs feed the output, so neither is flagged as unreachable."""
        params = {
            "nodes": [
                _input_node("in1", [4]),
                _input_node("in2", [6]),
                _dense_node("out", 1, "sigmoid"),
            ],
            "edges": [_edge("in1", "out"), _edge("in2", "out")],
        }
        result = model_generation(params)
        model = tf.keras.models.model_from_json(json.dumps(result))
        assert len(model.inputs) == 2
        assert len(model.outputs) == 1

    def test_edge_to_nonexistent_node_raises_value_error_not_key_error(self):
        """An edge targeting a node not in the graph must raise ValueError
        (not KeyError) so the service can return a clean 400 response."""
        params = {
            "nodes": [
                _input_node("x", [10]),
                _dense_node("out", 1, "sigmoid"),
            ],
            "edges": [{"source": "x", "target": "ghost"}],
        }
        with pytest.raises(ValueError, match="does not exist"):
            model_generation(params)

    def test_ir_generator_edge_to_nonexistent_node_raises_descriptive_error(self):
        """The IR generator must reject edges to unknown nodes with a clear
        error rather than a bare KeyError."""
        from app.generators.tensorflow_generator import TensorFlowGenerator, TensorFlowGeneratorError
        from app.ir.translator import reactflow_to_ir

        canvas = {
            "nodes": [
                {"id": "n1", "type": "input", "data": {"params": {"shape": 10}}},
                {"id": "n2", "type": "dense", "data": {"params": {"units": 5}}},
            ],
            "edges": [{"source": "n1", "target": "ghost"}],
        }
        graph = reactflow_to_ir(canvas)
        with pytest.raises(TensorFlowGeneratorError, match="does not exist"):
            TensorFlowGenerator().build_model(graph)


class TestServiceLayerIRValidation:
    """Service-level regression tests for the _blocking_ir_errors gating.

    model_validate_service / model_save_service must surface structural IR
    errors (e.g. an edge referencing a node missing from the graph) as a
    clean 400 response through the _blocking_ir_errors wiring - not fall
    through to the legacy generator or an opaque Keras failure.
    """

    def _canvas_with_dangling_edge(self) -> dict:
        return {
            "nodes": [
                {"id": "n1", "type": "input", "data": {"params": {"shape": 10}}},
                {"id": "n2", "type": "dense", "data": {"params": {"units": 5}}},
            ],
            "edges": [{"source": "n1", "target": "ghost"}],
        }

    def test_model_validate_service_returns_400_on_dangling_edge(self):
        """validate endpoint: a dangling edge must yield 400, not a 500 or a
        Keras crash, via the IR validation gate."""
        from unittest.mock import MagicMock

        from app.services.deep_learning import model_validate_service

        response, status = model_validate_service(MagicMock(), {"model": self._canvas_with_dangling_edge()})
        assert status == 400
        assert response["success"] is False
        assert "non-existent" in response["message"] or "does not exist" in response["message"]

    def test_model_save_service_returns_400_on_dangling_edge(self):
        """save endpoint: a dangling edge must yield 400, not a 500 or a
        Keras crash, via the IR validation gate."""
        from unittest.mock import MagicMock

        from app.services.deep_learning import model_save_service

        response, status = model_save_service(MagicMock(), self._canvas_with_dangling_edge(), "dangling-edge-test")
        assert status == 400
        assert response["success"] is False
        assert "non-existent" in response["message"] or "does not exist" in response["message"]

    def test_multi_input_graph_is_not_blocked(self):
        """The 'multiple input nodes' IR error is deliberately excluded from
        the blocking gate - multi-input models are supported. The exclusion
        must be keyed on the structured error code, not the message text."""
        from app.ir.translator import reactflow_to_ir
        from app.services.deep_learning import _blocking_ir_errors

        canvas = {
            "nodes": [
                {"id": "in1", "type": "input", "data": {"params": {"shape": 10}}},
                {"id": "in2", "type": "input", "data": {"params": {"shape": 5}}},
                {"id": "out", "type": "dense", "data": {"params": {"units": 1}}},
            ],
            "edges": [
                {"source": "in1", "target": "out"},
                {"source": "in2", "target": "out"},
            ],
        }
        graph = reactflow_to_ir(canvas)
        assert _blocking_ir_errors(graph) == []


# ===================================================================
# Tests for the new registry-format frontend payload (type = layer key)
# ===================================================================


class TestRegistryFormatPayload:
    """The frontend generateModelJSON now emits registry layer keys (e.g.
    ``"dense"``, ``"input"``) as the node ``type`` when the node has a
    ``data.layerType``.  These tests verify the backend can still translate
    and build such payloads through the IR path."""

    def test_input_and_dense_registry_keys_build_through_ir(self):
        from app.generators.tensorflow_generator import TensorFlowGenerator
        from app.ir.translator import reactflow_to_ir

        canvas = {
            "nodes": [
                {"id": "n1", "type": "input", "data": {"params": {"shape": 10}}},
                {"id": "n2", "type": "dense", "data": {"params": {"units": 5, "activation": "relu"}}},
            ],
            "edges": [{"source": "n1", "target": "n2"}],
        }
        graph = reactflow_to_ir(canvas)
        model = TensorFlowGenerator().build_model(graph)
        assert model.input_shape == (None, 10)
        assert model.output_shape == (None, 5)

    def test_all_registry_layer_types_are_handled_by_translator(self):
        """Every layer key in the registry must be accepted by reactflow_to_ir
        when used as a node type — even if param validation fails later."""
        from app.ir.translator import TranslationError, reactflow_to_ir
        from app.layers.registry import LAYER_REGISTRY

        for key in LAYER_REGISTRY:
            canvas = {"nodes": [{"id": "n1", "type": key, "data": {"params": {}}}], "edges": []}
            try:
                reactflow_to_ir(canvas)
            except TranslationError as e:
                # Empty params may fail validation for required params; that is fine.
                # The layer type itself must be recognised.
                assert "Unknown layer type" not in str(e), f"Registry key '{key}' not accepted"


# ===================================================================
# Tests for malformed node payloads in the legacy generator (issue review:
# a node missing data.params.activation used to surface as a raw KeyError)
# ===================================================================


class TestMalformedNodeValidation:
    """model_generation() must reject malformed node payloads with a
    descriptive ValueError naming the node id and the missing/invalid field -
    never a bare KeyError/TypeError - so the service layer can return a clean
    400 response."""

    def test_dense_node_missing_activation_raises_descriptive_error(self):
        """The exact case from the review: a customdense node whose params
        lack ``activation`` must not surface as ``KeyError: 'activation'``."""
        params = {
            "nodes": [
                _input_node("x", [10]),
                {"id": "d", "type": "customdense", "data": {"params": {"units": 4}}},
            ],
            "edges": [_edge("x", "d")],
        }
        with pytest.raises(ValueError) as exc_info:
            model_generation(params)
        message = str(exc_info.value)
        assert "d" in message
        assert "activation" in message

    def test_dense_node_missing_all_params_lists_every_missing_field(self):
        params = {
            "nodes": [
                _input_node("x", [10]),
                {"id": "d", "type": "customdense", "data": {"params": {}}},
            ],
            "edges": [_edge("x", "d")],
        }
        with pytest.raises(ValueError) as exc_info:
            model_generation(params)
        message = str(exc_info.value)
        assert "d" in message
        assert "'units'" in message
        assert "'activation'" in message

    def test_node_without_data_params_raises_descriptive_error(self):
        """A node missing the whole data.params structure must not crash with
        a bare KeyError/TypeError."""
        params = {
            "nodes": [
                _input_node("x", [10]),
                {"id": "d", "type": "customdense", "data": {}},
            ],
            "edges": [_edge("x", "d")],
        }
        with pytest.raises(ValueError, match="data.params") as exc_info:
            model_generation(params)
        assert "d" in str(exc_info.value)

    def test_conv_node_missing_required_params_raises_descriptive_error(self):
        params = {
            "nodes": [
                _input_node("img", [8, 8, 1]),
                {"id": "c", "type": "customconv", "data": {"params": {"filter": 4}}},
            ],
            "edges": [_edge("img", "c")],
        }
        with pytest.raises(ValueError) as exc_info:
            model_generation(params)
        message = str(exc_info.value)
        assert "c" in message
        assert "kernelX" in message


# ===================================================================
# Tests for dangling edge endpoints in both generators
# ===================================================================


class TestGeneratorEdgeEndpointValidation:
    """A dangling edge must be rejected with a message naming the invalid
    edge and endpoint (source AND target), mirroring validate_ir_graph, instead
    of degrading into a generic unreachable-node error."""

    def test_edge_with_nonexistent_source_node_raises_descriptive_error(self):
        params = {
            "nodes": [_input_node("x", [10]), _dense_node("out", 1, "sigmoid")],
            "edges": [{"source": "ghost", "target": "out"}],
        }
        with pytest.raises(ValueError, match="does not exist") as exc_info:
            model_generation(params)
        message = str(exc_info.value)
        assert "source" in message
        assert "ghost" in message

    def test_edge_with_nonexistent_target_node_names_the_target(self):
        params = {
            "nodes": [_input_node("x", [10]), _dense_node("out", 1, "sigmoid")],
            "edges": [{"source": "x", "target": "ghost"}],
        }
        with pytest.raises(ValueError, match="does not exist") as exc_info:
            model_generation(params)
        message = str(exc_info.value)
        assert "target" in message
        assert "ghost" in message

    def test_ir_generator_nonexistent_source_node_raises_descriptive_error(self):
        from app.generators.tensorflow_generator import TensorFlowGenerator, TensorFlowGeneratorError
        from app.ir.translator import reactflow_to_ir

        canvas = {
            "nodes": [
                {"id": "n1", "type": "input", "data": {"params": {"shape": 10}}},
                {"id": "n2", "type": "dense", "data": {"params": {"units": 5}}},
            ],
            "edges": [{"source": "ghost", "target": "n2"}],
        }
        graph = reactflow_to_ir(canvas)
        with pytest.raises(TensorFlowGeneratorError, match="does not exist") as exc_info:
            TensorFlowGenerator().build_model(graph)
        message = str(exc_info.value)
        assert "source" in message
        assert "ghost" in message

    def test_ir_generator_nonexistent_target_node_raises_descriptive_error(self):
        from app.generators.tensorflow_generator import TensorFlowGenerator, TensorFlowGeneratorError
        from app.ir.translator import reactflow_to_ir

        canvas = {
            "nodes": [
                {"id": "n1", "type": "input", "data": {"params": {"shape": 10}}},
                {"id": "n2", "type": "dense", "data": {"params": {"units": 5}}},
            ],
            "edges": [{"source": "n1", "target": "ghost"}],
        }
        graph = reactflow_to_ir(canvas)
        with pytest.raises(TensorFlowGeneratorError, match="does not exist") as exc_info:
            TensorFlowGenerator().build_model(graph)
        message = str(exc_info.value)
        assert "target" in message
        assert "ghost" in message


# ===================================================================
# Service-level regression tests for malformed graphs and internal errors
# ===================================================================


class TestServiceLayerMalformedGraph:
    """model_validate_service / model_save_service wiring: malformed graphs
    return clean 400s with useful messages, and unexpected internal errors
    surface as generic 500s (with a server-side traceback) instead of being
    disguised as malformed user input."""

    def _canvas_missing_node_params(self) -> dict:
        """Legacy-format canvas whose dense node lacks required params. The IR
        translation fails on it, so the request exercises the legacy fallback."""
        return {
            "nodes": [
                {"id": "n1", "type": "custominput", "data": {"params": {"dim-1": 10}}},
                {"id": "n2", "type": "customdense", "data": {"params": {}}},
            ],
            "edges": [{"source": "n1", "target": "n2"}],
        }

    def _canvas_with_dangling_source_edge(self) -> dict:
        return {
            "nodes": [
                {"id": "n1", "type": "input", "data": {"params": {"shape": 10}}},
                {"id": "n2", "type": "dense", "data": {"params": {"units": 5}}},
            ],
            "edges": [{"source": "ghost", "target": "n2"}],
        }

    def test_model_validate_service_returns_400_for_missing_node_params(self):
        """A node whose data.params lacks required fields must yield a clean
        400 naming the node and the field - not a raw KeyError or a 500."""
        from unittest.mock import MagicMock

        from app.services.deep_learning import model_validate_service

        response, status = model_validate_service(MagicMock(), {"model": self._canvas_missing_node_params()})
        assert status == 400
        assert response["success"] is False
        message = response["message"]
        assert "n2" in message
        assert "missing required parameter" in message

    def test_model_save_service_returns_400_for_missing_node_params(self):
        from unittest.mock import MagicMock

        from app.services.deep_learning import model_save_service

        response, status = model_save_service(MagicMock(), self._canvas_missing_node_params(), "missing-params-test")
        assert status == 400
        assert response["success"] is False
        message = response["message"]
        assert "n2" in message
        assert "missing required parameter" in message

    def test_model_validate_service_returns_400_for_dangling_source_edge(self):
        from unittest.mock import MagicMock

        from app.services.deep_learning import model_validate_service

        response, status = model_validate_service(MagicMock(), {"model": self._canvas_with_dangling_source_edge()})
        assert status == 400
        assert response["success"] is False
        message = response["message"]
        assert "non-existent" in message or "does not exist" in message
        assert "ghost" in message

    def test_model_save_service_returns_400_for_dangling_source_edge(self):
        from unittest.mock import MagicMock

        from app.services.deep_learning import model_save_service

        response, status = model_save_service(
            MagicMock(), self._canvas_with_dangling_source_edge(), "dangling-source-test"
        )
        assert status == 400
        assert response["success"] is False
        message = response["message"]
        assert "non-existent" in message or "does not exist" in message
        assert "ghost" in message

    def test_unexpected_internal_error_returns_500_not_400(self, monkeypatch, caplog):
        """A residual KeyError/TypeError from the legacy generator signals an
        internal bug: it must be logged with a traceback and surface as a
        generic 500 - never a 400 echoing raw exception internals."""
        import logging
        from unittest.mock import MagicMock

        import app.services.deep_learning as dl
        from app.ir.translator import TranslationError

        def _translation_fail(payload):
            raise TranslationError("cannot translate")

        def _internal_bug(model_params):
            raise KeyError("activation")

        monkeypatch.setattr("app.ir.translator.reactflow_to_ir", _translation_fail)
        monkeypatch.setattr(dl, "model_generation", _internal_bug)

        canvas = {
            "nodes": [
                {"id": "n1", "type": "input", "data": {"params": {"shape": 10}}},
                {"id": "n2", "type": "dense", "data": {"params": {"units": 5}}},
            ],
            "edges": [{"source": "n1", "target": "n2"}],
        }

        with caplog.at_level(logging.ERROR):
            response, status = dl.model_validate_service(MagicMock(), {"model": canvas})
        assert status == 500
        assert response["success"] is False
        assert "activation" not in response["message"]
        error_records = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert error_records, "unexpected internal errors must be logged"
        assert any(r.exc_info for r in error_records), "the log must include a traceback"

        with caplog.at_level(logging.ERROR):
            response, status = dl.model_save_service(MagicMock(), canvas, "internal-error-test")
        assert status == 500
        assert response["success"] is False
        assert "activation" not in response["message"]
        error_records = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert any(r.exc_info for r in error_records), "the log must include a traceback"

    def test_only_multi_input_error_is_excluded_from_blocking(self):
        """_blocking_ir_errors must exclude the structured
        multiple_input_nodes error and nothing else: every other structural IR
        error (here a dangling edge target) remains blocking."""
        from app.ir.translator import reactflow_to_ir
        from app.services.deep_learning import _blocking_ir_errors

        canvas = {
            "nodes": [
                {"id": "in1", "type": "input", "data": {"params": {"shape": 10}}},
                {"id": "in2", "type": "input", "data": {"params": {"shape": 5}}},
                {"id": "out", "type": "dense", "data": {"params": {"units": 1}}},
            ],
            "edges": [
                {"source": "in1", "target": "out"},
                {"source": "in2", "target": "ghost"},
            ],
        }
        graph = reactflow_to_ir(canvas)
        blocking = _blocking_ir_errors(graph)
        assert blocking, "non-multi-input structural errors must remain blocking"
        joined = "; ".join(blocking)
        assert "ghost" in joined
        assert "multiple input nodes" not in joined.lower()


# ===================================================================
# Tests for explanatory validation errors (issue #146)
# ===================================================================


def _assert_no_framework_internals(message: str) -> None:
    """User-facing messages must not carry Keras jargon, class names, paths or traces."""
    for fragment in ("ndim", "Conv2D", "MaxPooling2D", "Traceback", ".py", "/"):
        assert fragment not in message, f"{fragment!r} leaked into: {message}"


class TestShapeMismatchMessages:
    """A shape mismatch between adjacent layers must name both nodes, the
    incoming shape and what to change, in both generator paths."""

    def _conv_after_dense(self) -> dict:
        return {
            "nodes": [_input_node("in1", [10]), _dense_node("d1", 32), _conv_node("c1")],
            "edges": [_edge("in1", "d1"), _edge("d1", "c1")],
        }

    def test_conv_after_dense_names_both_nodes_and_shapes(self):
        with pytest.raises(ValueError) as exc_info:
            model_generation(self._conv_after_dense())
        message = str(exc_info.value)
        assert "Shape mismatch between d1 and c1" in message
        assert "c1 expects a 4-D input but receives the 2-D output of d1 with shape (None, 32)" in message
        assert "Place c1 before any Flatten or Dense layer" in message
        assert "3-D shape such as (height, width, channels)" in message
        _assert_no_framework_internals(message)
        # The Keras error stays attached as the cause for server-side logs.
        assert isinstance(exc_info.value.__cause__, ValueError)

    def test_higher_rank_input_suggests_flatten(self):
        """A layer fed more dimensions than it accepts gets a Flatten hint.
        Legacy inputs cap at three dims, so this goes through _build_layer."""
        input_t = tf.keras.Input(shape=(2, 4, 4, 1), name="in1")
        with pytest.raises(ValueError) as exc_info:
            _build_layer(_maxpool_node("p1"), input_t, ["in1"])
        message = str(exc_info.value)
        assert "p1 expects a 4-D input but receives the 5-D output of in1 with shape (None, 2, 4, 4, 1)" in message
        assert "Add a Flatten or Reshape layer between in1 and p1" in message
        _assert_no_framework_internals(message)

    def test_kernel_larger_than_input_names_nodes_and_shape(self):
        """A non-rank shape failure still names both nodes and the incoming shape."""
        params = {
            "nodes": [_input_node("in1", [8, 8, 1]), _conv_node("c1", kernel=(20, 20))],
            "edges": [_edge("in1", "c1")],
        }
        with pytest.raises(ValueError) as exc_info:
            model_generation(params)
        message = str(exc_info.value)
        assert "Shape mismatch between in1 and c1" in message
        assert "with shape (None, 8, 8, 1)" in message
        assert "Check the parameters of c1" in message
        _assert_no_framework_internals(message)

    def test_dense_after_conv_is_accepted(self):
        """Keras applies Dense to the last axis, so Conv -> Dense without a
        Flatten is a valid graph and must not be reported as a mismatch."""
        params = {
            "nodes": [_input_node("in1", [8, 8, 1]), _conv_node("c1"), _dense_node("d1", 4)],
            "edges": [_edge("in1", "c1"), _edge("c1", "d1")],
        }
        model = tf.keras.models.model_from_json(json.dumps(model_generation(params)))
        assert model.output_shape == (None, 6, 6, 4)

    def test_valid_conv_flatten_dense_still_builds(self):
        params = {
            "nodes": [_input_node("in1", [8, 8, 1]), _conv_node("c1"), _flatten_node("f1"), _dense_node("d1", 3)],
            "edges": [_edge("in1", "c1"), _edge("c1", "f1"), _edge("f1", "d1")],
        }
        model = tf.keras.models.model_from_json(json.dumps(model_generation(params)))
        assert model.output_shape == (None, 3)

    def test_registry_generator_conv_after_dense_names_both_nodes(self):
        from app.generators.tensorflow_generator import TensorFlowGenerator, TensorFlowGeneratorError
        from app.ir.translator import reactflow_to_ir

        canvas = {
            "nodes": [
                {"id": "in1", "type": "input", "data": {"params": {"shape": 10}}},
                {"id": "d1", "type": "dense", "data": {"params": {"units": 5}}},
                {"id": "c1", "type": "conv2d", "data": {"params": {"filters": 4, "kernel_size": 3}}},
            ],
            "edges": [_edge("in1", "d1"), _edge("d1", "c1")],
        }
        with pytest.raises(TensorFlowGeneratorError) as exc_info:
            TensorFlowGenerator().build_model(reactflow_to_ir(canvas))
        message = str(exc_info.value)
        assert "Shape mismatch between d1 and c1" in message
        assert "c1 expects a 4-D input but receives the 2-D output of d1 with shape (None, 5)" in message
        _assert_no_framework_internals(message)

    def test_model_validate_service_returns_400_with_shape_explanation(self):
        from unittest.mock import MagicMock

        from app.services.deep_learning import model_validate_service

        response, status = model_validate_service(MagicMock(), {"model": self._conv_after_dense()})
        assert status == 400
        assert response["success"] is False
        assert "Shape mismatch between d1 and c1" in response["message"]
        _assert_no_framework_internals(response["message"])


class TestParameterCoercionMessages:
    """Non-numeric layer parameters must name the node, the parameter and the
    value received instead of surfacing a bare int()/float() error."""

    def test_non_numeric_units_names_node_parameter_and_value(self):
        params = {
            "nodes": [_input_node("in1", [10]), _dense_node("d1", "abc")],
            "edges": [_edge("in1", "d1")],
        }
        with pytest.raises(ValueError, match=r"Node d1: parameter 'units' must be a whole number, got 'abc'\."):
            model_generation(params)

    def test_none_filter_raises_value_error_not_type_error(self):
        """int(None) used to raise TypeError, which the service reported as a 500."""
        conv = _conv_node("c1")
        conv["data"]["params"]["filter"] = None
        params = {"nodes": [_input_node("in1", [8, 8, 1]), conv], "edges": [_edge("in1", "c1")]}
        with pytest.raises(ValueError, match=r"Node c1: parameter 'filter' must be a whole number, got None\."):
            model_generation(params)

    def test_non_numeric_input_dimension_names_the_dimension(self):
        inp = _input_node("in1", [10])
        inp["data"]["params"]["dim-1"] = "28px"
        params = {"nodes": [inp, _dense_node("d1")], "edges": [_edge("in1", "d1")]}
        with pytest.raises(ValueError, match=r"Node in1: parameter 'dim-1' must be a whole number, got '28px'\."):
            model_generation(params)

    def test_non_numeric_dropout_rate_names_node_and_parameter(self):
        input_t = tf.keras.Input(shape=(5,), name="in1")
        with pytest.raises(ValueError, match=r"Node do1: parameter 'rate' must be a number, got 'high'\."):
            _build_layer(_dropout_node("do1", "high"), input_t)

    def test_model_validate_service_returns_400_naming_the_parameter(self):
        from unittest.mock import MagicMock

        from app.services.deep_learning import model_validate_service

        canvas = {
            "nodes": [_input_node("in1", [10]), _dense_node("d1", "abc")],
            "edges": [_edge("in1", "d1")],
        }
        response, status = model_validate_service(MagicMock(), {"model": canvas})
        assert status == 400
        assert response["success"] is False
        assert "Node d1: parameter 'units' must be a whole number, got 'abc'." in response["message"]
        _assert_no_framework_internals(response["message"])


class TestUnknownTypeMessages:
    """Unknown node/layer type errors must list the supported types, taken
    from LAYER_REGISTRY so the list cannot drift from it."""

    def test_legacy_unknown_node_type_lists_registry_types(self):
        from app.layers.registry import LAYER_REGISTRY

        input_t = tf.keras.Input(shape=(5,), name="in1")
        node = {"id": "z", "type": "customfoo", "data": {"params": {}}}
        with pytest.raises(ValueError) as exc_info:
            _build_layer(node, input_t)
        message = str(exc_info.value)
        assert "Unknown node type: customfoo (node z)" in message
        assert f"Supported layer types: {', '.join(sorted(LAYER_REGISTRY))}." in message

    def test_registry_generator_unknown_layer_type_lists_registry_types(self, monkeypatch):
        from app.generators.tensorflow_generator import TensorFlowGenerator, TensorFlowGeneratorError
        from app.ir.schema import DenseParams, IRNode
        from app.layers.registry import LAYER_REGISTRY

        node = IRNode(id="z", node_params=DenseParams(layer_type="dense", units=1))
        # layer_type is a Literal on the IR models, so a type the registry does
        # not know can only reach _build_layer if the two drift apart.
        monkeypatch.setattr(node.node_params, "layer_type", "foo")
        with pytest.raises(TensorFlowGeneratorError) as exc_info:
            TensorFlowGenerator()._build_layer(node)
        message = str(exc_info.value)
        assert "Unknown layer type: foo (node z)" in message
        assert f"Supported layer types: {', '.join(sorted(LAYER_REGISTRY))}." in message


class TestTensorFlowGeneratorAddAndDanglingInput:
    """Tests for TensorFlowGenerator handling of Add layers and connectivity errors."""

    def test_build_model_with_add_layer(self):
        from app.generators.tensorflow_generator import TensorFlowGenerator
        from app.ir.schema import AddParams, DenseParams, InputParams, IREdge, IRGraph, IRNode

        graph = IRGraph(
            nodes=[
                IRNode(id="in", node_params=InputParams(layer_type="input", shape=8)),
                IRNode(id="d1", node_params=DenseParams(layer_type="dense", units=16)),
                IRNode(id="d2", node_params=DenseParams(layer_type="dense", units=16)),
                IRNode(id="add", node_params=AddParams(layer_type="add")),
                IRNode(id="out", node_params=DenseParams(layer_type="dense", units=2)),
            ],
            edges=[
                IREdge(id="e1", source_id="in", target_id="d1"),
                IREdge(id="e2", source_id="in", target_id="d2"),
                IREdge(id="e3", source_id="d1", target_id="add"),
                IREdge(id="e4", source_id="d2", target_id="add"),
                IREdge(id="e5", source_id="add", target_id="out"),
            ],
        )
        model = TensorFlowGenerator().build_model(graph)
        assert model is not None
        assert model.output_shape == (None, 2)

    def test_add_layer_fewer_than_2_inputs_raises_generator_error(self):
        from app.generators.tensorflow_generator import TensorFlowGenerator, TensorFlowGeneratorError
        from app.ir.schema import AddParams, DenseParams, InputParams, IREdge, IRGraph, IRNode

        graph = IRGraph(
            nodes=[
                IRNode(id="in", node_params=InputParams(layer_type="input", shape=8)),
                IRNode(id="d1", node_params=DenseParams(layer_type="dense", units=16)),
                IRNode(id="add", node_params=AddParams(layer_type="add")),
            ],
            edges=[
                IREdge(id="e1", source_id="in", target_id="d1"),
                IREdge(id="e2", source_id="d1", target_id="add"),
            ],
        )
        with pytest.raises(TensorFlowGeneratorError, match="Add node add requires at least 2 inputs"):
            TensorFlowGenerator().build_model(graph)

    def test_dangling_input_raises_generator_error(self):
        from app.generators.tensorflow_generator import TensorFlowGenerator, TensorFlowGeneratorError
        from app.ir.schema import DenseParams, InputParams, IREdge, IRGraph, IRNode

        graph = IRGraph(
            nodes=[
                IRNode(id="in1", node_params=InputParams(layer_type="input", shape=8)),
                IRNode(id="in_orphan", node_params=InputParams(layer_type="input", shape=5)),
                IRNode(id="out", node_params=DenseParams(layer_type="dense", units=2)),
            ],
            edges=[
                IREdge(id="e1", source_id="in1", target_id="out"),
            ],
        )
        with pytest.raises(
            TensorFlowGeneratorError, match="Input layers are not connected to any other layer: in_orphan"
        ):
            TensorFlowGenerator().build_model(graph)

    def test_no_output_nodes_cycle_raises_generator_error(self):
        from app.generators.tensorflow_generator import TensorFlowGenerator, TensorFlowGeneratorError
        from app.ir.schema import DenseParams, InputParams, IREdge, IRGraph, IRNode

        graph = IRGraph(
            nodes=[
                IRNode(id="in1", node_params=InputParams(layer_type="input", shape=8)),
                IRNode(id="d1", node_params=DenseParams(layer_type="dense", units=4)),
                IRNode(id="d2", node_params=DenseParams(layer_type="dense", units=4)),
            ],
            edges=[
                IREdge(id="e1", source_id="in1", target_id="d1"),
                IREdge(id="e2", source_id="d1", target_id="d2"),
                IREdge(id="e3", source_id="d2", target_id="d1"),
            ],
        )
        with pytest.raises(TensorFlowGeneratorError, match="Model has no output layer"):
            TensorFlowGenerator().build_model(graph)

    def test_orphan_layer_raises_generator_error(self):
        from app.generators.tensorflow_generator import TensorFlowGenerator, TensorFlowGeneratorError
        from app.ir.schema import DenseParams, InputParams, IREdge, IRGraph, IRNode

        graph = IRGraph(
            nodes=[
                IRNode(id="in1", node_params=InputParams(layer_type="input", shape=8)),
                IRNode(id="d1", node_params=DenseParams(layer_type="dense", units=4)),
                IRNode(id="orphan_d", node_params=DenseParams(layer_type="dense", units=4)),
            ],
            edges=[
                IREdge(id="e1", source_id="in1", target_id="d1"),
            ],
        )
        with pytest.raises(
            TensorFlowGeneratorError,
            match="Model contains layers that are not connected to any input layer: orphan_d",
        ):
            TensorFlowGenerator().build_model(graph)

    def test_disconnected_subgraph_raises_generator_error(self):
        from app.generators.tensorflow_generator import TensorFlowGenerator, TensorFlowGeneratorError
        from app.ir.schema import DenseParams, InputParams, IREdge, IRGraph, IRNode

        graph = IRGraph(
            nodes=[
                IRNode(id="in1", node_params=InputParams(layer_type="input", shape=8)),
                IRNode(id="d1", node_params=DenseParams(layer_type="dense", units=4)),
                IRNode(id="orphan_a", node_params=DenseParams(layer_type="dense", units=4)),
                IRNode(id="orphan_b", node_params=DenseParams(layer_type="dense", units=2)),
            ],
            edges=[
                IREdge(id="e1", source_id="in1", target_id="d1"),
                IREdge(id="e2", source_id="orphan_a", target_id="orphan_b"),
            ],
        )
        with pytest.raises(
            TensorFlowGeneratorError,
            match=r"Model contains layers that are not connected to any input layer: orphan_a, orphan_b",
        ):
            TensorFlowGenerator().build_model(graph)

    def test_disconnected_cycle_raises_generator_error(self):
        from app.generators.tensorflow_generator import TensorFlowGenerator, TensorFlowGeneratorError
        from app.ir.schema import DenseParams, InputParams, IREdge, IRGraph, IRNode

        graph = IRGraph(
            nodes=[
                IRNode(id="in1", node_params=InputParams(layer_type="input", shape=8)),
                IRNode(id="d1", node_params=DenseParams(layer_type="dense", units=4)),
                IRNode(id="c1", node_params=DenseParams(layer_type="dense", units=4)),
                IRNode(id="c2", node_params=DenseParams(layer_type="dense", units=4)),
            ],
            edges=[
                IREdge(id="e1", source_id="in1", target_id="d1"),
                IREdge(id="e2", source_id="c1", target_id="c2"),
                IREdge(id="e3", source_id="c2", target_id="c1"),
            ],
        )
        with pytest.raises(
            TensorFlowGeneratorError,
            match=r"Model contains layers that are not connected to any input layer: c1, c2",
        ):
            TensorFlowGenerator().build_model(graph)

    def test_duplicate_node_id_raises_generator_error(self):
        from app.generators.tensorflow_generator import TensorFlowGenerator, TensorFlowGeneratorError
        from app.ir.schema import DenseParams, InputParams, IREdge, IRGraph, IRNode

        graph = IRGraph(
            nodes=[
                IRNode(id="dup", node_params=InputParams(layer_type="input", shape=8)),
                IRNode(id="dup", node_params=DenseParams(layer_type="dense", units=4)),
            ],
            edges=[IREdge(id="e1", source_id="dup", target_id="dup")],
        )
        with pytest.raises(TensorFlowGeneratorError, match="Duplicate node id in graph: dup"):
            TensorFlowGenerator().build_model(graph)

    def test_model_validate_and_save_services_reject_duplicate_node_ids(self):
        from unittest.mock import MagicMock

        from app.services.deep_learning import model_save_service, model_validate_service

        canvas = {
            "nodes": [
                {"id": "a", "type": "input", "data": {"params": {"shape": 4}}},
                {"id": "b", "type": "dense", "data": {"params": {"units": 8}}},
                {"id": "b", "type": "dense", "data": {"params": {"units": 2}}},
            ],
            "edges": [{"id": "e1", "source": "a", "target": "b"}],
        }

        val_body, val_status = model_validate_service(MagicMock(), {"model": canvas})
        assert val_status == 400
        assert val_body["success"] is False
        assert "Duplicate node ID: b" in val_body["message"]

        save_body, save_status = model_save_service(MagicMock(), canvas, "dup-node-test")
        assert save_status == 400
        assert save_body["success"] is False
        assert "Duplicate node ID: b" in save_body["message"]


def test_build_layer_rejects_non_positive_dimensions():
    """Dense units, MaxPool pool_size/stride, and Conv2D filter/kernel/stride must be >= 1."""
    input_1d = tf.keras.Input(shape=(4,), name="inp1d")
    with pytest.raises(ValueError, match="units.*>= 1"):
        _build_layer(_dense_node("d_bad", units=0), input_1d)

    input_3d = tf.keras.Input(shape=(8, 8, 3), name="inp3d")
    pool_node = {"id": "p_bad", "type": "custommaxpool", "data": {"params": {"pool_size": 0, "stride": 2}}}
    with pytest.raises(ValueError, match="pool_size.*>= 1"):
        _build_layer(pool_node, input_3d)

    conv_node = {
        "id": "c_bad",
        "type": "customconv",
        "data": {
            "params": {
                "filter": -4,
                "kernelX": 3,
                "kernelY": 3,
                "strideX": 1,
                "strideY": 1,
                "padding": "same",
                "activation": "relu",
            }
        },
    }
    with pytest.raises(ValueError, match="filter.*>= 1"):
        _build_layer(conv_node, input_3d)


class TestTensorFlowGeneratorGraphGuards:
    """TensorFlowGenerator must reject malformed edges, incompatible auto-merges, and cycles."""

    def test_self_loop_raises_generator_error(self):
        from app.generators.tensorflow_generator import TensorFlowGenerator, TensorFlowGeneratorError
        from app.ir.schema import DenseParams, InputParams, IREdge, IRGraph, IRNode

        graph = IRGraph(
            nodes=[
                IRNode(id="in1", node_params=InputParams(layer_type="input", shape=4)),
                IRNode(id="d1", node_params=DenseParams(layer_type="dense", units=4)),
            ],
            edges=[
                IREdge(id="e1", source_id="in1", target_id="d1"),
                IREdge(id="e2", source_id="d1", target_id="d1"),
            ],
        )
        with pytest.raises(TensorFlowGeneratorError, match="Self-loop detected on node d1"):
            TensorFlowGenerator().build_model(graph)

    def test_duplicate_edge_raises_generator_error(self):
        from app.generators.tensorflow_generator import TensorFlowGenerator, TensorFlowGeneratorError
        from app.ir.schema import DenseParams, InputParams, IREdge, IRGraph, IRNode

        graph = IRGraph(
            nodes=[
                IRNode(id="in1", node_params=InputParams(layer_type="input", shape=4)),
                IRNode(id="d1", node_params=DenseParams(layer_type="dense", units=4)),
            ],
            edges=[
                IREdge(id="e1", source_id="in1", target_id="d1"),
                IREdge(id="e2", source_id="in1", target_id="d1"),
            ],
        )
        with pytest.raises(TensorFlowGeneratorError, match="Duplicate edge from in1 to d1"):
            TensorFlowGenerator().build_model(graph)

    def test_auto_concatenate_shape_mismatch_raises_generator_error(self):
        from app.generators.tensorflow_generator import TensorFlowGenerator, TensorFlowGeneratorError
        from app.ir.schema import DenseParams, InputParams, IREdge, IRGraph, IRNode

        graph = IRGraph(
            nodes=[
                IRNode(id="in_img", node_params=InputParams(layer_type="input", shape=[28, 28, 1])),
                IRNode(id="in_vec", node_params=InputParams(layer_type="input", shape=10)),
                IRNode(id="d1", node_params=DenseParams(layer_type="dense", units=4)),
            ],
            edges=[
                IREdge(id="e1", source_id="in_img", target_id="d1"),
                IREdge(id="e2", source_id="in_vec", target_id="d1"),
            ],
        )
        with pytest.raises(TensorFlowGeneratorError, match="cannot merge incoming shapes"):
            TensorFlowGenerator().build_model(graph)

    def test_cycle_reports_cycle_error_not_disconnected(self):
        from app.generators.tensorflow_generator import TensorFlowGenerator, TensorFlowGeneratorError
        from app.ir.schema import DenseParams, InputParams, IREdge, IRGraph, IRNode

        graph = IRGraph(
            nodes=[
                IRNode(id="in1", node_params=InputParams(layer_type="input", shape=4)),
                IRNode(id="d1", node_params=DenseParams(layer_type="dense", units=4)),
                IRNode(id="d2", node_params=DenseParams(layer_type="dense", units=4)),
                IRNode(id="out", node_params=DenseParams(layer_type="dense", units=2)),
            ],
            edges=[
                IREdge(id="e1", source_id="in1", target_id="d1"),
                IREdge(id="e2", source_id="d1", target_id="d2"),
                IREdge(id="e3", source_id="d2", target_id="d1"),
                IREdge(id="e4", source_id="d2", target_id="out"),
            ],
        )
        with pytest.raises(TensorFlowGeneratorError, match="Cycle detected in graph"):
            TensorFlowGenerator().build_model(graph)
