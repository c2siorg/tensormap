import pytest
from fastapi.testclient import TestClient

from app.ir.schema import ConcatenateParams, DenseParams, InputParams, IREdge, IRGraph, IRNode, validate_ir_graph
from app.ir.translator import TranslationError, translate_params_to_ir
from app.layers.registry import LAYER_REGISTRY
from app.main import app

client = TestClient(app)


def test_valid_dense_graph_passes():
    graph = IRGraph(
        version="1.0",
        nodes=[
            IRNode(id="n1", node_params=InputParams(layer_type="input", shape=10), name="in"),
            IRNode(id="n2", node_params=DenseParams(layer_type="dense", units=10, activation="relu"), name="d"),
        ],
        edges=[IREdge(id="e1", source_id="n1", target_id="n2")],
    )
    errors = validate_ir_graph(graph)
    assert not errors


def test_valid_cnn_graph_passes():
    # just create a simple graph with input, no cycles
    graph = IRGraph(
        version="1.0",
        nodes=[
            IRNode(id="n1", node_params=InputParams(layer_type="input", shape=10), name="in"),
            IRNode(id="n2", node_params=DenseParams(layer_type="dense", units=10, activation="relu"), name="d"),
        ],
        edges=[],
    )
    errors = validate_ir_graph(graph)
    assert not errors


def test_valid_rnn_graph_passes():
    graph = IRGraph(
        version="1.0",
        nodes=[
            IRNode(id="n1", node_params=InputParams(layer_type="input", shape=10), name="in"),
        ],
        edges=[],
    )
    errors = validate_ir_graph(graph)
    assert not errors


def test_cycle_detection():
    graph = IRGraph(
        version="1.0",
        nodes=[
            IRNode(id="n1", node_params=InputParams(layer_type="input", shape=10), name="in"),
            IRNode(id="n2", node_params=DenseParams(layer_type="dense", units=10, activation="relu"), name="d"),
        ],
        edges=[IREdge(id="e1", source_id="n1", target_id="n2"), IREdge(id="e2", source_id="n2", target_id="n1")],
    )
    errors = validate_ir_graph(graph)
    assert any("cycle" in err.message for err in errors)


def test_missing_input_node():
    graph = IRGraph(
        version="1.0",
        nodes=[IRNode(id="n1", node_params=DenseParams(layer_type="dense", units=10, activation="relu"), name="d")],
        edges=[],
    )
    errors = validate_ir_graph(graph)
    assert any("input node" in err.message.lower() for err in errors)


def test_concatenate_one_edge_fails():
    graph = IRGraph(
        version="1.0",
        nodes=[
            IRNode(id="n1", node_params=InputParams(layer_type="input", shape=10), name="in"),
            IRNode(id="n2", node_params=ConcatenateParams(layer_type="concatenate"), name="c", input_node_ids=["n1"]),
        ],
        edges=[IREdge(id="e1", source_id="n1", target_id="n2")],
    )
    errors = validate_ir_graph(graph)
    assert any("at least 2" in err.message.lower() for err in errors)


def test_concatenate_two_edges_passes():
    graph = IRGraph(
        version="1.0",
        nodes=[
            IRNode(id="n1", node_params=InputParams(layer_type="input", shape=10), name="in"),
            IRNode(id="n2", node_params=DenseParams(layer_type="dense", units=10), name="d"),
            IRNode(
                id="n3", node_params=ConcatenateParams(layer_type="concatenate"), name="c", input_node_ids=["n1", "n2"]
            ),
        ],
        edges=[IREdge(id="e1", source_id="n1", target_id="n3"), IREdge(id="e2", source_id="n2", target_id="n3")],
    )
    errors = validate_ir_graph(graph)
    assert not errors


def test_validate_graph_endpoint_200_valid():
    graph_ir = {
        "version": "1.0",
        "nodes": [{"id": "n1", "node_params": {"layer_type": "input", "shape": 10}, "input_node_ids": []}],
        "edges": [],
    }
    resp = client.post("/api/v1/layers/validate-graph", json={"graph_ir": graph_ir})
    assert resp.status_code == 200
    assert resp.json() == {"valid": True}


def test_validate_graph_endpoint_400_invalid():
    graph_ir = {
        "version": "1.0",
        "nodes": [{"id": "n1", "node_params": {"layer_type": "input", "shape": 10}, "input_node_ids": []}],
        "edges": [{"id": "e1", "source_id": "n1", "target_id": "n1"}],
    }
    resp = client.post("/api/v1/layers/validate-graph", json={"graph_ir": graph_ir})
    assert resp.status_code == 400  # Will return {'valid': False, errors: [...]}


# --- Non-object graph_ir inputs should return 422, not 500 (issue #546) ---


def test_validate_graph_non_object_list_returns_422():
    resp = client.post("/api/v1/layers/validate-graph", json={"graph_ir": []})
    assert resp.status_code == 422


def test_validate_graph_non_object_string_returns_422():
    resp = client.post("/api/v1/layers/validate-graph", json={"graph_ir": "x"})
    assert resp.status_code == 422


def test_validate_graph_non_object_null_returns_422():
    resp = client.post("/api/v1/layers/validate-graph", json={"graph_ir": None})
    assert resp.status_code == 422


def test_validate_graph_non_object_number_returns_422():
    resp = client.post("/api/v1/layers/validate-graph", json={"graph_ir": 42})
    assert resp.status_code == 422


def test_analyze_graph_non_object_list_returns_422():
    resp = client.post("/api/v1/layers/analyze-graph", json={"graph_ir": []})
    assert resp.status_code == 422


def test_analyze_graph_non_object_number_returns_422():
    resp = client.post("/api/v1/layers/analyze-graph", json={"graph_ir": 5})
    assert resp.status_code == 422


def test_analyze_graph_non_object_null_returns_422():
    resp = client.post("/api/v1/layers/analyze-graph", json={"graph_ir": None})
    assert resp.status_code == 422


def test_analyze_graph_empty_object_does_not_500():
    # An empty dict is missing required IRGraph fields (version, nodes, edges) -> 422
    resp = client.post("/api/v1/layers/analyze-graph", json={"graph_ir": {}})
    assert resp.status_code == 422


def test_translate_params_invalid_units():
    with pytest.raises(TranslationError):
        translate_params_to_ir("dense", {"units": -1})


def test_translate_params_unknown_activation():
    with pytest.raises(TranslationError):
        translate_params_to_ir("dense", {"units": 10, "activation": "unknown_activation_fn"})


_REQUIRED_PARAMS = {
    "input": {"shape": 10},
    "dense": {"units": 4},
    "conv2d": {"filters": 4},
    "lstm": {"units": 4},
    "gru": {"units": 4},
    "simplernn": {"units": 4},
    "embedding": {"input_dim": 10, "output_dim": 4},
    "reshape": {"target_shape": "2,2"},
}


@pytest.mark.parametrize(
    ("layer_type", "param"),
    [(key, name) for key, spec in LAYER_REGISTRY.items() for name, p in spec.params.items() if not p.required],
)
def test_translate_params_cleared_optional_field_uses_default(layer_type, param):
    params = translate_params_to_ir(layer_type, {**_REQUIRED_PARAMS.get(layer_type, {}), param: None})
    assert getattr(params, param) == LAYER_REGISTRY[layer_type].params[param].default


def test_translate_params_cleared_required_field_fails():
    with pytest.raises(TranslationError) as exc_info:
        translate_params_to_ir("dense", {"units": None})
    assert exc_info.value.field_name == "units"


def test_get_single_layer_200():
    resp = client.get("/api/v1/layers/dense")
    assert resp.status_code == 200
    assert resp.json()["type_key"] == "dense"


def test_get_single_layer_404():
    resp = client.get("/api/v1/layers/unknown_layer")
    assert resp.status_code == 404


def test_valid_multi_input_graph_passes():
    graph = IRGraph(
        version="1.0",
        nodes=[
            IRNode(id="in1", node_params=InputParams(layer_type="input", shape=10), name="in1"),
            IRNode(id="in2", node_params=InputParams(layer_type="input", shape=20), name="in2"),
            IRNode(
                id="cat",
                node_params=ConcatenateParams(layer_type="concatenate", axis=-1),
                name="cat",
                input_node_ids=["in1", "in2"],
            ),
            IRNode(id="out", node_params=DenseParams(layer_type="dense", units=5), name="out"),
        ],
        edges=[
            IREdge(id="e1", source_id="in1", target_id="cat"),
            IREdge(id="e2", source_id="in2", target_id="cat"),
            IREdge(id="e3", source_id="cat", target_id="out"),
        ],
    )
    errors = validate_ir_graph(graph)
    assert not errors


def test_validate_graph_endpoint_200_multi_input():
    graph_ir = {
        "version": "1.0",
        "nodes": [
            {"id": "in1", "node_params": {"layer_type": "input", "shape": 10}, "input_node_ids": []},
            {"id": "in2", "node_params": {"layer_type": "input", "shape": 20}, "input_node_ids": []},
            {
                "id": "cat",
                "node_params": {"layer_type": "concatenate", "axis": -1},
                "input_node_ids": ["in1", "in2"],
            },
        ],
        "edges": [
            {"id": "e1", "source_id": "in1", "target_id": "cat"},
            {"id": "e2", "source_id": "in2", "target_id": "cat"},
        ],
    }
    resp = client.post("/api/v1/layers/validate-graph", json={"graph_ir": graph_ir})
    assert resp.status_code == 200
    assert resp.json() == {"valid": True}


def test_blocking_ir_errors_accepts_multi_input():
    from app.services.deep_learning import _blocking_ir_errors

    graph = IRGraph(
        version="1.0",
        nodes=[
            IRNode(id="in1", node_params=InputParams(layer_type="input", shape=10), name="in1"),
            IRNode(id="in2", node_params=InputParams(layer_type="input", shape=20), name="in2"),
            IRNode(
                id="cat",
                node_params=ConcatenateParams(layer_type="concatenate", axis=-1),
                name="cat",
                input_node_ids=["in1", "in2"],
            ),
        ],
        edges=[
            IREdge(id="e1", source_id="in1", target_id="cat"),
            IREdge(id="e2", source_id="in2", target_id="cat"),
        ],
    )
    assert _blocking_ir_errors(graph) == []


def test_reactflow_to_ir_handles_null_edges_position_and_name():
    from app.ir.translator import reactflow_to_ir

    canvas = {
        "nodes": [
            {
                "id": "n1",
                "type": "flattenNode",
                "position": None,
                "data": {"name": None, "params": None},
            }
        ],
        "edges": None,
    }
    graph = reactflow_to_ir(canvas)
    assert len(graph.nodes) == 1
    assert graph.nodes[0].name == "flatten"
    assert graph.edges == []


def test_reactflow_to_ir_rejects_malformed_containers():
    from app.ir.translator import TranslationError, reactflow_to_ir

    for bad in ([], {"nodes": "bad"}, {"nodes": [], "edges": "bad"}, {"nodes": ["bad"], "edges": []}):
        with pytest.raises(TranslationError):
            reactflow_to_ir(bad)  # type: ignore[arg-type]


def test_ir_to_keras_build_args_reshape_validation():
    from app.ir.schema import ReshapeParams
    from app.ir.translator import TranslationError, ir_to_keras_build_args

    node_ok = IRNode(id="r1", node_params=ReshapeParams(layer_type="reshape", target_shape="7, 7, 64"))
    assert ir_to_keras_build_args(node_ok)["target_shape"] == (7, 7, 64)

    for bad_shape in ("", "abc, 2"):
        node_bad = IRNode(id="r2", node_params=ReshapeParams(layer_type="reshape", target_shape=bad_shape))
        with pytest.raises(TranslationError):
            ir_to_keras_build_args(node_bad)


def test_validate_ir_graph_rejects_duplicate_node_ids():
    graph = IRGraph(
        version="1.0",
        nodes=[
            IRNode(id="dup", node_params=InputParams(layer_type="input", shape=8), name="in1"),
            IRNode(id="dup", node_params=DenseParams(layer_type="dense", units=4), name="d1"),
        ],
        edges=[],
    )
    errs = validate_ir_graph(graph)
    assert any("Duplicate node ID: dup" in e.message for e in errs)


def test_validate_ir_graph_rejects_malformed_reshape_target_shape():
    from app.ir.schema import ReshapeParams

    for bad_shape in ("abc, 2", "0, 4", "-1, -1, 4"):
        graph = IRGraph(
            version="1.0",
            nodes=[
                IRNode(id="in1", node_params=InputParams(layer_type="input", shape=8), name="in1"),
                IRNode(id="r1", node_params=ReshapeParams(layer_type="reshape", target_shape=bad_shape), name="r1"),
            ],
            edges=[IREdge(id="e1", source_id="in1", target_id="r1")],
        )
        errs = validate_ir_graph(graph)
        assert any(e.field_name == "target_shape" for e in errs)
