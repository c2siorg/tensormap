"""Tests for static model graph architecture comparison service and endpoint."""

import pytest
from fastapi.testclient import TestClient

from app.services.graph_comparison import compare_graph_architectures


def _make_canvas(dense_units: int = 32, extra_layer: bool = False) -> dict:
    nodes = [
        {"id": "n1", "type": "input", "data": {"params": {"shape": [10]}}},
        {"id": "n2", "type": "dense", "data": {"params": {"units": dense_units, "activation": "relu"}}},
    ]
    edges = [{"id": "e1", "source": "n1", "target": "n2"}]
    if extra_layer:
        nodes.append({"id": "n3", "type": "dense", "data": {"params": {"units": 4, "activation": "softmax"}}})
        edges.append({"id": "e2", "source": "n2", "target": "n3"})
    return {"canvas": {"nodes": nodes, "edges": edges}}


def test_compare_graph_architectures_detects_deltas_and_node_diffs():
    graph_a = _make_canvas(dense_units=16, extra_layer=False)
    graph_b = _make_canvas(dense_units=32, extra_layer=True)

    result = compare_graph_architectures(graph_a, graph_b)
    summary = result["summary"]

    assert summary["layer_count_a"] == 2
    assert summary["layer_count_b"] == 3
    assert summary["layer_count_delta"] == 1
    assert summary["total_params_b"] > summary["total_params_a"]
    assert summary["total_params_delta"] == summary["total_params_b"] - summary["total_params_a"]
    assert result["layer_type_counts"]["dense"]["count_a"] == 1
    assert result["layer_type_counts"]["dense"]["count_b"] == 2
    assert result["layer_type_counts"]["dense"]["delta"] == 1

    diffs = result["node_diffs"]
    assert diffs["unchanged_count"] == 1  # input n1 unchanged
    assert len(diffs["modified"]) == 1 and diffs["modified"][0]["node_id"] == "n2"
    assert len(diffs["added"]) == 1 and diffs["added"][0]["node_id"] == "n3"
    assert diffs["removed"] == []


def test_compare_graph_architectures_invalid_payload_raises():
    with pytest.raises(ValueError, match="graph_a"):
        compare_graph_architectures({"invalid": True}, _make_canvas())


def test_compare_graphs_endpoint_200_and_400(client: TestClient):
    resp = client.post(
        "/api/v1/layers/compare-graphs",
        json={"graph_a": _make_canvas(16), "graph_b": _make_canvas(64, extra_layer=True)},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["data"]["summary"]["layer_count_delta"] == 1

    bad_resp = client.post("/api/v1/layers/compare-graphs", json={"graph_a": _make_canvas(16)})
    assert bad_resp.status_code == 400


def test_compare_detects_same_cost_activation_change():
    graph_a = {
        "canvas": {
            "nodes": [
                {"id": "n1", "type": "input", "data": {"params": {"shape": [10]}}},
                {"id": "n2", "type": "dense", "data": {"params": {"units": 16, "activation": "relu"}}},
            ],
            "edges": [{"id": "e1", "source": "n1", "target": "n2"}],
        }
    }
    graph_b = {
        "canvas": {
            "nodes": [
                {"id": "n1", "type": "input", "data": {"params": {"shape": [10]}}},
                {"id": "n2", "type": "dense", "data": {"params": {"units": 16, "activation": "sigmoid"}}},
            ],
            "edges": [{"id": "e1", "source": "n1", "target": "n2"}],
        }
    }

    result = compare_graph_architectures(graph_a, graph_b)
    diffs = result["node_diffs"]
    assert [m["node_id"] for m in diffs["modified"]] == ["n2"]
    assert diffs["unchanged_count"] == 1


def test_compare_detects_same_shape_input_rewiring():
    nodes = [
        {"id": "in1", "type": "input", "data": {"params": {"shape": [8]}}},
        {"id": "in2", "type": "input", "data": {"params": {"shape": [8]}}},
        {"id": "d1", "type": "dense", "data": {"params": {"units": 4, "activation": "relu"}}},
    ]
    graph_a = {"canvas": {"nodes": nodes, "edges": [{"id": "e1", "source": "in1", "target": "d1"}]}}
    graph_b = {"canvas": {"nodes": nodes, "edges": [{"id": "e1", "source": "in2", "target": "d1"}]}}

    result = compare_graph_architectures(graph_a, graph_b)
    diffs = result["node_diffs"]
    assert [m["node_id"] for m in diffs["modified"]] == ["d1"]
    assert diffs["unchanged_count"] == 2
    assert "incoming_edges" in diffs["modified"][0]["changed_fields"]


def test_compare_detects_concatenate_edge_order_swap():
    nodes = [
        {"id": "in1", "type": "input", "data": {"params": {"shape": [8]}}},
        {"id": "in2", "type": "input", "data": {"params": {"shape": [4]}}},
        {"id": "cat", "type": "concatenate", "data": {"params": {"axis": -1}}},
    ]
    graph_a = {
        "canvas": {
            "nodes": nodes,
            "edges": [
                {"id": "e1", "source": "in1", "target": "cat"},
                {"id": "e2", "source": "in2", "target": "cat"},
            ],
        }
    }
    graph_b = {
        "canvas": {
            "nodes": nodes,
            "edges": [
                {"id": "e2", "source": "in2", "target": "cat"},
                {"id": "e1", "source": "in1", "target": "cat"},
            ],
        }
    }

    result = compare_graph_architectures(graph_a, graph_b)
    diffs = result["node_diffs"]
    assert [m["node_id"] for m in diffs["modified"]] == ["cat"]
    assert diffs["unchanged_count"] == 2
    assert diffs["modified"][0]["changed_fields"] == ["incoming_edges"]


def test_compare_handles_whitespace_node_ids_and_labels_invalid_graph_ir():
    graph_a = {
        "canvas": {
            "nodes": [
                {"id": " n1 ", "type": "input", "data": {"params": {"shape": [8]}}},
                {"id": " n2 ", "type": "dense", "data": {"params": {"units": 4, "activation": "relu"}}},
            ],
            "edges": [{"id": "e1", "source": " n1 ", "target": " n2 "}],
        }
    }
    graph_b = {
        "canvas": {
            "nodes": [
                {"id": " n1 ", "type": "input", "data": {"params": {"shape": [8]}}},
                {"id": " n2 ", "type": "dense", "data": {"params": {"units": 4, "activation": "sigmoid"}}},
            ],
            "edges": [{"id": "e1", "source": " n1 ", "target": " n2 "}],
        }
    }

    result = compare_graph_architectures(graph_a, graph_b)
    assert [m["node_id"] for m in result["node_diffs"]["modified"]] == [" n2 "]
    assert "config" in result["node_diffs"]["modified"][0]["changed_fields"]

    with pytest.raises(ValueError, match="graph_b\\.graph_ir"):
        compare_graph_architectures(_make_canvas(), {"graph_ir": {"nodes": "bad"}})


def test_compare_handles_unhashable_canvas_edge_without_crashing():
    bad_graph = {
        "canvas": {
            "nodes": [
                {"id": "n1", "type": "input", "data": {"params": {"shape": [8]}}},
                {"id": "n2", "type": "dense", "data": {"params": {"units": 4}}},
            ],
            "edges": [{"id": "e1", "source": ["n1"], "target": "n2"}],
        }
    }
    result = compare_graph_architectures(bad_graph, _make_canvas())
    assert result["summary"]["valid_a"] is False
    assert result["summary"]["valid_b"] is True
