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
