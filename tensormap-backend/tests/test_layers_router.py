"""Tests for the /api/v1/layers router."""

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app


def _valid_graph_ir() -> dict:
    return {
        "nodes": [
            {
                "id": "n1",
                "node_params": {"layer_type": "input", "shape": [4]},
                "position": {"x": 0.0, "y": 0.0},
                "input_node_ids": [],
            },
            {
                "id": "n2",
                "node_params": {"layer_type": "dense", "units": 8, "activation": "relu"},
                "position": {"x": 100.0, "y": 0.0},
                "input_node_ids": ["n1"],
            },
        ],
        "edges": [{"id": "e1", "source_id": "n1", "target_id": "n2"}],
    }


def test_get_layer_registry_and_spec():
    """GET /api/v1/layers/ returns categories and layers; unknown type returns 404."""
    client = TestClient(app)

    resp = client.get("/api/v1/layers/")
    assert resp.status_code == 200
    payload = resp.json()
    assert "categories" in payload
    assert "layers" in payload

    spec_resp = client.get("/api/v1/layers/dense")
    assert spec_resp.status_code == 200
    assert spec_resp.json()["type_key"] == "dense"

    missing_resp = client.get("/api/v1/layers/nonexistent_layer")
    assert missing_resp.status_code == 404


def test_validate_graph_valid_and_missing_body():
    """POST /api/v1/layers/validate-graph accepts valid IR and rejects missing graph_ir."""
    client = TestClient(app)

    missing_resp = client.post("/api/v1/layers/validate-graph", json={})
    assert missing_resp.status_code == 400
    assert "graph_ir" in missing_resp.json()["detail"]

    ok_resp = client.post("/api/v1/layers/validate-graph", json={"graph_ir": _valid_graph_ir()})
    assert ok_resp.status_code == 200
    assert ok_resp.json() == {"valid": True}


def test_validate_graph_hides_internal_exception_details():
    """Unexpected errors during validate_ir_graph return a generic 500 without leaking internals."""
    client = TestClient(app)

    with patch("app.routers.layers.validate_ir_graph", side_effect=RuntimeError("/secret/path/boom")):
        resp = client.post("/api/v1/layers/validate-graph", json={"graph_ir": _valid_graph_ir()})

    assert resp.status_code == 500
    assert resp.json()["detail"] == "Graph validation failed."
    assert "/secret/path/boom" not in resp.text


def test_analyze_graph_endpoint():
    """POST /api/v1/layers/analyze-graph accepts graph_ir and rejects empty body."""
    client = TestClient(app)

    bad_resp = client.post("/api/v1/layers/analyze-graph", json={})
    assert bad_resp.status_code == 400

    ok_resp = client.post("/api/v1/layers/analyze-graph", json={"graph_ir": _valid_graph_ir()})
    assert ok_resp.status_code == 200
    data = ok_resp.json()
    assert "nodes" in data
