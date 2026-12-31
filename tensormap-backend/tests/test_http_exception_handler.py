"""Plain HTTPExceptions must be returned in the {success, message, data} envelope."""

import pytest

INVALID_GRAPH = {
    "nodes": [
        {
            "id": "n1",
            "node_params": {"layer_type": "input", "shape": [0]},
            "position": {"x": 0.0, "y": 0.0},
            "input_node_ids": [],
        }
    ],
    "edges": [],
}


@pytest.mark.parametrize(
    ("method", "path", "status", "message"),
    [
        ("GET", "/api/v1/model/analysis/missing/confusion-matrix", 404, "Training job not found"),
        ("GET", "/api/v1/model/export/missing/formats", 404, "Training job not found"),
        ("GET", "/api/v1/layers/missing", 404, "Layer type 'missing' not found."),
        ("GET", "/api/v1/no-such-route", 404, "Not Found"),
        ("DELETE", "/api/v1/layers/dense", 405, "Method Not Allowed"),
    ],
)
def test_error_uses_standard_envelope(client, method, path, status, message):
    response = client.request(method, path)

    assert response.status_code == status
    assert response.json() == {"success": False, "message": message, "data": None, "detail": message}


def test_exception_headers_are_kept(client):
    response = client.delete("/api/v1/layers/dense")

    assert response.headers["allow"] == "GET"


@pytest.mark.parametrize("route", ["validate-graph", "analyze-graph"])
def test_invalid_layer_params_return_422(client, route):
    """Pydantic keeps the raised ValueError in the error context, which json cannot serialize."""
    response = client.post(f"/api/v1/layers/{route}", json={"graph_ir": INVALID_GRAPH})

    assert response.status_code == 422
    body = response.json()
    assert body["success"] is False
    assert isinstance(body["message"], str)
    assert "must be >= 1" in body["data"][0]["msg"]
    assert body["detail"] == body["data"]
