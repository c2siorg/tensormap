"""Endpoints that take a ``file_id`` must answer 404 when no such dataset exists."""

import pytest

MISSING_ID = "00000000-0000-0000-0000-000000000000"
UPLOAD = "/api/v1/data/upload/file"
PROCESS = "/api/v1/data/process"


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("DELETE", f"{UPLOAD}/{MISSING_ID}", None),
        ("GET", f"{UPLOAD}/{MISSING_ID}/download", None),
        ("POST", f"{PROCESS}/target", {"file_id": MISSING_ID, "target": "label"}),
        ("GET", f"{PROCESS}/target/{MISSING_ID}", None),
        ("DELETE", f"{PROCESS}/target/{MISSING_ID}", None),
        ("GET", f"{PROCESS}/data_metrics/{MISSING_ID}", None),
        ("GET", f"{PROCESS}/stats/{MISSING_ID}", None),
        ("GET", f"{PROCESS}/distribution/{MISSING_ID}", None),
        ("GET", f"{PROCESS}/correlation/{MISSING_ID}", None),
        ("GET", f"{PROCESS}/vif/{MISSING_ID}", None),
        ("GET", f"{PROCESS}/file/{MISSING_ID}", None),
        (
            "POST",
            f"{PROCESS}/preprocess/{MISSING_ID}",
            {"transformations": [{"transformation": "Drop Column", "feature": "x"}]},
        ),
        ("POST", f"{PROCESS}/revert/{MISSING_ID}", None),
        ("GET", f"{PROCESS}/backup/{MISSING_ID}", None),
        ("GET", f"{PROCESS}/image/{MISSING_ID}", None),
        ("PATCH", f"{PROCESS}/image/{MISSING_ID}", {"batch_size": 8}),
        ("GET", f"{PROCESS}/quality/{MISSING_ID}", None),
        ("GET", f"{PROCESS}/class-imbalance/{MISSING_ID}", None),
        ("GET", f"{PROCESS}/drift/{MISSING_ID}", None),
        ("GET", f"{PROCESS}/{MISSING_ID}/outliers", None),
        ("GET", f"{PROCESS}/schema/{MISSING_ID}", None),
    ],
)
def test_unknown_file_id_returns_404(client, method, path, body):
    response = client.request(method, path, json=body)

    assert response.status_code == 404
    assert response.json()["success"] is False
