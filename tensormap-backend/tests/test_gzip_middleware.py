"""Tests for GZip compression middleware configuration and HTTP behavior."""

import gzip
import uuid

import pytest
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.testclient import TestClient
from pydantic import ValidationError
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import Settings, get_settings
from app.main import app


def test_gzip_settings_defaults():
    """Settings expose sensible defaults for GZip threshold and compression level."""
    s = Settings(database_url="sqlite://", secret_key="test")
    assert s.gzip_minimum_size == 1000
    assert s.gzip_compress_level == 5


@pytest.mark.parametrize(
    ("minimum_size", "compress_level"),
    [
        (-1, 5),
        (1000, 0),
        (1000, 10),
    ],
)
def test_gzip_settings_validation_rejects_invalid_values(minimum_size: int, compress_level: int):
    """Out-of-range GZip settings fail Pydantic validation."""
    with pytest.raises(ValidationError):
        Settings(
            database_url="sqlite://",
            secret_key="test",
            gzip_minimum_size=minimum_size,
            gzip_compress_level=compress_level,
        )


def test_main_registers_gzip_middleware_innermost():
    """GZipMiddleware is registered once with configured kwargs and sits inside BaseHTTPMiddleware."""
    settings = get_settings()
    gzip_entries = [(idx, m) for idx, m in enumerate(app.user_middleware) if m.cls is GZipMiddleware]
    assert len(gzip_entries) == 1

    gzip_idx, gzip_middleware = gzip_entries[0]
    assert gzip_middleware.kwargs["minimum_size"] == settings.gzip_minimum_size
    assert gzip_middleware.kwargs["compresslevel"] == settings.gzip_compress_level

    # Starlette stores user_middleware from outermost (index 0) to innermost (last index).
    # GZipMiddleware must be placed inside BaseHTTPMiddleware wrappers so small responses
    # are not streamed with more_body=True (which would bypass minimum_size).
    base_http_indices = [
        idx
        for idx, m in enumerate(app.user_middleware)
        if isinstance(m.cls, type) and issubclass(m.cls, BaseHTTPMiddleware)
    ]
    assert all(gzip_idx > idx for idx in base_http_indices)


def test_large_response_compressed_when_client_accepts_gzip():
    """Large JSON payloads (e.g., layer registry) are gzip-compressed when requested."""
    client = TestClient(app)

    uncompressed_resp = client.get("/api/v1/layers/", headers={"Accept-Encoding": "identity"})
    assert uncompressed_resp.status_code == 200
    assert "content-encoding" not in uncompressed_resp.headers
    raw_json_bytes = uncompressed_resp.content
    assert len(raw_json_bytes) >= get_settings().gzip_minimum_size

    compressed_resp = client.get("/api/v1/layers/", headers={"Accept-Encoding": "gzip"})
    assert compressed_resp.status_code == 200
    assert compressed_resp.headers.get("content-encoding") == "gzip"
    assert "Accept-Encoding" in compressed_resp.headers.get("vary", "")
    assert compressed_resp.json() == uncompressed_resp.json()

    # Verify wire-level payload size via raw stream (without automatic decompression).
    with client.stream("GET", "/api/v1/layers/", headers={"Accept-Encoding": "gzip"}) as stream_resp:
        wire_bytes = b"".join(stream_resp.iter_raw())
    assert len(wire_bytes) < len(raw_json_bytes)
    assert gzip.decompress(wire_bytes) == raw_json_bytes


def test_small_response_below_minimum_size_is_not_compressed():
    """Small responses (like /health) below minimum_size remain uncompressed even with Accept-Encoding: gzip."""
    client = TestClient(app)

    resp = client.get("/health", headers={"Accept-Encoding": "gzip"})
    assert resp.status_code == 200
    assert len(resp.content) < get_settings().gzip_minimum_size
    assert "content-encoding" not in resp.headers


def test_gzip_preserves_request_id_and_cors_headers():
    """Outer tracing and CORS headers remain intact on compressed responses."""
    client = TestClient(app)
    origin = get_settings().cors_allowed_origins_list[0]
    req_id = str(uuid.uuid4())

    resp = client.get(
        "/api/v1/layers/",
        headers={
            "Accept-Encoding": "gzip",
            "Origin": origin,
            "X-Request-ID": req_id,
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("content-encoding") == "gzip"
    assert resp.headers.get("x-request-id") == req_id
    expected_origin = "*" if origin == "*" else origin
    assert resp.headers.get("access-control-allow-origin") == expected_origin
