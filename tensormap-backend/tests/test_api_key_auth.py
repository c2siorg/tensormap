import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.auth import APIKeyMiddleware, api_key_valid, extract_api_key, socket_api_key
from app.socketio_instance import dl_connect


def _client(api_key: str | None) -> TestClient:
    app = FastAPI()

    @app.get("/api/v1/ping")
    def ping():
        return {"ok": True}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    app.add_middleware(APIKeyMiddleware, api_key=api_key)
    return TestClient(app)


def test_requests_are_open_when_no_key_is_configured():
    client = _client(None)
    assert client.get("/api/v1/ping").status_code == 200


def test_protected_route_requires_x_api_key():
    client = _client("secret")
    assert client.get("/api/v1/ping").status_code == 401
    assert client.get("/api/v1/ping", headers={"X-API-Key": "secret"}).status_code == 200
    assert client.get("/api/v1/ping", headers={"X-API-Key": "wrong"}).status_code == 401


def test_bearer_token_is_accepted_and_health_stays_open():
    client = _client("secret")
    assert client.get("/api/v1/ping", headers={"Authorization": "Bearer secret"}).status_code == 200
    assert client.options("/api/v1/ping").status_code != 401
    assert client.get("/health").status_code == 200


def test_extract_api_key_and_socket_helpers():
    assert extract_api_key({"x-api-key": "abc"}) == "abc"
    assert extract_api_key({"authorization": "Bearer abc"}) == "abc"
    assert socket_api_key({"apiKey": "abc"}, {}) == "abc"
    assert socket_api_key(None, {"HTTP_X_API_KEY": "abc"}) == "abc"
    assert api_key_valid("abc", "abc")
    assert not api_key_valid("wrong", "abc")
    assert api_key_valid(None, None)


def test_non_ascii_http_key_is_rejected_without_server_error():
    client = _client("secret")
    assert client.get("/api/v1/ping", headers={b"X-API-Key": b"\xe9"}).status_code == 401
    assert client.get("/api/v1/ping", headers={b"Authorization": b"Bearer \xe9"}).status_code == 401


def test_socket_connect_rejects_missing_key(monkeypatch):
    class Settings:
        api_key = "secret"

    monkeypatch.setattr("app.socketio_instance.get_settings", lambda: Settings())

    with pytest.raises(ConnectionRefusedError):
        asyncio.run(dl_connect("sid", {}, {}))
    with pytest.raises(ConnectionRefusedError):
        asyncio.run(dl_connect("sid", {}, {"apiKey": "é"}))
    asyncio.run(dl_connect("sid", {}, {"apiKey": "secret"}))
