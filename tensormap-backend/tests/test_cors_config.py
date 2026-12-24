"""Tests for CORS configuration and credentials handling."""

from starlette.middleware.cors import CORSMiddleware

from app.config import Settings
from app.main import app


def test_cors_allow_credentials_enabled_for_explicit_origins():
    """Explicit origins allow credentials."""
    s = Settings(
        database_url="sqlite://",
        secret_key="test",
        cors_allowed_origins="http://localhost:3300, https://app.example.com",
    )
    assert s.cors_allowed_origins_list == ["http://localhost:3300", "https://app.example.com"]
    assert s.cors_allow_credentials is True


def test_cors_allow_credentials_disabled_for_wildcard_origin():
    """Wildcard '*' origin disables allow_credentials to satisfy the CORS spec."""
    s_only_wildcard = Settings(
        database_url="sqlite://",
        secret_key="test",
        cors_allowed_origins="*",
    )
    assert s_only_wildcard.cors_allowed_origins_list == ["*"]
    assert s_only_wildcard.cors_allow_credentials is False

    s_mixed_wildcard = Settings(
        database_url="sqlite://",
        secret_key="test",
        cors_allowed_origins="http://localhost:3300, *",
    )
    assert s_mixed_wildcard.cors_allow_credentials is False


def test_main_cors_middleware_uses_settings_allow_credentials():
    """CORSMiddleware on FastAPI app must not combine wildcard '*' with allow_credentials=True."""
    cors_middlewares = [m for m in app.user_middleware if m.cls is CORSMiddleware]
    assert len(cors_middlewares) == 1
    kwargs = cors_middlewares[0].kwargs
    if "*" in kwargs["allow_origins"]:
        assert kwargs["allow_credentials"] is False
    else:
        assert kwargs["allow_credentials"] is True
