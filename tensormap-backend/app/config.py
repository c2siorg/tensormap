"""Application configuration loaded from environment variables."""

from functools import lru_cache
from urllib.parse import urlparse

from pydantic import field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """App-wide settings populated from environment variables and .env file."""

    database_url: str
    secret_key: str
    cors_allowed_origins: str = "http://localhost:3300"
    upload_folder: str = "./data"
    max_content_length: int = 200 * 1024 * 1024
    api_base: str = "/api/v1"
    api_key: str | None = None
    debug: bool = False
    rate_limit_enabled: bool = True
    rate_limit_requests_per_minute: int = 300
    rate_limit_window_seconds: int = 60
    rate_limit_trusted_proxies: str = ""

    # Ignore unrelated environment variables injected by CI/container runtimes.
    model_config = {"env_file": ".env", "extra": "ignore"}

    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, v: str) -> str:
        """Ensure the database URL uses a recognised scheme."""
        # postgresql+asyncpg removed — engine is synchronous (sqlmodel.create_engine)
        allowed_schemes = ("postgresql", "postgresql+psycopg2", "sqlite")
        if not any(v.startswith(scheme) for scheme in allowed_schemes):
            raise ValueError(f"database_url must start with one of {allowed_schemes}. Got: {v!r}")
        return v

    @field_validator("cors_allowed_origins")
    @classmethod
    def validate_cors_origins(cls, v: str) -> str:
        """Ensure every CORS origin is a valid URL (or the wildcard '*')."""
        origins = [o.strip() for o in v.split(",") if o.strip()]
        for origin in origins:
            if origin == "*":
                continue
            parsed = urlparse(origin)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise ValueError(
                    f"Invalid CORS origin {origin!r}. Must be a full URL (e.g. 'https://example.com') or '*'."
                )
        return v

    @field_validator("rate_limit_requests_per_minute", "rate_limit_window_seconds")
    @classmethod
    def validate_positive_rate_limit(cls, v: int) -> int:
        """Ensure rate limit configuration values are positive integers."""
        if v < 1:
            raise ValueError(f"Rate limit configuration values must be >= 1. Got: {v!r}")
        return v

    @property
    def cors_allowed_origins_list(self) -> list[str]:
        """Parse the comma-separated CORS origins string into a list."""
        return [o.strip() for o in self.cors_allowed_origins.split(",") if o.strip()]

    @property
    def cors_allow_credentials(self) -> bool:
        """Disable credentials when wildcard '*' is present to comply with the CORS spec."""
        return "*" not in self.cors_allowed_origins_list

    @property
    def rate_limit_trusted_proxies_set(self) -> set[str]:
        """Parse the comma-separated trusted proxy IPs string into a set."""
        return {p.strip() for p in self.rate_limit_trusted_proxies.split(",") if p.strip()}


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (created once per process)."""
    return Settings()
