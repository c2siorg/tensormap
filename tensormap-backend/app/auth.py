"""Optional shared API-key authentication for HTTP and Socket.IO clients."""

import secrets

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse


def api_key_valid(provided: str | None, expected: str | None) -> bool:
    if not expected:
        return True
    if not provided:
        return False
    return secrets.compare_digest(
        provided.encode("utf-8"),
        expected.encode("utf-8"),
    )


def extract_api_key(headers) -> str | None:
    key = headers.get("x-api-key")
    if key:
        return key
    authorization = headers.get("authorization") or ""
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() == "bearer" and token:
        return token
    return None


def socket_api_key(auth, environ: dict) -> str | None:
    if isinstance(auth, dict):
        for name in ("apiKey", "api_key", "X-API-Key", "api-key"):
            value = auth.get(name)
            if value:
                return str(value)
    return environ.get("HTTP_X_API_KEY")


class APIKeyMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, api_key: str | None, api_prefix: str = "/api/v1"):
        super().__init__(app)
        self.api_key = api_key
        self.api_prefix = api_prefix.rstrip("/")

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        protected = path == self.api_prefix or path.startswith(self.api_prefix + "/")
        if (
            not self.api_key
            or request.method == "OPTIONS"
            or not protected
            or api_key_valid(extract_api_key(request.headers), self.api_key)
        ):
            return await call_next(request)

        return JSONResponse(
            status_code=401,
            content={"success": False, "message": "Invalid or missing API key", "data": None},
            headers={"WWW-Authenticate": "Bearer"},
        )
