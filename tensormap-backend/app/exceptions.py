"""Custom exception classes and global exception handlers for the API."""

import math
from http import HTTPStatus

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.shared.logging_config import get_logger

logger = get_logger(__name__)


class AppException(HTTPException):
    """Application-level HTTP exception with a user-facing message."""

    def __init__(self, status_code: int, message: str):
        super().__init__(status_code=status_code, detail=message)
        self.message = message


async def app_exception_handler(request: Request, exc: AppException) -> JSONResponse:
    """Handle AppException and return a standard JSON error response."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"success": False, "message": exc.message, "data": None},
    )


async def integrity_error_handler(request: Request, exc: IntegrityError) -> JSONResponse:
    """Handle SQLAlchemy IntegrityError (e.g. unique constraint violations) with a 409 response."""
    logger.warning(
        "Database integrity error on %s %s: %s",
        request.method,
        request.url.path,
        exc.orig,
    )
    return JSONResponse(
        status_code=409,
        content={"success": False, "message": "A conflicting record already exists.", "data": None},
    )


def _sanitize_json_value(value: object) -> object:
    """Recursively convert non-finite floats and non-JSON values into JSON-safe values."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Return a plain HTTPException in the standard envelope, keeping ``detail`` for clients that read it."""
    detail = _sanitize_json_value(exc.detail)
    is_text = isinstance(detail, str)
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "message": detail if is_text else HTTPStatus(exc.status_code).phrase,
            "data": None if is_text else detail,
            "detail": detail,
        },
        headers=exc.headers,
    )


async def validation_exception_handler(request: Request, exc: ValidationError) -> JSONResponse:
    """Handle Pydantic ValidationError and FastAPI RequestValidationError,
    returning a 422 response with field-level details."""
    # Both ValidationError and RequestValidationError have .errors() method
    try:
        errors = exc.errors()
    except Exception:
        # Fallback if errors() doesn't exist or fails
        errors = [{"type": "value_error", "msg": str(exc)}]

    logger.warning("Validation error on %s %s: %s", request.method, request.url.path, errors)

    # Sanitize errors to ensure JSON serializability
    sanitized_errors = []
    for error in errors:
        sanitized_error = {
            "type": error.get("type"),
            "loc": error.get("loc"),
            "msg": error.get("msg"),
            "input": _sanitize_json_value(error.get("input")),
        }
        # Convert ctx values to strings to avoid serialization issues
        if "ctx" in error and error["ctx"] is not None:
            try:
                sanitized_error["ctx"] = {k: str(v) for k, v in error["ctx"].items()}
            except (AttributeError, TypeError):
                # If ctx isn't a dict or can't be iterated, convert it to string
                sanitized_error["ctx"] = str(error["ctx"])
        sanitized_errors.append(sanitized_error)

    return JSONResponse(
        status_code=422,
        content={
            "success": False,
            "message": "Validation failed.",
            "data": sanitized_errors,
        },
    )


async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all handler for unhandled exceptions, returning a 500 response."""
    logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"success": False, "message": "Internal server error.", "data": None},
    )
