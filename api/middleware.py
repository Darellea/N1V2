from __future__ import annotations

"""FastAPI middleware for correlation ID injection and API-key authentication.

* ``CorrelationIDMiddleware`` — injects/sets ``X-Correlation-ID`` on every request.
* ``APIKeyMiddleware`` — validates ``Authorization: Bearer <key>`` on non-exempt paths.
"""

import uuid
from typing import Any

import structlog
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

from infrastructure.config.models import N1V2Config
from infrastructure.security.secrets import SecretRef, resolve as secrets_resolve

logger = structlog.get_logger(__name__)

# Paths exempt from API-key authentication
_EXEMPT_PATHS: frozenset[str] = frozenset({"/health", "/ready"})


class CorrelationIDMiddleware(BaseHTTPMiddleware):
    """Injects / preserves ``X-Correlation-ID`` header for every request."""

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(self, request: Request, call_next: Any) -> Response:  # noqa: ANN401 — ASGI interface
        correlation_id = request.headers.get("X-Correlation-ID", str(uuid.uuid4()))
        structlog.contextvars.bind_contextvars(correlation_id=correlation_id)

        response = await call_next(request)
        response.headers["X-Correlation-ID"] = correlation_id

        structlog.contextvars.clear_contextvars()
        return response


class APIKeyMiddleware(BaseHTTPMiddleware):
    """Validates ``Authorization: Bearer <key>`` on non-exempt routes."""

    def __init__(self, app: ASGIApp, config: N1V2Config) -> None:
        super().__init__(app)
        self._api_key: str = config.api.api_key
        if self._api_key.startswith("$"):
            env_var = self._api_key[1:]
            self._api_key = secrets_resolve(
                SecretRef(env_var=env_var, required=True, redacted_hint="api_key"),
            )

    async def dispatch(self, request: Request, call_next: Any) -> Response:  # noqa: ANN401 — ASGI interface
        path = request.url.path.rstrip("/")
        if path in _EXEMPT_PATHS:
            return await call_next(request)

        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return await self._unauthorized(path)

        token = auth_header.removeprefix("Bearer ").strip()
        if token != self._api_key:
            return await self._unauthorized(path)

        return await call_next(request)

    async def _unauthorized(self, path: str) -> JSONResponse:
        correlation_id = structlog.contextvars.get_contextvars().get(
            "correlation_id", ""
        )
        logger.warning(
            "auth_failed",
            path=path,
            correlation_id=correlation_id,
        )
        return JSONResponse(
            status_code=401,
            content={"error": "Unauthorized", "code": 401},
        )