from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

from api.middleware import APIKeyMiddleware, CorrelationIDMiddleware
from infrastructure.config.models import N1V2Config


class TestCorrelationIDMiddleware:
    async def test_incoming_header_preserved_in_response(self):
        mock_app = AsyncMock()
        mock_app.return_value = Response()

        middleware = CorrelationIDMiddleware(mock_app)

        scope = {
            "type": "http",
            "method": "GET",
            "path": "/health",
            "headers": [(b"x-correlation-id", b"test-correlation-123")],
        }
        request = Request(scope)
        response = await middleware.dispatch(request, mock_app)

        assert response.headers.get("X-Correlation-ID") == "test-correlation-123"

    async def test_missing_header_generates_uuid4(self):
        mock_app = AsyncMock()
        mock_app.return_value = Response()

        middleware = CorrelationIDMiddleware(mock_app)

        scope = {
            "type": "http",
            "method": "GET",
            "path": "/health",
            "headers": [],
        }
        request = Request(scope)
        response = await middleware.dispatch(request, mock_app)

        corr_id = response.headers.get("X-Correlation-ID")
        assert corr_id is not None
        # Verify it's a valid UUID4
        parsed = uuid.UUID(corr_id)
        assert parsed.version == 4


class TestAPIKeyMiddleware:
    @pytest.fixture
    def config(self):
        return N1V2Config(
            exchange={"api_key": "test_key", "api_secret": "test_secret", "base_url": "https://test.exchange"},
            trading={"mode": "paper"},
            strategy={"symbols": ["BTC/USDT"], "timeframes": ["1h"]},
            ml={"model_dir": "tests/fixtures/models/"},
            api={"api_key": "valid-api-key-123"},
        )

    async def test_valid_key_passes_through(self, config):
        mock_app = AsyncMock()
        mock_app.return_value = Response()

        middleware = APIKeyMiddleware(mock_app, config)

        scope = {
            "type": "http",
            "method": "GET",
            "path": "/status",
            "headers": [(b"authorization", b"Bearer valid-api-key-123")],
        }
        request = Request(scope)
        response = await middleware.dispatch(request, mock_app)

        assert response.status_code == 200  # default Response status
        mock_app.assert_called_once()

    async def test_missing_authorization_returns_401(self, config):
        mock_app = AsyncMock()

        middleware = APIKeyMiddleware(mock_app, config)

        scope = {
            "type": "http",
            "method": "GET",
            "path": "/status",
            "headers": [],
        }
        request = Request(scope)
        response = await middleware.dispatch(request, mock_app)

        assert response.status_code == 401
        import json

        body = json.loads(response.body)
        assert body["error"] == "Unauthorized"
        assert body["code"] == 401

    async def test_wrong_key_returns_401(self, config):
        mock_app = AsyncMock()

        middleware = APIKeyMiddleware(mock_app, config)

        scope = {
            "type": "http",
            "method": "GET",
            "path": "/status",
            "headers": [(b"authorization", b"Bearer wrong-key")],
        }
        request = Request(scope)
        response = await middleware.dispatch(request, mock_app)

        assert response.status_code == 401

    async def test_health_path_bypasses_auth(self, config):
        mock_app = AsyncMock()
        mock_app.return_value = Response()

        middleware = APIKeyMiddleware(mock_app, config)

        scope = {
            "type": "http",
            "method": "GET",
            "path": "/health",
            "headers": [],
        }
        request = Request(scope)
        response = await middleware.dispatch(request, mock_app)

        assert response.status_code == 200
        mock_app.assert_called_once()

    async def test_ready_path_bypasses_auth(self, config):
        mock_app = AsyncMock()
        mock_app.return_value = Response()

        middleware = APIKeyMiddleware(mock_app, config)

        scope = {
            "type": "http",
            "method": "GET",
            "path": "/ready",
            "headers": [],
        }
        request = Request(scope)
        response = await middleware.dispatch(request, mock_app)

        assert response.status_code == 200
        mock_app.assert_called_once()

    async def test_failed_auth_logged_at_warning(self, config):
        mock_app = AsyncMock()

        middleware = APIKeyMiddleware(mock_app, config)

        scope = {
            "type": "http",
            "method": "GET",
            "path": "/status",
            "headers": [],
        }
        request = Request(scope)

        with patch("structlog.contextvars.get_contextvars", return_value={"correlation_id": "test-corr"}):
            with patch("api.middleware.logger.warning") as mock_logger:
                response = await middleware.dispatch(request, mock_app)
                assert response.status_code == 401
                mock_logger.assert_called_once_with(
                    "auth_failed",
                    path="/status",
                    correlation_id="test-corr",
                )