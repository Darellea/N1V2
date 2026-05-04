from __future__ import annotations

from collections import deque
from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from httpx import AsyncClient, ASGITransport

from api.routes import AppState, router
from infrastructure.observability.health import HealthRegistry, HealthStatus


@pytest.fixture
def app():
    app = FastAPI()
    app.include_router(router)
    return app


@pytest.fixture
def mock_bot_engine():
    engine = MagicMock()
    engine._mode = MagicMock()
    engine._mode.value = "paper"
    engine._strategies = []
    return engine


@pytest.fixture
def mock_portfolio_tracker():
    tracker = AsyncMock()
    tracker.snapshot.return_value = AsyncMock()
    snap = tracker.snapshot.return_value
    snap.positions = ()
    snap.total_unrealized_pnl = Decimal("0")
    snap.equity = Decimal("10000")
    return tracker


@pytest.fixture
def app_state(mock_bot_engine, mock_portfolio_tracker):
    return AppState(
        portfolio_tracker=mock_portfolio_tracker,
        health_registry=HealthRegistry(),
        bot_engine=mock_bot_engine,
        signal_buffer=deque(maxlen=100),
        start_time=datetime.now(UTC),
    )


@pytest.fixture
def client(app, app_state):
    app.dependency_overrides.clear()

    # Override the _get_app_state dependency
    from api.routes import _get_app_state

    app.dependency_overrides[_get_app_state] = lambda: app_state

    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


class TestHealthEndpoint:
    async def test_health_returns_200_with_status_field(self, client):
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data

    async def test_health_response_is_pydantic_model(self, client):
        response = await client.get("/health")
        data = response.json()
        assert isinstance(data, dict)


class TestReadyEndpoint:
    async def test_ready_returns_200_with_ready_and_components(self, client):
        response = await client.get("/ready")
        assert response.status_code == 200
        data = response.json()
        assert "ready" in data
        assert "components" in data

    async def test_ready_response_is_pydantic_model(self, client):
        response = await client.get("/ready")
        data = response.json()
        assert isinstance(data["ready"], bool)
        assert isinstance(data["components"], dict)


class TestStatusEndpoint:
    async def test_status_returns_200_with_required_fields(self, client):
        response = await client.get("/status")
        assert response.status_code == 200
        data = response.json()
        assert "mode" in data
        assert "uptime_seconds" in data
        assert "active_strategies" in data

    async def test_status_mode_is_paper(self, client):
        response = await client.get("/status")
        data = response.json()
        assert data["mode"] == "paper"


class TestPositionsEndpoint:
    async def test_positions_returns_200_with_positions_and_equity(self, client):
        response = await client.get("/positions")
        assert response.status_code == 200
        data = response.json()
        assert "positions" in data
        assert "equity" in data

    async def test_positions_equity_is_str(self, client):
        response = await client.get("/positions")
        data = response.json()
        assert isinstance(data["equity"], str)


class TestSignalsEndpoint:
    async def test_signals_returns_200_with_signals_and_count(self, client):
        response = await client.get("/signals")
        assert response.status_code == 200
        data = response.json()
        assert "signals" in data
        assert "count" in data

    async def test_signals_count_matches_buffer_contents(self, client, app_state, app):
        app_state.signal_buffer.append({
            "signal_id": "sig-001",
            "symbol": "BTC/USDT",
            "signal_type": "BUY",
            "confidence": "0.8",
            "bar_timestamp": datetime.now(UTC),
            "idempotency_key": "key-001",
        })

        from api.routes import _get_app_state

        try:
            app.dependency_overrides[_get_app_state] = lambda: app_state
            response = await client.get("/signals")
            data = response.json()
            assert data["count"] == 1
            assert len(data["signals"]) == 1
        finally:
            app.dependency_overrides.clear()


class TestPerformanceEndpoint:
    async def test_performance_returns_200_with_null_fields_when_no_report(self, client):
        response = await client.get("/performance")
        assert response.status_code == 200
        data = response.json()
        assert "total_trades" in data
        assert data["total_trades"] is None
        assert data["win_rate"] is None
        assert data["total_return"] is None


class TestResponseModels:
    async def test_all_endpoints_return_valid_json(self, client):
        endpoints = ["/health", "/ready", "/status", "/positions", "/signals", "/performance"]
        for endpoint in endpoints:
            response = await client.get(endpoint)
            assert response.status_code == 200, f"Endpoint {endpoint} failed"
            # Verify it's valid JSON
            data = response.json()
            assert isinstance(data, dict)