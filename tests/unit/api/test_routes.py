from __future__ import annotations

from collections import deque
from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from httpx import AsyncClient, ASGITransport

from api.routes._shared import AppState
from infrastructure.observability.health import HealthRegistry, HealthStatus


@pytest.fixture
def app():
    app = FastAPI()
    # Import router after AppState is defined to avoid circular import issues
    from api.routes import router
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
    snap = MagicMock()
    snap.balance = Decimal("10000")
    snap.equity = Decimal("10000")
    snap.used_margin = Decimal("0")
    snap.free_margin = Decimal("10000")
    snap.win_count = 5
    snap.loss_count = 3
    snap.avg_win = Decimal("2.0")
    snap.avg_loss = Decimal("1.0")
    snap.expectancy = Decimal("0.875")
    snap.open_position_count = 0
    snap.total_exposure_pct = Decimal("0")
    snap.positions = ()
    snap.total_unrealized_pnl = Decimal("0")
    tracker.snapshot = AsyncMock(return_value=snap)
    # Empty positions dict
    tracker._positions = {}  # noqa: SLF001
    tracker.get_open_positions = AsyncMock(return_value={})
    return tracker


@pytest.fixture
def empty_portfolio_tracker():
    tracker = AsyncMock()
    snap = MagicMock()
    snap.balance = Decimal("0")
    snap.equity = Decimal("0")
    snap.used_margin = Decimal("0")
    snap.free_margin = Decimal("0")
    snap.win_count = 0
    snap.loss_count = 0
    snap.avg_win = Decimal("0")
    snap.avg_loss = Decimal("0")
    snap.expectancy = Decimal("0")
    snap.open_position_count = 0
    snap.total_exposure_pct = Decimal("0")
    snap.positions = ()
    snap.total_unrealized_pnl = Decimal("0")
    tracker.snapshot = AsyncMock(return_value=snap)
    tracker._positions = {}  # noqa: SLF001
    tracker.get_open_positions = AsyncMock(return_value={})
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
def app_state_no_tracker(mock_bot_engine):
    return AppState(
        portfolio_tracker=None,  # type: ignore[assignment]
        health_registry=HealthRegistry(),
        bot_engine=mock_bot_engine,
        signal_buffer=deque(maxlen=100),
        start_time=datetime.now(UTC),
    )


@pytest.fixture
def client(app, app_state):
    app.dependency_overrides.clear()

    from api.routes._shared import _get_app_state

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
        response = await client.get("/performance/positions")
        assert response.status_code == 200
        data = response.json()
        assert "positions" in data
        assert "equity" in data

    async def test_positions_equity_is_str(self, client):
        response = await client.get("/performance/positions")
        data = response.json()
        assert isinstance(data["equity"], str)

    async def test_positions_503_when_tracker_none(self, app, app_state_no_tracker):
        app.dependency_overrides.clear()
        from api.routes._shared import _get_app_state
        app.dependency_overrides[_get_app_state] = lambda: app_state_no_tracker
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            response = await c.get("/performance/positions")
        assert response.status_code == 503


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

        from api.routes._shared import _get_app_state

        try:
            app.dependency_overrides[_get_app_state] = lambda: app_state
            response = await client.get("/signals")
            data = response.json()
            assert data["count"] == 1
            assert len(data["signals"]) == 1
        finally:
            app.dependency_overrides.clear()

    async def test_signals_by_symbol_returns_filtered_results(self, app, app_state):
        app_state.signal_buffer.append({
            "signal_id": "sig-001",
            "symbol": "BTCUSDT",
            "signal_type": "BUY",
            "confidence": "0.8",
            "bar_timestamp": datetime.now(UTC),
            "idempotency_key": "key-001",
        })
        app_state.signal_buffer.append({
            "signal_id": "sig-002",
            "symbol": "ETHUSDT",
            "signal_type": "SELL",
            "confidence": "0.6",
            "bar_timestamp": datetime.now(UTC),
            "idempotency_key": "key-002",
        })

        from api.routes._shared import _get_app_state

        app.dependency_overrides[_get_app_state] = lambda: app_state
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            response = await c.get("/signals/BTCUSDT")
        data = response.json()
        assert data["count"] == 1
        assert data["signals"][0]["symbol"] == "BTCUSDT"

    async def test_signals_empty_buffer(self, client):
        response = await client.get("/signals")
        data = response.json()
        assert data["count"] == 0
        assert data["signals"] == []


class TestPerformanceEndpoint:
    async def test_performance_returns_200_with_account_snapshot(self, client):
        response = await client.get("/performance")
        assert response.status_code == 200
        data = response.json()
        assert "balance" in data
        assert "equity" in data
        assert "win_count" in data
        assert "loss_count" in data
        assert "win_rate" in data

    async def test_performance_win_rate_calculation(self, client):
        response = await client.get("/performance")
        data = response.json()
        assert data["win_count"] == 5
        assert data["loss_count"] == 3
        # win_rate = 5/8 = 0.625
        assert data["win_rate"] == "0.6250"

    async def test_performance_503_when_tracker_none(self, app, app_state_no_tracker):
        app.dependency_overrides.clear()
        from api.routes._shared import _get_app_state
        app.dependency_overrides[_get_app_state] = lambda: app_state_no_tracker
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            response = await c.get("/performance")
        assert response.status_code == 503


class TestOrdersEndpoint:
    async def test_orders_returns_empty_list_with_message(self, client):
        response = await client.get("/orders")
        assert response.status_code == 200
        data = response.json()
        assert data["count"] == 0
        assert data["orders"] == []
        assert "message" in data


class TestResponseModels:
    async def test_all_endpoints_return_valid_json(self, client):
        endpoints = ["/health", "/ready", "/status", "/signals", "/performance", "/orders", "/performance/positions"]
        for endpoint in endpoints:
            response = await client.get(endpoint)
            assert response.status_code == 200, f"Endpoint {endpoint} failed with {response.status_code}"
            # Verify it's valid JSON
            data = response.json()
            assert isinstance(data, dict)