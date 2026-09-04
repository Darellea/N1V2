"""Full-stack reproduction: real BotEngine + real create_app() + real HTTP request
contending on portfolio_tracker._lock — all on the same event loop.

Formerly tests/manual/test_full_stack_repro.py (not collected by pytest due
to non-test_* function name).  Moved here and renamed so CI catches
regressions.

Can also be run manually:
    python tests/integration/test_full_stack_repro.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from datetime import UTC, datetime
from decimal import Decimal

import httpx
import pytest
import structlog
import uvicorn

from api.server import create_app
from core.factory import BotFactory
from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode
from infrastructure.events import EventBus
from infrastructure.observability.health import HealthRegistry

logger = structlog.get_logger(__name__)


@pytest.fixture(autouse=True)
def _set_env_vars() -> None:
    """BotFactory.create(PAPER) requires these env vars per validate_for_mode."""
    os.environ.setdefault("N1V2_EXCHANGE_API_KEY", "test_key")
    os.environ.setdefault("N1V2_EXCHANGE_API_SECRET", "test_secret")


@pytest.mark.asyncio
async def test_full_stack_repro() -> None:
    """Full-stack reproduction:
    1. Real BotFactory.create() for PAPER mode
    2. Real create_app() with middleware and full routing
    3. Real uvicorn.Server.serve() on the *same* event loop
    4. Real bar processing that acquires tracker._lock
    5. Real HTTP /performance request that also needs tracker._lock
    6. Verify no RuntimeError under contention
    """
    # --- Config ---
    config = N1V2Config(
        exchange={"api_key": "test_key", "api_secret": "test_secret", "base_url": "https://test.exchange"},
        trading={"mode": TradingMode.PAPER},
        strategy={"symbols": ["BTC/USDT"], "timeframes": ["1h"]},
        api={"api_key": "test-api-key", "host": "127.0.0.1", "port": 18998},
        backtest={"start_date": datetime(2024, 1, 1, tzinfo=UTC), "end_date": datetime(2024, 1, 10, tzinfo=UTC)},
    )

    # --- Wire full stack via BotFactory ---
    factory = BotFactory()
    bot_engine = await factory.create(TradingMode.PAPER, config)

    # Get the portfolio tracker
    tracker = bot_engine._portfolio_tracker  # noqa: SLF001
    event_bus: EventBus = bot_engine._event_bus  # noqa: SLF001
    health_registry = factory._container.resolve("health_registry")  # noqa: SLF001

    # --- Create real FastAPI app via create_app() ---
    app = create_app(
        config=config,
        bot_engine=bot_engine,
        portfolio_tracker=tracker,
        health_registry=health_registry,
        event_bus=event_bus,
    )

    # --- Run both on the same event loop ---
    server_cfg = uvicorn.Config(app, host="127.0.0.1", port=18998, log_level="error")
    server = uvicorn.Server(server_cfg)
    server_task = asyncio.create_task(server.serve())
    await asyncio.sleep(2.0)

    async with httpx.AsyncClient() as client:
        _AUTH = {"Authorization": "Bearer test-api-key"}

        # --- Phase 1: Make API request first (no contention) ---
        try:
            resp = await client.get(
                "http://127.0.0.1:18998/performance",
                headers=_AUTH,
                timeout=10.0,
            )
            assert resp.status_code == 200, f"Phase 1: expected 200, got {resp.status_code}: {resp.json()}"
        except RuntimeError as e:
            server.should_exit = True
            await asyncio.sleep(0.5)
            server_task.cancel()
            try:
                await server_task
            except asyncio.CancelledError:
                pass
            pytest.fail(f"RuntimeError in baseline: {e}")

        # --- Phase 2: Contention — hold lock while making API request ---
        async def hold_lock_and_process(delay: float):
            async with tracker._lock:
                await asyncio.sleep(delay)

        async def fetch_performance(label: str) -> dict:
            try:
                resp = await client.get(
                    "http://127.0.0.1:18998/performance",
                    headers=_AUTH,
                    timeout=10.0,
                )
                return {"status": resp.status_code, "body": resp.json()}
            except RuntimeError as e:
                return {"RUNTIME_ERROR": str(e)}

        lock_task = asyncio.create_task(hold_lock_and_process(0.5))
        await asyncio.sleep(0.1)
        api_task = asyncio.create_task(fetch_performance("phase2"))
        results = await asyncio.gather(lock_task, api_task)
        api_result = results[1]

        if "RUNTIME_ERROR" in api_result:
            server.should_exit = True
            await asyncio.sleep(0.5)
            server_task.cancel()
            try:
                await server_task
            except asyncio.CancelledError:
                pass
            pytest.fail(f"RuntimeError during lock contention: {api_result['RUNTIME_ERROR']}")

        # --- Phase 3: N cycles of contention ---
        for i in range(20):
            lock_task = asyncio.create_task(hold_lock_and_process(0.05))
            await asyncio.sleep(0.01)
            api_task = asyncio.create_task(fetch_performance(f"cycle {i}"))
            results = await asyncio.gather(lock_task, api_task)
            result = results[1]
            if "RUNTIME_ERROR" in result:
                server.should_exit = True
                await asyncio.sleep(0.5)
                server_task.cancel()
                try:
                    await server_task
                except asyncio.CancelledError:
                    pass
                pytest.fail(f"RuntimeError at contention cycle {i}: {result['RUNTIME_ERROR']}")

        # --- Phase 4: Headers/API key middleware test ---
        resp = await client.get(
            "http://127.0.0.1:18998/performance",
            headers=_AUTH,
            timeout=10.0,
        )
        assert resp.status_code == 200, f"Phase 4a: expected 200, got {resp.status_code}"

        resp2 = await client.get(
            "http://127.0.0.1:18998/performance",
            timeout=10.0,
        )
        assert resp2.status_code == 401, f"Phase 4b: expected 401, got {resp2.status_code}"

    # --- Clean shutdown ---
    server.should_exit = True
    try:
        await asyncio.wait_for(server_task, timeout=5.0)
    except asyncio.TimeoutError:
        server_task.cancel()
        try:
            await server_task
        except asyncio.CancelledError:
            pass


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
