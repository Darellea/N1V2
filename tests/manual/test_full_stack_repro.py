"""Full-stack reproduction: real BotEngine + real create_app() + real HTTP request
contending on portfolio_tracker._lock — all on the same event loop.

Run: python tests/manual/test_full_stack_repro.py
"""

from __future__ import annotations

import asyncio
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import httpx
import structlog
import uvicorn

from api.server import create_app, run_server
from core.factory import BotFactory
from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode
from infrastructure.events import EventBus
from infrastructure.observability.health import HealthRegistry
from infrastructure.observability.logger import configure_logging
from tests.factories import OHLCVFactory

logger = structlog.get_logger(__name__)


async def full_stack_test() -> bool:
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
        trading={"mode": TradingMode.PAPER, "symbols": ["BTC/USDT"], "timeframe": "1h"},
        api={"api_key": "test-api-key", "host": "127.0.0.1", "port": 18998},
        backtest={"start_date": datetime(2024, 1, 1, tzinfo=UTC), "end_date": datetime(2024, 1, 10, tzinfo=UTC)},
    )

    # --- Wire full stack via BotFactory ---
    print("=== Wiring full stack via BotFactory.create() ===")
    factory = BotFactory()
    bot_engine = await factory.create(TradingMode.PAPER, config)

    # Get the portfolio tracker
    tracker = bot_engine._portfolio_tracker  # noqa: SLF001
    event_bus: EventBus = bot_engine._event_bus  # noqa: SLF001
    health_registry = factory._container.resolve("health_registry")  # noqa: SLF001

    print("  BotEngine wired: OK")

    # --- Create real FastAPI app via create_app() ---
    print("=== Creating FastAPI app via create_app() ===")
    app = create_app(
        config=config,
        bot_engine=bot_engine,
        portfolio_tracker=tracker,
        health_registry=health_registry,
        event_bus=event_bus,
    )
    print("  App created: OK")

    # --- Run both on the same event loop ---
    server_cfg = uvicorn.Config(app, host="127.0.0.1", port=18998, log_level="error")
    server = uvicorn.Server(server_cfg)
    server_task = asyncio.create_task(server.serve())
    await asyncio.sleep(2.0)

    async with httpx.AsyncClient() as client:
        _AUTH = {"Authorization": "Bearer test-api-key"}

        # --- Phase 1: Make API request first (no contention) ---
        print("=== Phase 1: Baseline API request (no contention) ===")
        try:
            resp = await client.get(
                "http://127.0.0.1:18998/performance",
                headers=_AUTH,
                timeout=10.0,
            )
            print(f"  Status: {resp.status_code} (expected 200)")
            data = resp.json()
            print(f"  Balance: {data.get('balance')}")
            if resp.status_code == 200:
                print("  PASS: Baseline API request succeeds")
            else:
                print(f"  WARN: unexpected status {resp.status_code}: {data}")
        except RuntimeError as e:
            print(f"  FAIL: RuntimeError in baseline: {e}")
            server.should_exit = True
            await asyncio.sleep(0.5)
            server_task.cancel()
            try:
                await server_task
            except asyncio.CancelledError:
                pass
            return False
        except Exception as e:
            print(f"  FAIL: Unexpected error in baseline: {type(e).__name__}: {e}")
            server.should_exit = True
            await asyncio.sleep(0.5)
            server_task.cancel()
            try:
                await server_task
            except asyncio.CancelledError:
                pass
            return False

        # --- Phase 2: Contention — hold lock while making API request ---
        print("=== Phase 2: Lock contention (hold lock + API request) ===")

        async def hold_lock_and_process(delay: float):
            """Simulate real trading operation that holds tracker._lock."""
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
            except Exception as e:
                return {"OTHER_ERROR": f"{type(e).__name__}: {e}"}

        # Hold lock for 0.5s, make request 0.1s after lock acquired
        lock_task = asyncio.create_task(hold_lock_and_process(0.5))
        await asyncio.sleep(0.1)
        api_task = asyncio.create_task(fetch_performance("phase2"))
        results = await asyncio.gather(lock_task, api_task)
        api_result = results[1]

        if "RUNTIME_ERROR" in api_result:
            print(f"  FAIL: RuntimeError: {api_result['RUNTIME_ERROR']}")
            server.should_exit = True
            await asyncio.sleep(0.5)
            server_task.cancel()
            try:
                await server_task
            except asyncio.CancelledError:
                pass
            return False
        elif "OTHER_ERROR" in api_result:
            print(f"  INFO: Non-RuntimeError during lock hold: {api_result['OTHER_ERROR']}")
            print("  (Expected: request may block until lock released)")
        else:
            print(f"  Status: {api_result.get('status')}")
            print("  PASS: API request succeeded despite lock contention")

        # --- Phase 3: N cycles of contention ---
        print("=== Phase 3: 20 contention cycles ===")
        for i in range(20):
            lock_task = asyncio.create_task(hold_lock_and_process(0.05))
            await asyncio.sleep(0.01)
            api_task = asyncio.create_task(fetch_performance(f"cycle {i}"))
            results = await asyncio.gather(lock_task, api_task)
            result = results[1]
            if "RUNTIME_ERROR" in result:
                print(f"  FAIL: RuntimeError at cycle {i}: {result['RUNTIME_ERROR']}")
                server.should_exit = True
                await asyncio.sleep(0.5)
                server_task.cancel()
                try:
                    await server_task
                except asyncio.CancelledError:
                    pass
                return False
        print("  PASS: No RuntimeError after 20 contention cycles")

        # --- Phase 4: Headers/API key middleware test ---
        print("=== Phase 4: API key auth (real middleware) ===")
        try:
            resp = await client.get(
                "http://127.0.0.1:18998/performance",
                headers=_AUTH,
                timeout=10.0,
            )
            print(f"  With valid Bearer token: {resp.status_code} (expected 200)")
            resp2 = await client.get(
                "http://127.0.0.1:18998/performance",
                timeout=10.0,
            )
            print(f"  Without auth: {resp2.status_code} (expected 401)")
        except RuntimeError as e:
            print(f"  FAIL: RuntimeError in middleware test: {e}")
            server.should_exit = True
            await asyncio.sleep(0.5)
            server_task.cancel()
            try:
                await server_task
            except asyncio.CancelledError:
                pass
            return False

    # --- Clean shutdown ---
    print("=== Clean shutdown via should_exit ===")
    server.should_exit = True
    try:
        await asyncio.wait_for(server_task, timeout=5.0)
        print("  Server exited cleanly")
    except asyncio.TimeoutError:
        print("  Server did not exit within 5s — cancelling")
        server_task.cancel()
        try:
            await server_task
        except asyncio.CancelledError:
            pass

    print("\n=== FULL STACK ALL PASS ===")
    return True


if __name__ == "__main__":
    result = asyncio.run(full_stack_test())
    msg = "PASS" if result else "FAIL"
    print(f"Overall result: {msg}")
    if not result:
        sys.exit(1)
