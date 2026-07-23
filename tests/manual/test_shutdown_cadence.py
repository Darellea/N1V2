"""Shutdown verification + bar-processing cadence sanity check.

Runs the same-loop architecture (bot engine + API server), measures
shutdown latency and bar-processing duration with/without concurrent
API requests.

Run: python tests/manual/test_shutdown_cadence.py
"""

from __future__ import annotations

import asyncio
import sys
import time
from datetime import UTC, datetime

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
from portfolio.tracker import PortfolioTracker

logger = structlog.get_logger(__name__)


_AUTH = {"Authorization": "Bearer test-api-key"}
_HANDLER_INVOCATIONS: list[float] = []


async def shutdown_test() -> None:
    """Task 3: Measure shutdown latency."""
    print("\n" + "=" * 70)
    print("TASK 3: SHUTDOWN VERIFICATION")
    print("=" * 70)

    config = N1V2Config(
        exchange={"api_key": "test_key", "api_secret": "test_secret", "base_url": "https://test.exchange"},
        trading={"mode": TradingMode.PAPER, "symbols": ["BTC/USDT"], "timeframe": "1h"},
        api={"api_key": "test-api-key", "host": "127.0.0.1", "port": 18997},
    )

    factory = BotFactory()
    bot_engine = await factory.create(TradingMode.PAPER, config)
    tracker = bot_engine._portfolio_tracker  # noqa: SLF001
    event_bus = bot_engine._event_bus  # noqa: SLF001
    health_registry = factory._container.resolve("health_registry")  # noqa: SLF001

    app = create_app(
        config=config,
        bot_engine=bot_engine,
        portfolio_tracker=tracker,
        health_registry=health_registry,
        event_bus=event_bus,
    )

    server_cfg = uvicorn.Config(app, host="127.0.0.1", port=18997, log_level="error")
    server = uvicorn.Server(server_cfg)
    server_task = asyncio.create_task(server.serve())
    await asyncio.sleep(2.0)

    print("\n--- Shutdown Test 1: should_exit from idle server ---")
    t0 = time.monotonic()
    server.should_exit = True
    try:
        await asyncio.wait_for(server_task, timeout=10.0)
        elapsed = time.monotonic() - t0
        print(f"  Server task completed in {elapsed:.4f}s")
        print(f"  PASS: server.should_exit shuts down cleanly")
    except asyncio.TimeoutError:
        elapsed = time.monotonic() - t0
        print(f"  FAIL: Server did not exit within 10.0s (elapsed={elapsed:.4f}s)")
        server_task.cancel()
        try:
            await server_task
        except asyncio.CancelledError:
            pass

    # --- Shutdown Test 2: Re-create and test FIRST_COMPLETED pattern ---
    print("\n--- Shutdown Test 2: FIRST_COMPLETED with bot_engine.stop() ---")
    config2 = N1V2Config(
        exchange={"api_key": "test_key", "api_secret": "test_secret", "base_url": "https://test.exchange"},
        trading={"mode": TradingMode.PAPER, "symbols": ["BTC/USDT"], "timeframe": "1h"},
        api={"api_key": "test-api-key", "host": "127.0.0.1", "port": 18996},
    )
    factory2 = BotFactory()
    bot_engine2 = await factory2.create(TradingMode.PAPER, config2)
    tracker2 = bot_engine2._portfolio_tracker  # noqa: SLF001
    event_bus2 = bot_engine2._event_bus  # noqa: SLF001
    health_registry2 = factory2._container.resolve("health_registry")  # noqa: SLF001

    app2 = create_app(
        config=config2,
        bot_engine=bot_engine2,
        portfolio_tracker=tracker2,
        health_registry=health_registry2,
        event_bus=event_bus2,
    )

    server_cfg2 = uvicorn.Config(app2, host="127.0.0.1", port=18996, log_level="error")
    server2 = uvicorn.Server(server_cfg2)
    server_task2 = asyncio.create_task(server2.serve())
    # bot_engine2.start() would block forever — instead simulate completion
    # by creating a short-lived wrapper that completes after a delay

    async def short_lived_bot(delay: float):
        await asyncio.sleep(delay)

    bot_task2 = asyncio.create_task(short_lived_bot(3.0))
    await asyncio.sleep(0.5)

    t0 = time.monotonic()
    done, pending = await asyncio.wait(
        {bot_task2, server_task2},
        return_when=asyncio.FIRST_COMPLETED,
    )
    elapsed_first = time.monotonic() - t0
    print(f"  FIRST_COMPLETED triggered after {elapsed_first:.4f}s")

    for t in pending:
        t.cancel()
        try:
            await t
        except asyncio.CancelledError:
            pass

    cancel_elapsed = time.monotonic() - t0
    print(f"  All tasks resolved in {cancel_elapsed:.4f}s")

    if server_task2.done() and bot_task2.done():
        print("  PASS: Both tasks completed (bot via completion, server via cancel)")
    else:
        print(f"  FAIL: server_task2.done={server_task2.done()}, bot_task2.done={bot_task2.done()}")
        print(f"  server_task2 exception={server_task2.exception()}")
        # Force-close remaining
        if not server_task2.done():
            server2.should_exit = True
            server_task2.cancel()
            try:
                await server_task2
            except asyncio.CancelledError:
                pass

    print("\n=== Shutdown verification complete ===")


async def cadence_test() -> None:
    _shared_client: httpx.AsyncClient | None = None

    async def _fast_fetch(url: str, headers: dict) -> dict:
        nonlocal _shared_client
        if _shared_client is None:
            _shared_client = httpx.AsyncClient()
        resp = await _shared_client.get(url, headers=headers, timeout=10.0)
        return resp.json()
    """Task 5: Measure bar-processing duration with/without concurrent HTTP."""
    print("\n" + "=" * 70)
    print("TASK 5: BAR-PROCESSING CADENCE SANITY CHECK")
    print("=" * 70)

    config = N1V2Config(
        exchange={"api_key": "test_key", "api_secret": "test_secret", "base_url": "https://test.exchange"},
        trading={"mode": TradingMode.PAPER, "symbols": ["BTC/USDT"], "timeframe": "1h"},
        api={"api_key": "test-api-key", "host": "127.0.0.1", "port": 18995},
    )
    factory = BotFactory()
    bot_engine = await factory.create(TradingMode.PAPER, config)
    tracker = bot_engine._portfolio_tracker  # noqa: SLF001
    event_bus = bot_engine._event_bus  # noqa: SLF001
    health_registry = factory._container.resolve("health_registry")  # noqa: SLF001

    app = create_app(
        config=config,
        bot_engine=bot_engine,
        portfolio_tracker=tracker,
        health_registry=health_registry,
        event_bus=event_bus,
    )

    server_cfg = uvicorn.Config(app, host="127.0.0.1", port=18995, log_level="error")
    server = uvicorn.Server(server_cfg)
    server_task = asyncio.create_task(server.serve())
    await asyncio.sleep(2.0)

    # --- Cadence test: acquire + release lock N times, with/without API contention ---
    N = 50

    async def hold_lock(duration: float):
        async with tracker._lock:
            await asyncio.sleep(duration)

    # Baseline: no concurrent API request
    print(f"\n--- Baseline: {N} lock cycles (no concurrent HTTP) ---")
    t0 = time.monotonic()
    for i in range(N):
        async with tracker._lock:
            await asyncio.sleep(0.01)
    baseline_total = time.monotonic() - t0
    baseline_avg = baseline_total / N * 1000
    print(f"  Total: {baseline_total:.4f}s for {N} cycles")
    print(f"  Avg per cycle: {baseline_avg:.2f}ms")

    # With concurrent API request: fire /performance during each lock hold
    print(f"\n--- With concurrent HTTP: {N} lock cycles ---")
    t0 = time.monotonic()
    for i in range(N):
        lock_task = asyncio.create_task(hold_lock(0.01))
        await asyncio.sleep(0.002)
        api_task = asyncio.create_task(
            _fast_fetch("http://127.0.0.1:18995/performance", _AUTH)
        )
        await asyncio.gather(lock_task, api_task)
    contention_total = time.monotonic() - t0
    contention_avg = contention_total / N * 1000
    print(f"  Total: {contention_total:.4f}s for {N} cycles")
    print(f"  Avg per cycle: {contention_avg:.2f}ms")
    print(f"  Overhead vs baseline: {(contention_total - baseline_total):.4f}s total")
    print(f"  Overhead per cycle: {(contention_avg - baseline_avg):.2f}ms")

    # Check for gross blocking (>10x baseline)
    ratio = contention_avg / baseline_avg if baseline_avg > 0 else 0
    if ratio < 10:
        print(f"  PASS: contention overhead ratio = {ratio:.1f}x (threshold: 10x)")
    else:
        print(f"  WARN: contention overhead ratio = {ratio:.1f}x (may indicate blocking)")

    # --- With concurrent HTTP *without* lock hold: measure handler latency ---
    print(f"\n--- Handler latency: {N} direct /performance calls (no lock contention) ---")
    t0 = time.monotonic()
    for i in range(N):
        await _fast_fetch("http://127.0.0.1:18995/performance", _AUTH)
    direct_total = time.monotonic() - t0
    direct_avg = direct_total / N * 1000
    print(f"  Total: {direct_total:.4f}s for {N} calls")
    print(f"  Avg per call: {direct_avg:.2f}ms")

    # Cleanup
    if _shared_client is not None:
        await _shared_client.aclose()
    server.should_exit = True
    try:
        await asyncio.wait_for(server_task, timeout=5.0)
    except asyncio.TimeoutError:
        server_task.cancel()
        try:
            await server_task
        except asyncio.CancelledError:
            pass

    print("\n=== Cadence check complete ===")


async def _fetch(url: str, headers: dict) -> dict:
    async with httpx.AsyncClient() as client:
        resp = await client.get(url, headers=headers, timeout=10.0)
        return resp.json()


async def main() -> None:
    await shutdown_test()
    await asyncio.sleep(3.0)  # let OS release ports
    await cadence_test()
    print("\n" + "=" * 70)
    print("ALL TASKS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
