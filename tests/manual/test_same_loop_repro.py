"""Reproduction re-test: confirm no cross-event-loop RuntimeError
with uvicorn.Server.serve() on the same event loop as PortfolioTracker.

Run: python tests/manual/test_same_loop_repro.py
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import httpx
import uvicorn
from fastapi import FastAPI

from infrastructure.config.models import N1V2Config
from portfolio.tracker import PortfolioTracker


# Shared tracker for the endpoint
_tracker: PortfolioTracker | None = None


async def test() -> bool:
    global _tracker

    config = N1V2Config()
    event_bus = AsyncMock()
    event_bus.subscribe = AsyncMock()
    event_bus.unsubscribe = MagicMock()

    tracker = PortfolioTracker(config=config, event_bus=event_bus, client=None)
    tracker._cash = Decimal("100000")
    _tracker = tracker

    app = FastAPI()

    @app.get("/test/snapshot")
    async def test_snapshot():
        snap = await _tracker.snapshot()
        return {"equity": str(snap.equity)}

    cfg = uvicorn.Config(app, host="127.0.0.1", port=18999, log_level="error")
    server = uvicorn.Server(cfg)

    async def run_server():
        await server.serve()

    server_task = asyncio.create_task(run_server())
    await asyncio.sleep(2.0)

    async with httpx.AsyncClient() as client:
        # Phase 1: call API while lock is briefly held by another task
        print("=== Phase 1: API request overlaps with brief lock hold ===")

        async def hold_lock_briefly(delay: float):
            async with tracker._lock:
                await asyncio.sleep(delay)

        async def make_request(url: str, label: str) -> dict:
            try:
                resp = await client.get(url, timeout=10.0)
                data = resp.json()
                print(f"  {label}: {resp.status_code} {data}")
                return data
            except RuntimeError as e:
                return {"RUNTIME_ERROR": str(e)}

        # Launch concurrent: hold lock + make request
        lock_task = asyncio.create_task(hold_lock_briefly(0.5))
        await asyncio.sleep(0.1)  # ensure lock is acquired first
        api_task = asyncio.create_task(
            make_request("http://127.0.0.1:18999/test/snapshot", "API")
        )
        results = await asyncio.gather(lock_task, api_task)
        api_result = results[1]

        if "RUNTIME_ERROR" in api_result:
            print(f"  FAIL: RuntimeError on contented lock: {api_result}")
            server.should_exit = True
            await asyncio.sleep(0.5)
            server_task.cancel()
            try:
                await server_task
            except asyncio.CancelledError:
                pass
            return False
        print("  PASS: No RuntimeError during lock contention")

        # Phase 2: N cycles of lock/unlock with concurrent API requests
        print("=== Phase 2: 20 cycles of contention ===")
        for i in range(20):
            lock_task = asyncio.create_task(hold_lock_briefly(0.05))
            await asyncio.sleep(0.01)
            api_task = asyncio.create_task(
                make_request(
                    "http://127.0.0.1:18999/test/snapshot",
                    f"API cycle {i}",
                )
            )
            results = await asyncio.gather(lock_task, api_task)
            if "RUNTIME_ERROR" in results[1]:
                print(f"  FAIL: RuntimeError at cycle {i}")
                server.should_exit = True
                await asyncio.sleep(0.5)
                server_task.cancel()
                try:
                    await server_task
                except asyncio.CancelledError:
                    pass
                return False

        print("  PASS: No RuntimeError after 20 contention cycles")

    # Phase 3: clean shutdown via should_exit
    print("=== Phase 3: shutdown via should_exit ===")
    server.should_exit = True
    try:
        await asyncio.wait_for(server_task, timeout=5.0)
        print("  Server exited cleanly within 5s")
    except asyncio.TimeoutError:
        print("  Server did NOT exit within timeout — cancelling")
        server_task.cancel()
        try:
            await server_task
        except asyncio.CancelledError:
            pass

    print("\n=== ALL PASS ===")
    return True


if __name__ == "__main__":
    result = asyncio.run(test())
    msg = "PASS" if result else "FAIL"
    print(f"Overall result: {msg}")
    if not result:
        import sys
        sys.exit(1)
