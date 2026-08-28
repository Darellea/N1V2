from __future__ import annotations

import asyncio
import signal
from unittest.mock import AsyncMock, MagicMock, patch
from typing import Callable

import pytest

from core.runtime import RuntimeCoordinator, install_signal_handlers
from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode
from infrastructure.events import EventBus
from tests.conftest import FakeEventBus
from typing import Any


def _make_config(mode: TradingMode = TradingMode.PAPER) -> N1V2Config:
    cfg = N1V2Config()
    cfg.trading.mode = mode
    cfg.strategy.symbols = ["BTC/USDT"]
    from infrastructure.enums import Timeframe

    cfg.strategy.timeframes = [Timeframe.H1]
    cfg.exchange.base_url = "https://test.exchange"
    return cfg


def _make_runtime(
    mode: TradingMode = TradingMode.PAPER,
    **overrides: Any,
) -> tuple[RuntimeCoordinator, FakeEventBus, N1V2Config]:
    cfg = _make_config(mode)
    bus = FakeEventBus()
    defaults: dict[str, Any] = {
        "mode": mode,
        "config": cfg,
        "event_bus": bus,
        "watchdog": AsyncMock(),
        "portfolio_tracker": AsyncMock(),
        "executor": AsyncMock(),
        "alerting": AsyncMock(),
        "circuit_breaker": None,
    }
    defaults.update(overrides)
    # alerting.write_paper_report must be awaitable
    defaults["alerting"].write_paper_report = AsyncMock()
    defaults["portfolio_tracker"].start = AsyncMock()
    defaults["portfolio_tracker"].stop = AsyncMock()
    defaults["watchdog"].start = AsyncMock()
    defaults["watchdog"].stop = AsyncMock()
    defaults["executor"].cancel_open_orders = AsyncMock(return_value=0)
    rt = RuntimeCoordinator(**defaults)
    return rt, bus, cfg


class TestStopEarlyReturn:
    async def test_stop_sets_event_and_second_call_noop(self) -> None:
        rt, _bus, _cfg = _make_runtime()
        assert not rt._shutdown_event.is_set()
        await rt.stop()
        assert rt._shutdown_event.is_set()
        # second call early-return
        await rt.stop()
        assert rt._shutdown_event.is_set()

    async def test_signal_handler_calls_stop(self) -> None:
        rt, _bus, _cfg = _make_runtime()
        assert not rt._shutdown_event.is_set()
        await rt._signal_handler(signal.SIGTERM)
        assert rt._shutdown_event.is_set()

    async def test_on_shutdown_requested_sets_event(self) -> None:
        rt, _bus, _cfg = _make_runtime()
        event = MagicMock()
        event.payload = {"component": "watchdog", "reason": "fail"}
        await rt._on_shutdown_requested(event)
        assert rt._shutdown_event.is_set()


class TestRunningInterplay:
    async def test_start_sets_running_and_clears_event(self) -> None:
        rt, bus, cfg = _make_runtime(mode=TradingMode.BACKTEST)
        from datetime import datetime, UTC

        cfg.backtest.start_date = datetime(2024, 1, 1, tzinfo=UTC)
        cfg.backtest.end_date = datetime(2024, 1, 10, tzinfo=UTC)

        async def _backtest() -> None:
            # check that running is True and event is cleared inside loop
            assert rt._running is True
            assert not rt._shutdown_event.is_set()

        async def _live() -> None:
            assert False, "should not called in BACKTEST"

        async def _bar_poll() -> None:
            assert False

        async def _on_order_filled(evt: Any) -> None:
            pass

        rt._shutdown_event.set()  # pre-set to ensure start clears it
        await rt.start(
            backtest_loop=_backtest,
            live_loop=_live,
            bar_poll_loop=_bar_poll,
            on_position_closed=None,
            on_order_filled=_on_order_filled,
            strategy_count=1,
            symbols=["BTC/USDT"],
        )
        # after start, finally _shutdown cleared _running
        assert rt._running is False

    async def test_shutdown_early_return_if_not_running(self) -> None:
        rt, _bus, _cfg = _make_runtime()
        rt._running = False
        rt._bar_poll_task = None
        # should early-return without publishing BotShutdown
        await rt._shutdown()
        # no exception, still not running
        assert rt._running is False

    async def test_stop_before_start_does_not_crash(self) -> None:
        rt, _bus, _cfg = _make_runtime()
        await rt.stop()
        assert rt._shutdown_event.is_set()
        assert rt._running is False


class TestInstallSignalHandlers:
    async def test_windows_fallback_schedules_shutdown(self) -> None:
        # Use RuntimeCoordinator's handler
        rt, _bus, _cfg = _make_runtime()
        loop = asyncio.get_running_loop()
        registered: list[tuple[signal.Signals, Callable[..., Any]]] = []

        def _capture(signum: Any, handler: Any) -> None:
            registered.append((signum, handler))

        with (
            patch.object(loop, "add_signal_handler", side_effect=NotImplementedError("win")),
            patch("core.runtime.signal.signal", side_effect=_capture),
        ):
            install_signal_handlers(loop, rt._signal_handler)

        assert len(registered) == 2
        sig, h = registered[0]
        assert sig is signal.SIGTERM
        h(sig, None)
        for _ in range(10):
            if rt._shutdown_event.is_set():
                break
            await asyncio.sleep(0)

        assert rt._shutdown_event.is_set()

    async def test_posix_path_uses_add_signal_handler(self) -> None:
        rt, _bus, _cfg = _make_runtime()
        loop = asyncio.get_running_loop()
        with (
            patch.object(loop, "add_signal_handler") as mock_add,
            patch("core.runtime.signal.signal") as mock_sig,
        ):
            install_signal_handlers(loop, rt._signal_handler)
        assert mock_add.call_count == 2
        mock_sig.assert_not_called()

    async def test_last_report_proxy(self) -> None:
        rt, _bus, _cfg = _make_runtime()
        assert rt.last_report is None
        sentinel: Any = object()
        rt.last_report = sentinel
        assert rt.last_report is sentinel
        assert rt._last_report is sentinel
