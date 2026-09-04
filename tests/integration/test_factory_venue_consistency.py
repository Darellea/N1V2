"""Venue-consistency verification for the C-10 bar-polling fix (3772d14).

The C-10 fix replaced a hardcoded public ``ccxt.binance`` bar-feed client with
reuse of the configured ``self._exchange_client`` (``BybitClient`` in LIVE,
``BinanceClient`` in PAPER) so price feed venue == execution venue *by
construction*.  Its unit tests prove the right CLASS gets selected; these two
tests close the remaining verification gap: that the exact *INSTANCE* the bar
polling loop fetches through is the same Python object wired into the
order-execution / portfolio / DI-singleton paths.

Both tests drive the REAL factory (:class:`BotFactory`) end-to-end, so real
``BybitClient`` / ``BinanceClient`` objects are constructed — including their
real ``ccxt`` venue instances (``ccxt.bybit`` / ``ccxt.binance``).  Only the
lowest-level network boundary (``client._call``, where the blocking ccxt call
is dispatched to a thread) is mocked; no real exchange connection is ever made.

This mirrors the verification rigor of ``test_order_safety_chain.py``: real
component graph, mocked network frontier, behavioral proof of the claim rather
than a class-level type check.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import ccxt  # type: ignore[import-untyped]
import pytest

from core.bot_engine import BotEngine
from core.factory import BotFactory
from execution.exchange.client import BinanceClient, BybitClient
from execution.executors.live import LiveExecutor
from infrastructure.config.models import N1V2Config
from infrastructure.enums import TradingMode


def _candles() -> list[list[float]]:
    """One raw ccxt candle row as ``fetch_ohlcv``'s network boundary returns it."""
    return [[1_000_000, 1.0, 2.0, 1.0, 1.5, 100.0]]


class TestFactoryVenueConsistency:
    """Prove at the object-reference level that bar polling and the execution /
    portfolio paths share the exact same exchange client instance."""

    async def test_live_bar_polling_uses_same_instance_as_order_execution(
        self,
        config: N1V2Config,
    ) -> None:
        """LIVE: the poll loop fetches through the exact object ``LiveExecutor``
        submits orders on — not merely a same-class object."""
        config.trading.mode = TradingMode.LIVE
        config.strategy.symbols = ["BTC/USDT"]
        config.execution.ws_poll_interval_seconds = 0
        config.strategy.enabled_strategies = []
        config.api.api_key = "test-api-key"

        factory = BotFactory()
        engine = await factory.create(TradingMode.LIVE, config)

        try:
            client = engine._exchange_client
            # Real client class AND real configured venue object.
            assert isinstance(client, BybitClient)
            assert isinstance(client._exchange, ccxt.bybit)
            assert client._exchange.apiKey == config.exchange.api_key
            assert client._exchange.secret == config.exchange.api_secret

            # (1) Object identity: the order-execution path holds the SAME object.
            assert isinstance(engine._executor, LiveExecutor)
            assert engine._executor._client is client

            # (2) The DI container resolves the same singleton.
            assert factory._container.resolve("exchange_client") is client

            # (3) Behavioral proof at the lowest network boundary: run the real
            #     polling loop and show fetch_ohlcv drove THIS instance's _call.
            with patch.object(client, "_call", new=AsyncMock(return_value=_candles())) as call_mock:
                await self._run_single_poll(engine)

            call_mock.assert_awaited_with(
                "fetch_ohlcv", "BTC/USDT", config.strategy.timeframes[0], None, 200,
            )
        finally:
            await self._teardown(engine)

    async def test_paper_bar_polling_uses_same_instance_as_portfolio_venue(
        self,
        config: N1V2Config,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """PAPER: the poll loop fetches through the exact ``BinanceClient`` the
        portfolio tracker uses — the configured testnet venue."""
        # validate_for_mode(PAPER) reads these env vars directly
        # (infrastructure/config/models.py) before the factory will assemble;
        # scope them to this test so no ambient machine state is required.
        monkeypatch.setenv("N1V2_EXCHANGE_API_KEY", "test_api_key")
        monkeypatch.setenv("N1V2_EXCHANGE_API_SECRET", "test_api_secret")
        config.trading.mode = TradingMode.PAPER
        config.strategy.symbols = ["BTC/USDT"]
        config.execution.ws_poll_interval_seconds = 0
        config.strategy.enabled_strategies = []
        config.api.api_key = "test-api-key"

        factory = BotFactory()
        engine = await factory.create(TradingMode.PAPER, config)

        try:
            client = engine._exchange_client
            # Real client class AND real configured venue object.
            assert isinstance(client, BinanceClient)
            assert isinstance(client._exchange, ccxt.binance)
            assert client._exchange.apiKey == config.exchange.api_key
            assert client._exchange.secret == config.exchange.api_secret

            # (1) Object identity: the portfolio/venue path holds the SAME object.
            assert engine._portfolio_tracker._client is client

            # (2) The DI container resolves the same singleton.
            assert factory._container.resolve("exchange_client") is client

            # (3) Behavioral proof at the lowest network boundary: run the real
            #     polling loop and show fetch_ohlcv drove THIS instance's _call.
            with patch.object(client, "_call", new=AsyncMock(return_value=_candles())) as call_mock:
                await self._run_single_poll(engine)

            call_mock.assert_awaited_with(
                "fetch_ohlcv", "BTC/USDT", config.strategy.timeframes[0], None, 200,
            )
        finally:
            await self._teardown(engine)

    async def _run_single_poll(self, engine: BotEngine) -> None:
        """Run one bar-polling cycle then stop, silencing benign teardown."""
        task = asyncio.create_task(engine._bar_polling_loop())
        await asyncio.sleep(0.1)
        engine._shutdown_event.set()
        await asyncio.sleep(0.1)
        if not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, RuntimeError):
                pass

    async def _teardown(self, engine: BotEngine) -> None:
        """Cancel any leaked order-poll background task before exiting."""
        client = engine._exchange_client
        poll_task = getattr(client, "_poll_task", None)
        if poll_task is not None:
            poll_task.cancel()
            try:
                await poll_task
            except BaseException:  # noqa: BLE001 — task teardown
                pass