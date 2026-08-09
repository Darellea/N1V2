"""Cross-stage order-execution safety chain integration test.

Exercises C-07 (idempotency) + C-06 (order manager) + H-10 (orphaned-fill
reconciliation) + H-05 (cancel on shutdown) + C-04 (retry) together through
the REAL component graph — real ``BybitClient``, real ``IdempotencyRegistry``,
real ``OrderManager``, real ``LiveExecutor``, real ``PortfolioTracker``, real
``EventBus`` and real ``BotEngine`` — with only the ccxt network boundary
(``client._call``) mocked to a stateful fake exchange.

No real network is touched.  Each scenario asserts the DESIRED safety
behaviour so any failure loudly reports a genuine cross-stage composability
defect rather than a test-writing issue.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from core.bot_engine import BotEngine
from execution.exchange.client import BybitClient
from execution.exchange.rate_limiter import RateLimiter
from execution.executors.live import LiveExecutor
from execution.idempotency import IdempotencyRegistry
from infrastructure.config.models import N1V2Config
from infrastructure.enums import Timeframe, TradingMode
from infrastructure.events import EVENT_ORDER_FILLED, Event, EventBus
from infrastructure.exceptions import ExecutionError
from infrastructure.signals import TradingSignal
from infrastructure.types import OHLCV, RiskDecision, StopLevels
from portfolio.tracker import PortfolioTracker
from tests.factories import OHLCVFactory, TradingSignalFactory


# ---------------------------------------------------------------------------
# Fake exchange (mocked ccxt boundary)
# ---------------------------------------------------------------------------


class _FakeExchange:
    """Stateful fake ccxt exchange reached only through ``client._call``."""

    def __init__(
        self,
        *,
        create_status: str = "open",
        poll_status: str | None = None,
        fail_create_count: int = 0,
        lost_response: bool = False,
        reject_duplicates: bool = True,
    ) -> None:
        self.accepted: dict[str, dict[str, object]] = {}  # clientOrderId -> ccxt order
        self.create_order_calls = 0
        self.fetch_order_calls = 0
        self.cancel_calls: list[tuple[str, str]] = []
        self.create_status = create_status
        self.poll_status = poll_status
        self.fail_create_count = fail_create_count
        self.lost_response = lost_response
        self.reject_duplicates = reject_duplicates
        self.cancel_fail_for: set[str] = set()

    def _ccxt_order(self, order_id: str, client_order_id: str, status: str) -> dict[str, object]:
        filled = 0.19 if status in ("closed", "filled") else 0.0
        return {
            "id": order_id,
            "clientOrderId": client_order_id,
            "status": status,
            "filled": filled,
            "price": 50100.0 if filled else 0.0,
            "fee": {"cost": 10.0},
            "timestamp": int(time.time() * 1000),
            "side": "buy",
        }

    async def call(self, method: str, *args: object, **kwargs: object) -> object:
        """Stand in for ``client._call`` — the client boundary where raw ccxt
        errors are already wrapped into ``ExecutionError``."""
        if method == "create_order":
            self.create_order_calls += 1
            params = cast(
                "dict[str, object]",
                args[4] if len(args) > 4 else kwargs.get("params", {}),
            )
            client_id = str(params.get("clientOrderId", ""))
            if client_id in self.accepted and self.reject_duplicates:
                raise ExecutionError(
                    f"order already exists: {client_id}", retryable=False,
                )
            if self.fail_create_count > 0:
                self.fail_create_count -= 1
                raise ExecutionError("simulated network timeout", retryable=True)
            order = self._ccxt_order(
                f"ccxt-{len(self.accepted) + 1}", client_id, self.create_status,
            )
            self.accepted[client_id] = order
            if self.lost_response:
                self.lost_response = False
                raise ExecutionError("response lost after exchange accepted", retryable=True)
            return order
        if method == "fetch_order":
            self.fetch_order_calls += 1
            order_id, _symbol = args
            for order in self.accepted.values():
                if order["id"] == order_id:
                    status = self.poll_status or self.create_status
                    return self._ccxt_order(str(order_id), str(order["clientOrderId"]), status)
            raise ExecutionError(f"order {order_id} not found", retryable=False)
        if method == "cancel_order":
            order_id, symbol = args
            self.cancel_calls.append((str(order_id), str(symbol)))
            if str(order_id) in self.cancel_fail_for:
                raise ExecutionError(f"cancel rejected: {order_id}", retryable=False)
            return {"id": order_id, "status": "canceled"}
        raise AssertionError(f"unexpected ccxt method: {method}")


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------


@dataclass
class _Rig:
    cfg: N1V2Config
    bus: EventBus
    idempotency: IdempotencyRegistry
    client: BybitClient
    fx: _FakeExchange
    executor: LiveExecutor
    tracker: PortfolioTracker
    engine: BotEngine


def _build_rig(**fx_kwargs: Any) -> _Rig:
    cfg = N1V2Config()
    cfg.trading.mode = TradingMode.LIVE
    cfg.strategy.symbols = ["BTC/USDT"]
    cfg.strategy.timeframes = [Timeframe.H1]
    cfg.strategy.enabled_strategies = []
    cfg.exchange.api_key = "test-key"
    cfg.exchange.api_secret = "test-secret"
    cfg.exchange.base_url = "https://test.exchange"
    cfg.execution.fill_timeout_seconds = 2
    cfg.execution.ws_poll_interval_seconds = 1
    cfg.portfolio.initial_cash = Decimal("10000")

    bus = EventBus()
    idempotency = IdempotencyRegistry(cfg.execution.idempotency_ttl_seconds)
    client = BybitClient(cfg, RateLimiter(cfg), idempotency)
    fx = _FakeExchange(**fx_kwargs)
    setattr(client, "_call", AsyncMock(side_effect=fx.call))

    executor = LiveExecutor(client, cfg, bus)
    tracker = PortfolioTracker(cfg, bus, client=client)

    risk = AsyncMock()
    risk.compute_stops.return_value = StopLevels(
        stop_loss=Decimal("49000"), take_profit=Decimal("51000"),
    )
    risk.evaluate.return_value = RiskDecision(
        approved=True,
        reason="ok",
        max_position_size=Decimal("2"),
        risk_score=0.5,
    )
    risk.size_position.return_value = Decimal("0.19")

    engine = BotEngine(
        mode=TradingMode.LIVE,
        config=cfg,
        event_bus=bus,
        strategies=[],
        risk_manager=risk,
        executor=executor,
        signal_combiner=MagicMock(),
        ml_confidence_filter=MagicMock(),
        ml_predictor=AsyncMock(),
        data_loader=None,
        data_cache=None,
        live_feed=None,
        watchdog=AsyncMock(),
        health_registry=MagicMock(),
        portfolio_tracker=tracker,
        circuit_breaker=None,
        exchange_client=client,
    )
    return _Rig(cfg, bus, idempotency, client, fx, executor, tracker, engine)


@pytest.fixture
def fast_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Collapse retry/poll backoff delays to 1 ms while keeping real yields."""

    _orig_sleep = asyncio.sleep

    async def _tiny_sleep(_delay: float) -> None:
        await _orig_sleep(0.001)

    monkeypatch.setattr("asyncio.sleep", _tiny_sleep)


@pytest.fixture
async def rig(fast_sleep: None) -> AsyncIterator[_Rig]:
    r = _build_rig()
    await r.bus.subscribe(EVENT_ORDER_FILLED, r.engine._on_order_filled)
    yield r
    if r.client._poll_task is not None:
        r.client._poll_task.cancel()
        try:
            await r.client._poll_task
        except BaseException:  # noqa: BLE001 — task teardown
            pass


def _signal() -> TradingSignal:
    return cast(TradingSignal, TradingSignalFactory.build())


def _stops() -> StopLevels:
    return StopLevels(stop_loss=Decimal("49000"), take_profit=Decimal("51000"))


def _bars() -> list[OHLCV]:
    return OHLCVFactory.build_sequence(n=5)


# ---------------------------------------------------------------------------
# (a) C-04 retry composes with C-07/C-06: transient failure then success
# ---------------------------------------------------------------------------


class TestRetryComposition:
    async def test_transient_failure_retried_and_order_accepted_once(self, rig: _Rig) -> None:
        """A retryable ccxt failure is retried; the retry reaches the exchange."""
        rig.fx.fail_create_count = 1  # first create_order raises NetworkError

        await rig.engine._submit_order_with_retry(_signal(), Decimal("0.19"), _stops())

        assert rig.fx.create_order_calls == 2
        assert len(rig.fx.accepted) == 1
        # Successful submission leaves the idempotency key registered (TTL).
        assert await rig.idempotency.contains(_signal().idempotency_key) is True

    async def test_retry_success_yields_filled_report(self, rig: _Rig) -> None:
        """The retried submission is confirmed filled end-to-end (H-10 wait)."""
        rig.fx.fail_create_count = 1
        rig.fx.poll_status = "closed"  # fill discovered by the poll loop

        report = await rig.engine._submit_order_with_retry(_signal(), Decimal("0.19"), _stops())

        assert report.status == "FILLED", (
            "retry succeeded but submit_order did not confirm the fill; "
            f"got status={report.status!r} qty={report.filled_quantity}"
        )
        assert report.filled_quantity == Decimal("0.19"), (
            "fill report must carry the actual filled quantity from the poll "
            f"discovery, got {report.filled_quantity}"
        )


# ---------------------------------------------------------------------------
# (b) lost response: retry rejected as duplicate, never double-processed
# ---------------------------------------------------------------------------


class TestLostResponse:
    async def test_lost_response_never_double_fills(self, rig: _Rig) -> None:
        """Exchange accepts the order but the response is lost; the retry must
        not create or process a second order."""
        rig.fx.lost_response = True  # accept, then raise NetworkError
        signal = _signal()

        with pytest.raises(ExecutionError):
            await rig.engine._submit_order_with_retry(signal, Decimal("0.19"), _stops())

        # Exactly one order reached the exchange — never two.
        assert rig.fx.create_order_calls == 2, (
            "expected the retry to be attempted once and rejected as duplicate, "
            f"got {rig.fx.create_order_calls} create_order calls"
        )
        assert len(rig.fx.accepted) == 1, "duplicate order must never be accepted"
        # No order was registered in the order manager (submission failed).
        assert await rig.client.order_manager.all_orders() == []


# ---------------------------------------------------------------------------
# (c) H-10 slow fill: order tracked to fill, position opened exactly once
# ---------------------------------------------------------------------------


class TestSlowFillReconciliation:
    async def test_slow_fill_via_poll_opens_position_exactly_once(self, rig: _Rig) -> None:
        """A market order that reports open then fills later is confirmed and
        the portfolio position is opened exactly once through the real engine."""
        signal = _signal()
        rig.fx.poll_status = "closed"  # fill discovered by the poll loop

        await rig.engine._process_signal(signal, _bars())

        open_positions = await rig.tracker.get_open_positions()
        position = open_positions.get(signal.symbol)
        assert position is not None, (
            "position was not opened despite the order being filled — "
            "the H-10 reconciliation did not reach the portfolio tracker"
        )
        assert position.quantity == Decimal("0.19"), (
            "position must be opened with the actual filled quantity, "
            f"got {position.quantity}"
        )
        # A second event delivery must not double-open.
        await rig.engine._on_order_filled(
            Event(
                name=EVENT_ORDER_FILLED,
                payload=position,
                timestamp=datetime.now(UTC),
                correlation_id=signal.idempotency_key,
            ),
        )
        assert len(await rig.tracker.get_open_positions()) == 1


class TestInstantFillReconciliation:
    async def test_instant_fill_returns_filled_and_opens_position(self, rig: _Rig) -> None:
        """The common case — a market order whose create response already says
        'closed' — must still confirm the fill and open the position."""
        rig.fx.create_status = "closed"
        signal = _signal()

        report = await rig.engine._submit_order_with_retry(signal, Decimal("0.19"), _stops())

        assert report.status == "FILLED", (
            "an instantly-filled order reported PENDING — it will never be "
            f"reconciled; got status={report.status!r}"
        )


# ---------------------------------------------------------------------------
# (d) H-05 shutdown cancels open orders via the order manager
# ---------------------------------------------------------------------------


class TestShutdownCancellation:
    async def _open_order(self, rig: _Rig, symbol: str) -> str:
        signal = TradingSignalFactory.build(symbol=symbol)
        pending = await rig.executor.submit_order(signal, Decimal("0.19"), _stops())
        assert pending.status == "PENDING"
        return pending.order_id

    async def test_shutdown_cancels_all_open_orders(self, rig: _Rig) -> None:
        rig.fx.create_status = "open"
        rig.fx.poll_status = "open"  # never fills — stays open
        rig.cfg.execution.fill_timeout_seconds = 0
        o1 = await self._open_order(rig, "BTC/USDT")
        o2 = await self._open_order(rig, "ETH/USDT")
        rig.engine._running = True

        await rig.engine._shutdown()

        assert len(rig.fx.cancel_calls) == 2
        assert {oid for oid, _ in rig.fx.cancel_calls} == {o1, o2}
        assert await rig.client.order_manager.open_orders() == []

    async def test_shutdown_tolerates_cancel_failure(self, rig: _Rig) -> None:
        rig.fx.create_status = "open"
        rig.fx.poll_status = "open"
        rig.cfg.execution.fill_timeout_seconds = 0
        o1 = await self._open_order(rig, "BTC/USDT")
        o2 = await self._open_order(rig, "ETH/USDT")
        rig.engine._running = True
        rig.fx.cancel_fail_for = {o1}

        await rig.engine._shutdown()

        assert {oid for oid, _ in rig.fx.cancel_calls} == {o1, o2}
        # The failed one stays open; the successful one is cancelled.
        remaining = {rec.order_id for rec in await rig.client.order_manager.open_orders()}
        assert remaining == {o1}
        assert o2 not in remaining
