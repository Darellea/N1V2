"""Exchange client hierarchy for order submission, polling, and OHLCV fetching.

``BaseExchangeClient`` is the abstract contract.  ``BybitClient`` and
``BinanceClient`` are concrete ``ccxt``-based implementations that wrap all
blocking calls in ``asyncio.to_thread()``.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Awaitable, Callable

import ccxt  # type: ignore[import-untyped]

import structlog

from infrastructure.config.models import N1V2Config
from infrastructure.enums import SignalType, TradingMode
from infrastructure.exceptions import ExecutionError
from infrastructure.signals import TradingSignal
from infrastructure.types import ExecutionReport, StopLevels, WallClockTime

from execution.exchange.rate_limiter import RateLimiter
from execution.idempotency import IdempotencyRegistry
from execution.order_manager import OrderManager

logger = structlog.get_logger(__name__)


class BaseExchangeClient(ABC):
    """Abstract exchange client contract.

    All implementations wrap blocking ``ccxt`` calls via ``asyncio.to_thread()``
    to avoid blocking the event loop.
    """

    def __init__(
        self,
        config: N1V2Config,
        rate_limiter: RateLimiter,
        idempotency: IdempotencyRegistry | None = None,
    ) -> None:
        self._config = config
        self._rate_limiter = rate_limiter
        self._idempotency = idempotency
        self._order_manager = OrderManager()

    @property
    def order_manager(self) -> OrderManager:
        """Authoritative lifecycle registry for all orders managed by this client."""
        return self._order_manager

    @abstractmethod
    async def submit_order(
        self,
        signal: TradingSignal,
        size: Decimal,
        stops: StopLevels,
    ) -> ExecutionReport:
        """Place a market order and return an ``ExecutionReport``."""

    @abstractmethod
    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """Cancel an open order. Returns ``True`` if the cancellation succeeded."""

    @abstractmethod
    async def fetch_order(
        self,
        order_id: str,
        symbol: str,
    ) -> ExecutionReport:
        """Fetch the current state of an order."""

    @abstractmethod
    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Fetch raw OHLCV data.  The caller is responsible for typing the result."""

    @abstractmethod
    async def fetch_positions(self) -> list[dict[str, Any]]:
        """Fetch open positions for portfolio reconciliation.

        Returned dicts carry ``symbol`` plus a normalized ``size`` — the
        base-currency position quantity as a string — which is the exact shape
        consumed by ``PortfolioTracker.reconcile()``.
        """

    @abstractmethod
    async def subscribe_order_updates(
        self,
        callback: Callable[[ExecutionReport], Awaitable[None]],
    ) -> None:
        """Start a background poll loop that calls *callback* on status changes.

        Since ``ccxt`` sync has no WebSocket support, this method starts a
        background ``asyncio.Task`` that polls open orders and invokes the
        callback on each polled report.
        """


# ---------------------------------------------------------------------------
# ── Ccxt mixin ────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------


class _CcxtClientMixin:
    """Mixin providing common ``ccxt`` setup and ``to_thread`` helpers."""

    def _init_exchange(self, exchange_id: str) -> ccxt.Exchange:
        """Build and return a synchronous ``ccxt`` exchange instance."""
        exchange_class: type[ccxt.Exchange] = getattr(ccxt, exchange_id)  # type: ignore[arg-type]
        conf = self._config.exchange  # type: ignore[attr-defined]
        exchange = exchange_class({
            "apiKey": conf.api_key,
            "secret": conf.api_secret,
            "enableRateLimit": False,
        })
        if conf.base_url and "testnet" in conf.base_url.lower():
            exchange.set_sandbox_mode(True)
        return exchange

     # ccxt API responses are untyped dict/list payloads — Any is unavoidable at this boundary
    async def _call(self, method: str, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        """Wrap a blocking ``ccxt`` method call in ``asyncio.to_thread``.

        Raises:
            ExecutionError: Wraps any ``ccxt`` network/timeout error with
                ``retryable=True``, or invalid-parameter errors with
                ``retryable=False``.
        """
        exchange: ccxt.Exchange = getattr(self, "_exchange")
        fn = getattr(exchange, method, None)
        if fn is None:
            raise ExecutionError(
                f"ccxt exchange has no method {method!r}",
                retryable=False,
            )

        try:
            return await asyncio.to_thread(fn, *args, **kwargs)
        except ccxt.NetworkError as exc:
            raise ExecutionError(
                f"Network error on {method}: {exc}",
                retryable=True,
            ) from exc
        except ccxt.RateLimitError as exc:
            # ccxt.RateLimitError is a subclass of ccxt.ExchangeError —
            # must be caught BEFORE the generic ExchangeError branch.
            raise ExecutionError(
                f"Rate limit exceeded on {method}: {exc}",
                retryable=True,
            ) from exc
        except ccxt.ExchangeError as exc:
            raise ExecutionError(
                f"Exchange error on {method}: {exc}",
                retryable=False,
            ) from exc


# ---------------------------------------------------------------------------
# ── Shared poll-loop logic ────────────────────────────────────────────────
# ---------------------------------------------------------------------------


async def _poll_orders(
    manager: OrderManager,
    fetch_fn: Callable[[str, str], Awaitable[ExecutionReport]],
    callback: Callable[[ExecutionReport], Awaitable[None]],
    interval: float,
) -> None:
    """Poll all open orders and invoke *callback* only on lifecycle change.

    The order manager is the authoritative source of "what's open" — the dict
    that each client used to keep in parallel is replaced by ``manager``.
    """
    while True:
        open_orders = await manager.open_orders()
        for record in open_orders:
            try:
                report = await fetch_fn(record.order_id, record.symbol)
                updated = await manager.transition(record.order_id, report.status)
                if updated is not None:
                    await callback(report)
            except Exception:
                logger.warning("poll_fetch_failed", order_id=record.order_id)
        await asyncio.sleep(interval)


# ---------------------------------------------------------------------------
# ── Bybit ─────────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------


class BybitClient(BaseExchangeClient, _CcxtClientMixin):
    """Bybit exchange client backed by ``ccxt.bybit``."""

    def __init__(
        self,
        config: N1V2Config,
        rate_limiter: RateLimiter,
        idempotency: IdempotencyRegistry | None = None,
    ) -> None:
        super().__init__(config, rate_limiter, idempotency)
        self._exchange: ccxt.Exchange = self._init_exchange("bybit")
        self._poll_task: asyncio.Task[None] | None = None

    async def submit_order(
        self,
        signal: TradingSignal,
        size: Decimal,
        stops: StopLevels,
    ) -> ExecutionReport:
        key = signal.idempotency_key
        if self._idempotency is not None:
            await self._idempotency.acquire(key)
        await self._rate_limiter.acquire_order()

        symbol = signal.symbol
        side = "buy" if signal.signal_type.value == "long" else "sell"
        order_type = "market"

        # Inject stop-loss and take-profit params when valid — LIVE broker-side OCO
        params: dict[str, str | float] = {
            "clientOrderId": key,
        }
        if stops.stop_loss > Decimal("0") and stops.take_profit > Decimal("0"):
            params["stopLoss"] = float(stops.stop_loss)
            params["takeProfit"] = float(stops.take_profit)
            logger.debug(
                "submitting_order_with_stops",
                symbol=signal.symbol,
                stop_loss=str(stops.stop_loss),
                take_profit=str(stops.take_profit),
            )

        try:
            ccxt_order = await self._call(
                "create_order",
                symbol,
                order_type,
                side,
                # ccxt requires float at API boundary — Decimal maintained internally
                float(size),
                params,
            )
        except ExecutionError:
            # Unconfirmed submission (network timeout / rate limit / rejected
            # params).  Release the key so a retry of the same logical order can
            # proceed.  Exchange-side idempotency via clientOrderId prevents a
            # duplicate position even if the exchange already accepted it.
            if self._idempotency is not None:
                await self._idempotency.release(key)
            raise

        order_id: str = str(ccxt_order.get("id", ""))
        filled_price = Decimal(str(ccxt_order.get("price", 0) or 0))
        filled_qty = Decimal(str(ccxt_order.get("filled", 0) or 0))
        fee_info = ccxt_order.get("fee", {}) or {}
        fee = Decimal(str(fee_info.get("cost", 0) or 0))
        ts = datetime.fromtimestamp(
            (ccxt_order.get("timestamp", 0) or 0) / 1000,
            tz=UTC,
        )

        bybit_side_upper = "BUY" if signal.signal_type is SignalType.LONG else "SELL"
        report = ExecutionReport(
            order_id=order_id,
            signal_idempotency_key=signal.idempotency_key,
            symbol=symbol,
            side=bybit_side_upper,
            filled_quantity=filled_qty,
            filled_price=filled_price,
            fee=fee,
            timestamp=WallClockTime(ts),
            mode=TradingMode.LIVE,
        )

        logger.info(
            "order_submitted",
            symbol=symbol,
            order_id=order_id,
            size=str(size),
            filled_price=str(filled_price),
            fee=str(fee),
        )

        await self._order_manager.create(
            order_id, key, symbol, report.side, size,
        )
        await self._order_manager.mark_submitted(order_id)
        raw_status = str(ccxt_order.get("status") or "")
        if raw_status:
            await self._order_manager.transition(order_id, raw_status)
        return report

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        await self._rate_limiter.acquire_order()
        result = await self._call("cancel_order", order_id, symbol)
        return bool(result)

    async def fetch_order(
        self,
        order_id: str,
        symbol: str,
    ) -> ExecutionReport:
        await self._rate_limiter.acquire_read()
        ccxt_order = await self._call("fetch_order", order_id, symbol)

        filled_price = Decimal(str(ccxt_order.get("price", 0) or 0))
        filled_qty = Decimal(str(ccxt_order.get("filled", 0) or 0))
        fee_info = ccxt_order.get("fee", {}) or {}
        fee = Decimal(str(fee_info.get("cost", 0) or 0))
        ts = datetime.fromtimestamp(
            (ccxt_order.get("timestamp", 0) or 0) / 1000,
            tz=UTC,
        )
        return ExecutionReport(
            order_id=order_id,
            signal_idempotency_key="",
            symbol=symbol,
            side=(ccxt_order.get("side") or "").upper(),
            filled_quantity=filled_qty,
            filled_price=filled_price,
            fee=fee,
            timestamp=WallClockTime(ts),
            mode=TradingMode.LIVE,
            status=str(ccxt_order.get("status") or ""),
        )

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        await self._rate_limiter.acquire_read()
        raw = await self._call("fetch_ohlcv", symbol, timeframe, None, limit)

        result: list[dict[str, Any]] = []
        for candle in raw:
            result.append({
                "timestamp": candle[0],
                "open": candle[1],
                "high": candle[2],
                "low": candle[3],
                "close": candle[4],
                "volume": candle[5],
            })
        return result  # noqa: ANN401 — raw OHLCV dicts; caller types them

    async def fetch_positions(self) -> list[dict[str, Any]]:
        await self._rate_limiter.acquire_read()
        raw = await self._call("fetch_positions")

        result: list[dict[str, Any]] = []
        for item in raw:
            symbol: str = str(item.get("symbol", ""))
            contracts = Decimal(str(item.get("contracts", 0) or 0))
            contract_size = Decimal(str(item.get("contractSize", 1) or 1))
            size = (contracts * contract_size).normalize()
            result.append({"symbol": symbol, "size": str(size)})
        return result

    async def subscribe_order_updates(
        self,
        callback: Callable[[ExecutionReport], Awaitable[None]],
    ) -> None:
        interval = float(self._config.execution.ws_poll_interval_seconds)
        self._poll_task = asyncio.create_task(
            _poll_orders(
                self._order_manager,
                self.fetch_order,
                callback,
                interval,
            )
        )


# ---------------------------------------------------------------------------
# ── Binance ───────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------


class BinanceClient(BaseExchangeClient, _CcxtClientMixin):
    """Binance exchange client backed by ``ccxt.binance``."""

    def __init__(
        self,
        config: N1V2Config,
        rate_limiter: RateLimiter,
        idempotency: IdempotencyRegistry | None = None,
    ) -> None:
        super().__init__(config, rate_limiter, idempotency)
        self._exchange: ccxt.Exchange = self._init_exchange("binance")
        self._poll_task: asyncio.Task[None] | None = None

    async def submit_order(
        self,
        signal: TradingSignal,
        size: Decimal,
        stops: StopLevels,
    ) -> ExecutionReport:
        key = signal.idempotency_key
        if self._idempotency is not None:
            await self._idempotency.acquire(key)
        await self._rate_limiter.acquire_order()

        symbol = signal.symbol
        side = "buy" if signal.signal_type.value == "long" else "sell"
        order_type = "market"

        # Inject stop-loss and take-profit params when valid — LIVE broker-side OCO
        params: dict[str, str | float] = {
            "newClientOrderId": key,
        }
        if stops.stop_loss > Decimal("0") and stops.take_profit > Decimal("0"):
            params["stopLossPrice"] = float(stops.stop_loss)
            params["takeProfitPrice"] = float(stops.take_profit)
            logger.debug(
                "submitting_order_with_stops",
                symbol=signal.symbol,
                stop_loss=str(stops.stop_loss),
                take_profit=str(stops.take_profit),
            )

        try:
            ccxt_order = await self._call(
                "create_order",
                symbol,
                order_type,
                side,
                # ccxt requires float at API boundary — Decimal maintained internally
                float(size),
                params,
            )
        except ExecutionError:
            # Unconfirmed submission (network timeout / rate limit / rejected
            # params).  Release the key so a retry of the same logical order can
            # proceed.  Exchange-side idempotency via newClientOrderId prevents a
            # duplicate position even if the exchange already accepted it.
            if self._idempotency is not None:
                await self._idempotency.release(key)
            raise

        order_id: str = str(ccxt_order.get("id", ""))
        filled_price = Decimal(str(ccxt_order.get("price", 0) or 0))
        filled_qty = Decimal(str(ccxt_order.get("filled", 0) or 0))
        fee_info = ccxt_order.get("fee", {}) or {}
        fee = Decimal(str(fee_info.get("cost", 0) or 0))
        ts = datetime.fromtimestamp(
            (ccxt_order.get("timestamp", 0) or 0) / 1000,
            tz=UTC,
        )

        exec_side = "BUY" if signal.signal_type is SignalType.LONG else "SELL"
        report = ExecutionReport(
            order_id=order_id,
            signal_idempotency_key=signal.idempotency_key,
            symbol=symbol,
            side=exec_side,
            filled_quantity=filled_qty,
            filled_price=filled_price,
            fee=fee,
            timestamp=WallClockTime(ts),
            mode=TradingMode.LIVE,
        )

        logger.info(
            "order_submitted",
            symbol=symbol,
            order_id=order_id,
            size=str(size),
            filled_price=str(filled_price),
            fee=str(fee),
        )

        await self._order_manager.create(
            order_id, key, symbol, report.side, size,
        )
        await self._order_manager.mark_submitted(order_id)
        raw_status = str(ccxt_order.get("status") or "")
        if raw_status:
            await self._order_manager.transition(order_id, raw_status)
        return report

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        await self._rate_limiter.acquire_order()
        result = await self._call("cancel_order", order_id, symbol)
        return bool(result)

    async def fetch_order(
        self,
        order_id: str,
        symbol: str,
    ) -> ExecutionReport:
        await self._rate_limiter.acquire_read()
        ccxt_order = await self._call("fetch_order", order_id, symbol)

        filled_price = Decimal(str(ccxt_order.get("price", 0) or 0))
        filled_qty = Decimal(str(ccxt_order.get("filled", 0) or 0))
        fee_info = ccxt_order.get("fee", {}) or {}
        fee = Decimal(str(fee_info.get("cost", 0) or 0))
        ts = datetime.fromtimestamp(
            (ccxt_order.get("timestamp", 0) or 0) / 1000,
            tz=UTC,
        )
        return ExecutionReport(
            order_id=order_id,
            signal_idempotency_key="",
            symbol=symbol,
            side=(ccxt_order.get("side") or "").upper(),
            filled_quantity=filled_qty,
            filled_price=filled_price,
            fee=fee,
            timestamp=WallClockTime(ts),
            mode=TradingMode.LIVE,
            status=str(ccxt_order.get("status") or ""),
        )

    async def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        await self._rate_limiter.acquire_read()
        raw = await self._call("fetch_ohlcv", symbol, timeframe, None, limit)

        result: list[dict[str, Any]] = []
        for candle in raw:
            result.append({
                "timestamp": candle[0],
                "open": candle[1],
                "high": candle[2],
                "low": candle[3],
                "close": candle[4],
                "volume": candle[5],
            })
        return result

    async def fetch_positions(self) -> list[dict[str, Any]]:
        await self._rate_limiter.acquire_read()
        raw = await self._call("fetch_positions")

        result: list[dict[str, Any]] = []
        for item in raw:
            symbol: str = str(item.get("symbol", ""))
            contracts = Decimal(str(item.get("contracts", 0) or 0))
            contract_size = Decimal(str(item.get("contractSize", 1) or 1))
            size = (contracts * contract_size).normalize()
            result.append({"symbol": symbol, "size": str(size)})
        return result

    async def subscribe_order_updates(
        self,
        callback: Callable[[ExecutionReport], Awaitable[None]],
    ) -> None:
        interval = float(self._config.execution.ws_poll_interval_seconds)
        self._poll_task = asyncio.create_task(
            _poll_orders(
                self._order_manager,
                self.fetch_order,
                callback,
                interval,
            )
        )
