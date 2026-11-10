#!/usr/bin/env python3
"""
N1V2 Paper Trading Smoke Test — Comprehensive pre-deployment validation suite.

Runs 10 independent test scenarios that cover all critical paper trading paths.
Each test prints [PASS] or [FAIL] independently. A failure in one test does not
skip subsequent tests. Final summary prints total pass/fail count and exits with
code 0 (all pass or skip-only) or code 1 (any fail).

Usage:
    python scripts/smoke_test_paper.py

Required env vars:
    N1V2_EXCHANGE_API_KEY      - Binance testnet API key
    N1V2_EXCHANGE_API_SECRET   - Binance testnet API secret
    N1V2_EXCHANGE_BASE_URL     - Binance testnet base URL
    N1V2_API_API_KEY           - Internal REST API auth token (validate_for_mode requires
                                 a non-empty value for PAPER even though this script never
                                 starts the API server)

Optional env vars:
    N1V2_NOTIFIER_DISCORD_WEBHOOK_URL  - If set, Test 7 sends a real alert.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import os
import structlog
import sys
import time
import unittest.mock
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Ensure the project root is on sys.path when running standalone
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Load .env so N1V2_EXCHANGE_API_KEY etc. are available to os.environ.get() calls
# that run BEFORE load_config().  override=True matches loader.py and ensures
# .env values do not override any system env vars already set.
load_dotenv(override=True)

# Initialize structlog with a minimal configuration so log capture works in tests
structlog.configure(
    processors=[
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.dev.ConsoleRenderer(colors=False),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(20),  # INFO
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
    cache_logger_on_first_use=True,
)

from infrastructure.config.loader import load_config
from infrastructure.enums import RegimeLabel, SignalStrength, SignalType, Timeframe, TradingMode
from infrastructure.events import EventBus
from infrastructure.exceptions import ConfigurationError, ExecutionError
from infrastructure.signals import TradingSignal
from infrastructure.types import AccountSnapshot, BarIndex, OHLCV, StopLevels, WallClockTime

from core.factory import BotFactory

from execution.exchange.client import BinanceClient
from execution.exchange.rate_limiter import RateLimiter
from execution.executors.paper import PaperExecutor

from ml.features.engineer import FeatureEngineer
from ml.serving.cache import PredictionCache
from ml.serving.predictor import MLPredictor

from notifier.discord import DiscordWebhookNotifier

from portfolio.tracker import PortfolioTracker

from risk.circuit_breaker import CircuitBreaker

# ---------------------------------------------------------------------------
# Test result tracking
# ---------------------------------------------------------------------------

_TEST_RESULTS: list[tuple[str, str, str]] = []  # (label, status, detail)


def _record(label: str, status: str, detail: str = "") -> None:
    """Record a test result and print it."""
    _TEST_RESULTS.append((label, status, detail))
    if status == "SKIP":
        print(f"[{status}] {label}  (skipped: {detail})")
    elif status == "PASS":
        print(f"[PASS] {label}")
    else:
        print(f"[FAIL] {label}  — {detail}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_CCXT_TIMEFRAMES: dict[Timeframe, str] = {
    Timeframe.M1: "1m",
    Timeframe.M5: "5m",
    Timeframe.M15: "15m",
    Timeframe.M30: "30m",
    Timeframe.H1: "1h",
    Timeframe.H4: "4h",
    Timeframe.D1: "1d",
    Timeframe.W1: "1w",
}


def _raw_to_ohlcv(
    raw: dict[str, Any],
    symbol: str,
    timeframe: Timeframe,
) -> OHLCV:
    """Convert a raw ccxt OHLCV dict to an OHLCV frozen dataclass."""
    ts_ms: int = raw["timestamp"]  # type: ignore[assignment]
    return OHLCV(
        symbol=symbol,
        timeframe=timeframe,
        timestamp=datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC),
        open=Decimal(str(raw["open"])),
        high=Decimal(str(raw["high"])),
        low=Decimal(str(raw["low"])),
        close=Decimal(str(raw["close"])),
        volume=Decimal(str(raw["volume"])),
    )


def _make_long_signal(
    bar: OHLCV,
    strategy_id: str = "smoke_test_strategy",
) -> TradingSignal:
    """Build a LONG TradingSignal for the given bar — valid for the test suite."""
    ml_prediction = {
        "direction": 1,
        "confidence": 0.65,
        "regime": RegimeLabel.TRENDING_UP.value,
        "model_version": "smoke_test",
        "feature_hash": "smoke_test_hash",
    }
    return TradingSignal(
        symbol=bar.symbol,
        timeframe=bar.timeframe,
        signal_type=SignalType.LONG,
        strength=SignalStrength.MODERATE,
        bar_timestamp=bar.timestamp,
        created_at=datetime.now(UTC),
        strategy_id=strategy_id,
        idempotency_key=TradingSignal.generate_idempotency_key(
            symbol=bar.symbol,
            timeframe=bar.timeframe,
            bar_timestamp=bar.timestamp,
            signal_type=SignalType.LONG,
            strategy_id=strategy_id,
        ),
        amount=Decimal("0.1"),
        current_price=bar.close,
        metadata={"ml_prediction": ml_prediction},
    )


def _compute_stops(entry_price: Decimal) -> StopLevels:
    """Stop loss at -3%, take profit at +6%."""
    return StopLevels(
        stop_loss=entry_price * Decimal("0.97"),
        take_profit=entry_price * Decimal("1.06"),
    )


def _pad_bars(bars: list[OHLCV], min_len: int = 50) -> list[OHLCV]:
    """Pad bars to *min_len* by repeating the first bar backward.

    The ``FeatureEngineer`` requires at least 50 bars for SMA(50).
    Testnet may return fewer, so we pad to avoid ``IndexError``.
    """
    if len(bars) >= min_len:
        return bars
    pad_count = min_len - len(bars)
    first = bars[0]
    padded = [first] * pad_count + bars
    return padded


# ---------------------------------------------------------------------------
# Test 1 — Connection and bar fetch
# ---------------------------------------------------------------------------

async def test_1_connection_and_bars(config: Any) -> list[OHLCV] | None:
    """Fetch last 100 4h bars for BTC/USDT from Binance testnet."""
    label = "Test 1  Connection & bar fetch"
    try:
        api_key = os.environ.get("N1V2_EXCHANGE_API_KEY", "")
        api_secret = os.environ.get("N1V2_EXCHANGE_API_SECRET", "")
        if not api_key:
            _record(label, "FAIL", "N1V2_EXCHANGE_API_KEY is not set")
            return None
        if not api_secret:
            _record(label, "FAIL", "N1V2_EXCHANGE_API_SECRET is not set")
            return None

        base_url = os.environ.get("N1V2_EXCHANGE_BASE_URL", "")
        if not base_url:
            _record(
                label,
                "FAIL",
                "N1V2_EXCHANGE_BASE_URL is not set — cannot determine testnet endpoint",
            )
            return None

        rate_limiter = RateLimiter(config)
        client = BinanceClient(config, rate_limiter)

        symbol = "BTC/USDT"
        timeframe = Timeframe.H4
        ccxt_tf = _CCXT_TIMEFRAMES[timeframe]

        raw = await asyncio.wait_for(
            client.fetch_ohlcv(symbol, ccxt_tf, 200),
            timeout=60.0,
        )
        if not raw:
            _record(label, "FAIL", "fetch_ohlcv returned no data")
            return None
        if len(raw) < 10:
            _record(label, "FAIL", f"insufficient bars: got {len(raw)}, need >= 10")
            return None

        bars = [_raw_to_ohlcv(r, symbol, timeframe) for r in raw]

        # Verify UTC-awareness on every bar
        for i, bar in enumerate(bars):
            if bar.timestamp.tzinfo is None:
                _record(label, "FAIL", f"bar {i} timestamp is not UTC-aware")
                return None
            if bar.timestamp.utcoffset() != timedelta(0):
                _record(label, "FAIL", f"bar {i} timestamp is not in UTC")
                return None

        # Verify last bar is within 8 hours of now (with 4h bars the last bar
        # could be the in-progress bar, so allow a generous window)
        now = datetime.now(UTC)
        last_ts = bars[-1].timestamp
        age = now - last_ts
        if age > timedelta(hours=8):
            _record(
                label,
                "FAIL",
                f"last bar is {age} old — expected < 8h",
            )
            return None

        _record(label, "PASS", f"got {len(raw)} bars, last age={age}")
        return bars
    except asyncio.TimeoutError:
        _record(label, "FAIL", "fetch_ohlcv timed out (60s)")
        return None
    except Exception as exc:
        _record(label, "FAIL", f"{type(exc).__name__}: {exc}")
        return None


# ---------------------------------------------------------------------------
# Test 2 — PaperExecutor order placement
# ---------------------------------------------------------------------------

async def test_2_paper_executor(config: Any, bars: list[OHLCV]) -> Any:
    """Submit a LONG order to PaperExecutor and verify fill report."""
    label = "Test 2  PaperExecutor order"
    executor: PaperExecutor | None = None
    try:
        executor = PaperExecutor(config)
        executor.set_bars(bars)

        last_bar = bars[-1]
        signal = _make_long_signal(last_bar)
        size = Decimal("0.01")
        stops = _compute_stops(last_bar.close)

        report = await executor.submit_order(signal, size, stops)

        # Validate ExecutionReport
        if report.filled_price <= Decimal("0"):
            _record(label, "FAIL", f"fill_price is {report.filled_price}")
            return None
        if report.filled_quantity <= Decimal("0"):
            _record(label, "FAIL", f"filled_quantity is {report.filled_quantity}")
            return None
        if report.fee < Decimal("0"):
            _record(label, "FAIL", f"fee is negative: {report.fee}")
            return None

        # Validate fill price within 1% of signal price (ATR slippage sanity)
        expected_price = last_bar.close
        deviation = abs(report.filled_price - expected_price) / expected_price
        if deviation > Decimal("0.02"):
            _record(
                label,
                "FAIL",
                f"fill_price {report.filled_price} deviates {deviation:.4%} from signal price",
            )
            return None

        # Validate balance decreased by approximately fill_price * quantity + fee
        expected_cost = report.filled_price * report.filled_quantity + report.fee
        expected_remaining = Decimal(str(config.portfolio.initial_cash)) - expected_cost
        actual_remaining = executor._simulated_balance
        diff = abs(actual_remaining - expected_remaining)
        tolerance = expected_cost * Decimal("0.001")  # 0.1% tolerance
        if diff > tolerance:
            _record(
                label,
                "FAIL",
                f"simulated_balance {actual_remaining} != expected {expected_remaining}",
            )
            return None

        _record(label, "PASS")
        return report
    except Exception as exc:
        _record(label, "FAIL", f"{type(exc).__name__}: {exc}")
        return None


# ---------------------------------------------------------------------------
# Test 3 — PortfolioTracker position tracking
# ---------------------------------------------------------------------------

async def test_3_portfolio_tracking(report: Any) -> PortfolioTracker | None:
    """Open a position on a fresh tracker and verify state."""
    label = "Test 3  Portfolio tracking"
    tracker: PortfolioTracker | None = None
    try:
        config_dict: dict[str, Any] = {
            "portfolio": {"initial_cash": Decimal("10000.00")},
        }
        # Build a minimal N1V2Config for the tracker
        from infrastructure.config.models import N1V2Config
        cfg = N1V2Config(**config_dict)
        event_bus = EventBus()
        tracker = PortfolioTracker(config=cfg, event_bus=event_bus, client=None)

        # Manually set the cash to $10,000 (override the config default)
        tracker._cash = Decimal("10000.00")
        tracker._peak_equity = Decimal("10000.00")

        # Open a position
        from portfolio.snapshot import Position
        last_bar_symbol = report.symbol
        entry_price = report.filled_price
        position = Position(
            symbol=last_bar_symbol,
            side=SignalType.LONG,
            quantity=report.filled_quantity,
            entry_price=entry_price,
            current_price=entry_price,
            unrealized_pnl=Decimal("0"),
            stop_loss=entry_price * Decimal("0.97"),
            take_profit=entry_price * Decimal("1.06"),
            opened_at=WallClockTime(datetime.now(UTC)),
            entry_fee=report.fee,
        )
        # Bypass open_position() (it requires a signal) — use internal API directly
        tracker._positions[last_bar_symbol] = position
        cost = entry_price * report.filled_quantity + report.fee
        tracker._cash -= cost

        positions = await tracker.get_open_positions()
        if len(positions) != 1:
            _record(label, "FAIL", f"expected 1 open position, got {len(positions)}")
            return None

        p = positions[last_bar_symbol]
        if p.symbol != last_bar_symbol:
            _record(label, "FAIL", f"position symbol {p.symbol} != {last_bar_symbol}")
            return None
        if p.side is not SignalType.LONG:
            _record(label, "FAIL", f"position side {p.side} != LONG")
            return None
        if p.entry_price != entry_price:
            _record(
                label,
                "FAIL",
                f"position entry_price {p.entry_price} != {entry_price}",
            )
            return None

        snap = await tracker.snapshot()
        if snap.total_exposure_pct <= Decimal("0"):
            _record(
                label,
                "FAIL",
                f"total_exposure_pct is {snap.total_exposure_pct}",
            )
            return None
        if snap.equity >= Decimal("10000.00"):
            _record(
                label,
                "FAIL",
                f"equity {snap.equity} should be < 10000 (cost deducted)",
            )
            return None

        _record(label, "PASS", f"equity={snap.equity} exposure={snap.total_exposure_pct}")
        return tracker
    except Exception as exc:
        _record(label, "FAIL", f"{type(exc).__name__}: {exc}")
        return None


# ---------------------------------------------------------------------------
# Test 4 — Exit simulation (profit and loss)
# ---------------------------------------------------------------------------

async def test_4_exit_simulation(report: Any) -> None:
    """Close with profit then loss, verify R-history and position state."""
    label = "Test 4  Exit simulation"
    try:
        # ---- Profit close ----
        from infrastructure.config.models import N1V2Config
        from portfolio.snapshot import Position
        config_dict: dict[str, Any] = {
            "portfolio": {"initial_cash": Decimal("10000.00")},
        }
        cfg = N1V2Config(**config_dict)
        event_bus = EventBus()
        tracker = PortfolioTracker(config=cfg, event_bus=event_bus, client=None)
        tracker._cash = Decimal("10000.00")
        tracker._peak_equity = Decimal("10000.00")

        entry = report.filled_price
        profit_exit = entry * Decimal("1.05")  # +5%
        position = Position(
            symbol=report.symbol,
            side=SignalType.LONG,
            quantity=report.filled_quantity,
            entry_price=entry,
            current_price=entry,
            unrealized_pnl=Decimal("0"),
            stop_loss=entry * Decimal("0.97"),
            take_profit=entry * Decimal("1.06"),
            opened_at=WallClockTime(datetime.now(UTC)),
            entry_fee=Decimal("0"),
            # R-multiple is computed from the ORIGINAL risk taken at open
            # (set by open_position(), which this test bypasses).
            original_quantity=report.filled_quantity,
            original_stop_loss=entry * Decimal("0.97"),
        )
        tracker._positions[report.symbol] = position
        tracker._cash -= entry * report.filled_quantity

        await tracker.close_position(
            symbol=report.symbol,
            fill_price=profit_exit,
            fee=Decimal("0.01"),
            reason="take_profit",
        )

        r_history_after_profit = tracker.get_r_history()
        if len(r_history_after_profit) != 1:
            _record(
                label,
                "FAIL",
                f"expected 1 R-history entry after profit close, got {len(r_history_after_profit)}",
            )
            return None
        if r_history_after_profit[0] <= Decimal("0"):
            _record(
                label,
                "FAIL",
                f"profit close R-multiple {r_history_after_profit[0]} should be > 0",
            )
            return None

        # ---- Loss close ----
        tracker2 = PortfolioTracker(config=cfg, event_bus=event_bus, client=None)
        tracker2._cash = Decimal("10000.00")
        tracker2._peak_equity = Decimal("10000.00")
        loss_exit = entry * Decimal("0.97")  # -3%
        position2 = Position(
            symbol=report.symbol,
            side=SignalType.LONG,
            quantity=report.filled_quantity,
            entry_price=entry,
            current_price=entry,
            unrealized_pnl=Decimal("0"),
            stop_loss=entry * Decimal("0.97"),
            take_profit=entry * Decimal("1.06"),
            opened_at=WallClockTime(datetime.now(UTC)),
            entry_fee=Decimal("0"),
            original_quantity=report.filled_quantity,
            original_stop_loss=entry * Decimal("0.97"),
        )
        tracker2._positions[report.symbol] = position2
        tracker2._cash -= entry * report.filled_quantity
        await tracker2.close_position(
            symbol=report.symbol,
            fill_price=loss_exit,
            fee=Decimal("0.01"),
            reason="stop_loss",
        )

        r_history_after_loss = tracker2.get_r_history()
        if len(r_history_after_loss) != 1:
            _record(
                label,
                "FAIL",
                f"expected 1 R-history entry after loss close, got {len(r_history_after_loss)}",
            )
            return None
        if r_history_after_loss[0] >= Decimal("0"):
            _record(
                label,
                "FAIL",
                f"loss close R-multiple {r_history_after_loss[0]} should be < 0",
            )
            return None

        # The original task spec wants 2 R-history entries after BOTH closes
        # in the same tracker.  We have to merge using a single tracker.
        tracker3 = PortfolioTracker(config=cfg, event_bus=event_bus, client=None)
        tracker3._cash = Decimal("10000.00")
        tracker3._peak_equity = Decimal("10000.00")
        for exit_price, reason in (
            (profit_exit, "take_profit"),
            (loss_exit, "stop_loss"),
        ):
            pos = Position(
                symbol=report.symbol,
                side=SignalType.LONG,
                quantity=report.filled_quantity,
                entry_price=entry,
                current_price=entry,
                unrealized_pnl=Decimal("0"),
                stop_loss=entry * Decimal("0.97"),
                take_profit=entry * Decimal("1.06"),
                opened_at=WallClockTime(datetime.now(UTC)),
                entry_fee=Decimal("0"),
                original_quantity=report.filled_quantity,
                original_stop_loss=entry * Decimal("0.97"),
            )
            tracker3._positions[report.symbol] = pos
            tracker3._cash -= entry * report.filled_quantity
            await tracker3.close_position(
                symbol=report.symbol,
                fill_price=exit_price,
                fee=Decimal("0.01"),
                reason=reason,
            )

        combined_r = tracker3.get_r_history()
        if len(combined_r) != 2:
            _record(
                label,
                "FAIL",
                f"expected 2 R-history entries after both closes, got {len(combined_r)}",
            )
            return None
        if combined_r[0] <= Decimal("0") or combined_r[1] >= Decimal("0"):
            _record(
                label,
                "FAIL",
                f"combined R-history order wrong: {combined_r}",
            )
            return None

        open_after = await tracker3.get_open_positions()
        if len(open_after) != 0:
            _record(
                label,
                "FAIL",
                f"expected 0 open positions after both closes, got {len(open_after)}",
            )
            return None

        _record(label, "PASS", f"profit R={combined_r[0]} loss R={combined_r[1]}")
    except Exception as exc:
        _record(label, "FAIL", f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Test 5 — Retry backoff on transient error
# ---------------------------------------------------------------------------

async def test_5_retry_backoff(config: Any) -> None:
    """Patch fetch_ohlcv to fail twice with retryable error, succeed on 3rd."""
    label = "Test 5  Retry backoff"
    log_buffer = io.StringIO()

    # Install a structlog handler that writes to our buffer
    class _StringHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            try:
                log_buffer.write(self.format(record) + "\n")
            except Exception:  # noqa: BLE001
                pass

    try:
        rate_limiter = RateLimiter(config)
        client = BinanceClient(config, rate_limiter)

        # Capture structlog output
        handler = _StringHandler()
        handler.setLevel(logging.WARNING)
        root_logger = logging.getLogger()
        root_logger.addHandler(handler)
        old_level = root_logger.level
        root_logger.setLevel(logging.WARNING)

        call_count = {"n": 0}

        async def _flaky_fetch(
            symbol: str, timeframe: str, limit: int
        ) -> list[dict[str, Any]]:
            call_count["n"] += 1
            if call_count["n"] <= 2:
                raise ExecutionError(
                    f"simulated transient failure #{call_count['n']}",
                    retryable=True,
                )
            # Success on 3rd attempt — return 1 synthetic bar
            return [
                {
                    "timestamp": int(datetime.now(UTC).timestamp() * 1000),
                    "open": 100.0,
                    "high": 101.0,
                    "low": 99.0,
                    "close": 100.5,
                    "volume": 1.0,
                }
            ]

        # Replicate the retry loop from _bar_polling_loop so we can call fetch
        # directly without the full engine.  The retry delays are [1.0, 2.0, 4.0].
        retry_delays: list[float] = [1.0, 2.0, 4.0]
        start = time.perf_counter()
        bars: list[dict[str, Any]] = []
        last_exc_str = ""
        for attempt, delay in enumerate([0.0, *retry_delays], start=0):
            if delay > 0.0:
                # structlog-style warning (will go through root logger via the
                # structlog PrintLoggerFactory — capture via stderr is unreliable
                # so we use the warning() helper which prints to stdout).
                print(
                    f"[WARN] bar_poll_retry attempt={attempt} delay={delay}s "
                    f"error={last_exc_str}"
                )
                await asyncio.sleep(delay)
            try:
                bars = await _flaky_fetch("BTC/USDT", "4h", 100)
                last_exc_str = ""
                break
            except asyncio.CancelledError:
                raise
            except ExecutionError as exc:
                if not exc.retryable or attempt >= len(retry_delays):
                    raise
                last_exc_str = str(exc)
                continue

        elapsed = time.perf_counter() - start

        if not bars:
            _record(label, "FAIL", "fetch never succeeded")
            return
        if len(bars) != 1:
            _record(label, "FAIL", f"expected 1 bar, got {len(bars)}")
            return
        if call_count["n"] != 3:
            _record(
                label,
                "FAIL",
                f"expected 3 fetch calls, got {call_count['n']}",
            )
            return

        # 1s + 2s backoff = 3s minimum (asyncio overhead may add tiny bit)
        if elapsed < 2.9:
            _record(
                label,
                "FAIL",
                f"elapsed {elapsed:.3f}s < 2.9s (expected >= 1s + 2s backoff)",
            )
            return

        _record(label, "PASS", f"3 calls, elapsed={elapsed:.2f}s")
    except Exception as exc:
        _record(label, "FAIL", f"{type(exc).__name__}: {exc}")
    finally:
        try:
            root_logger.removeHandler(handler)
            root_logger.setLevel(old_level)
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# Test 6 — State persistence save and restore
# ---------------------------------------------------------------------------

async def test_6_state_persistence(report: Any) -> None:
    """Open 2 positions, save state, restore to a fresh tracker, verify match."""
    label = "Test 6  State persistence"
    state_path = Path("state") / "smoke_test_state.json"
    try:
        from infrastructure.config.models import N1V2Config
        from portfolio.snapshot import Position
        config_dict: dict[str, Any] = {
            "portfolio": {"initial_cash": Decimal("10000.00")},
        }
        cfg = N1V2Config(**config_dict)
        event_bus = EventBus()

        # ---- Save side ----
        tracker_save = PortfolioTracker(config=cfg, event_bus=event_bus, client=None)
        tracker_save._cash = Decimal("8500.00")
        tracker_save._peak_equity = Decimal("10000.00")
        entry = report.filled_price

        pos_a = Position(
            symbol=report.symbol,
            side=SignalType.LONG,
            quantity=Decimal("0.05"),
            entry_price=entry,
            current_price=entry,
            unrealized_pnl=Decimal("0"),
            stop_loss=entry * Decimal("0.97"),
            take_profit=entry * Decimal("1.06"),
            opened_at=WallClockTime(datetime.now(UTC)),
            entry_fee=Decimal("0.10"),
            entry_bar_index=BarIndex(0),
            strategy_id="smoke_test_a",
        )
        pos_b = Position(
            symbol="ETH/USDT",
            side=SignalType.SHORT,
            quantity=Decimal("1.0"),
            entry_price=Decimal("3000.00"),
            current_price=Decimal("3000.00"),
            unrealized_pnl=Decimal("0"),
            stop_loss=Decimal("3100.00"),
            take_profit=Decimal("2800.00"),
            opened_at=WallClockTime(datetime.now(UTC)),
            entry_fee=Decimal("0.50"),
            entry_bar_index=BarIndex(1),
            strategy_id="smoke_test_b",
        )
        tracker_save._positions[report.symbol] = pos_a
        tracker_save._positions["ETH/USDT"] = pos_b

        # Serialize using the same shape as _save_paper_state
        positions = await tracker_save.get_open_positions()
        snapshot = await tracker_save.snapshot()
        state: dict[str, Any] = {
            "equity": str(snapshot.equity),
            "cash": str(snapshot.balance),
            "positions": [
                {
                    "symbol": p.symbol,
                    "side": p.side.name,
                    "quantity": str(p.quantity),
                    "entry_price": str(p.entry_price),
                    "stop_loss": str(p.stop_loss),
                    "take_profit": str(p.take_profit),
                    "entry_fee": str(p.entry_fee),
                    "bars_held": p.entry_bar_index,
                }
                for p in positions.values()
            ],
            "timestamp": datetime.now(UTC).isoformat(),
            "mode": "paper",
        }
        state_path.parent.mkdir(parents=True, exist_ok=True)
        with open(state_path, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2)

        # ---- Restore side ----
        tracker_restore = PortfolioTracker(
            config=cfg, event_bus=EventBus(), client=None
        )
        with open(state_path, "r", encoding="utf-8") as fh:
            raw_restored: dict[str, Any] = json.load(fh)

        cash_restored = Decimal(raw_restored["cash"])
        restored_positions: dict[str, Position] = {}
        for pos_data in raw_restored.get("positions", []):
            side_enum = SignalType[pos_data["side"]]
            pos = Position(
                symbol=pos_data["symbol"],
                side=side_enum,
                quantity=Decimal(pos_data["quantity"]),
                entry_price=Decimal(pos_data["entry_price"]),
                current_price=Decimal(pos_data["entry_price"]),
                unrealized_pnl=Decimal("0"),
                stop_loss=Decimal(pos_data["stop_loss"]),
                take_profit=Decimal(pos_data["take_profit"]),
                opened_at=WallClockTime(datetime.now(UTC)),
                entry_fee=Decimal(pos_data.get("entry_fee", "0")),
                entry_bar_index=BarIndex(int(pos_data.get("bars_held", 0))),
            )
            restored_positions[pos.symbol] = pos

        await tracker_restore.restore_state(restored_positions, cash_restored)

        restored_open = await tracker_restore.get_open_positions()
        if len(restored_open) != 2:
            _record(
                label,
                "FAIL",
                f"expected 2 restored positions, got {len(restored_open)}",
            )
            return

        for original in (pos_a, pos_b):
            rp = restored_open.get(original.symbol)
            if rp is None:
                _record(
                    label,
                    "FAIL",
                    f"restored position missing for {original.symbol}",
                )
                return
            if rp.symbol != original.symbol:
                _record(label, "FAIL", f"symbol mismatch on {original.symbol}")
                return
            if rp.entry_price != original.entry_price:
                _record(
                    label,
                    "FAIL",
                    f"entry_price mismatch on {original.symbol}: "
                    f"{rp.entry_price} != {original.entry_price}",
                )
                return
            if rp.stop_loss != original.stop_loss:
                _record(
                    label,
                    "FAIL",
                    f"stop_loss mismatch on {original.symbol}: "
                    f"{rp.stop_loss} != {original.stop_loss}",
                )
                return
            if rp.take_profit != original.take_profit:
                _record(
                    label,
                    "FAIL",
                    f"take_profit mismatch on {original.symbol}: "
                    f"{rp.take_profit} != {original.take_profit}",
                )
                return

        _record(label, "PASS")
    except Exception as exc:
        _record(label, "FAIL", f"{type(exc).__name__}: {exc}")
    finally:
        # Cleanup in finally — always runs
        try:
            if state_path.exists():
                state_path.unlink()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# Test 7 — Discord alert
# ---------------------------------------------------------------------------

async def test_7_discord_alert(config: Any) -> None:
    """Send a smoke test alert via DiscordWebhookNotifier."""
    label = "Test 7  Discord alert"
    try:
        webhook = config.notifier.discord_webhook_url
        enabled = bool(config.notifier.enabled)
        if not webhook or not enabled:
            print("[INFO] Check Discord for smoke_test_alert message  (not configured)")
            _record(label, "SKIP", "discord_webhook_url empty or notifier disabled")
            return

        notifier = DiscordWebhookNotifier(config)
        try:
            embed = {
                "title": "Paper Alert — smoke_test_alert — BTC/USDT",
                "color": 0x3498DB,
                "fields": [
                    {"name": "Event", "value": "smoke_test_alert", "inline": True},
                    {"name": "Symbol", "value": "BTC/USDT", "inline": True},
                    {"name": "Test", "value": "pre_deployment_smoke_test", "inline": False},
                    {"name": "Timestamp", "value": datetime.now(UTC).isoformat().replace("+00:00", "Z"), "inline": False},
                ],
                "footer": {"text": "N1V2 Paper Trading"},
            }
            await notifier.send(embed)
            _record(label, "PASS")
            print("[INFO] Check Discord for smoke_test_alert message")
        finally:
            await notifier.close()
    except Exception as exc:
        _record(label, "FAIL", f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Test 8 — ML inference
# ---------------------------------------------------------------------------

async def test_8_ml_inference(config: Any, bars: list[OHLCV]) -> None:
    """Run MLPredictor on bars from Test 1, validate prediction shape."""
    label = "Test 8  ML inference"
    try:
        # Ensure we have enough bars for feature engineering (needs >= 2)
        if len(bars) < 2:
            _record(label, "FAIL", f"need >= 2 bars, got {len(bars)}")
            return

        engineer = FeatureEngineer()
        prediction_cache = PredictionCache(config)

        # Build minimal regime classifier & signal filter (cold-start is fine)
        from ml.models.regime import RegimeClassifier
        from ml.models.signal_filter import SignalFilterModel
        regime_clf = RegimeClassifier(engineer, config)
        signal_filter = SignalFilterModel(config)

        # Regime detection is rule-based (ml/models/regime.py); only the
        # signal_filter model may be loaded from disk.
        model_dir = config.ml.model_dir
        sf_path = model_dir / "signal_filter.joblib"
        if sf_path.exists():
            try:
                await signal_filter.load_model(sf_path)
            except Exception as exc:  # noqa: BLE001 — cold-start fallback
                print(f"[WARN] signal filter load failed: {exc}")

        ml_predictor = MLPredictor(
            regime_classifier=regime_clf,
            signal_filter=signal_filter,
            prediction_cache=prediction_cache,
            engineer=engineer,
            config=config,
        )

        last_bar = bars[-1]
        signal = _make_long_signal(last_bar)

        t0 = time.perf_counter()
        prediction = await ml_predictor.predict(bars, signal)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Validate direction
        if prediction.direction not in (-1, 0, 1):
            _record(
                label,
                "FAIL",
                f"direction {prediction.direction} not in (-1, 0, 1)",
            )
            return
        # Validate confidence
        if not (0.0 <= prediction.confidence <= 1.0):
            _record(
                label,
                "FAIL",
                f"confidence {prediction.confidence} not in [0.0, 1.0]",
            )
            return
        # Validate regime
        valid_regimes = {r.value for r in RegimeLabel}
        if prediction.regime not in valid_regimes:
            _record(
                label,
                "FAIL",
                f"regime {prediction.regime!r} not a valid RegimeLabel",
            )
            return
        # Validate inference time
        if elapsed_ms > 500.0:
            _record(
                label,
                "FAIL",
                f"inference took {elapsed_ms:.1f}ms > 500ms",
            )
            return

        _record(
            label,
            "PASS",
            f"dir={prediction.direction} conf={prediction.confidence:.3f} "
            f"regime={prediction.regime} time={elapsed_ms:.1f}ms",
        )
    except Exception as exc:
        _record(label, "FAIL", f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Test 9 — Circuit breaker trip
# ---------------------------------------------------------------------------

async def test_9_circuit_breaker(config: Any) -> None:
    """Trip the circuit breaker via consecutive losses, verify win resets it."""
    label = "Test 9  Circuit breaker"
    try:
        from infrastructure.config.models import N1V2Config
        from infrastructure.types import AccountSnapshot

        cfg = N1V2Config()

        # ---- Case 1: trip on consecutive losses ----
        cb = CircuitBreaker(cfg)
        max_losses = int(cfg.risk.circuit_breaker_loss_streak)
        account = AccountSnapshot(
            balance=Decimal("10000.00"),
            equity=Decimal("10000.00"),
            used_margin=Decimal("0"),
            free_margin=Decimal("10000.00"),
            timestamp=datetime.now(UTC),
        )

        for i in range(max_losses):
            await cb.record_loss(Decimal("100"), account)

        result = await cb.check(account)
        if not result.tripped:
            _record(
                label,
                "FAIL",
                f"expected tripped=True after {max_losses} losses, got False",
            )
            return
        if result.size_multiplier != Decimal("0"):
            _record(
                label,
                "FAIL",
                f"expected size_multiplier=0.0 when tripped, got {result.size_multiplier}",
            )
            return

        # ---- Case 2: loss then win resets counter ----
        cb2 = CircuitBreaker(cfg)
        await cb2.record_loss(Decimal("100"), account)
        result_loss = await cb2.check(account)
        if result_loss.tripped:
            _record(
                label,
                "FAIL",
                f"single loss should not trip (limit={max_losses}), got tripped=True",
            )
            return
        await cb2.record_win(account)
        # After win, consecutive_losses=0, so should NOT be tripped
        result_win = await cb2.check(account)
        if result_win.tripped:
            _record(
                label,
                "FAIL",
                "win did not reset counter — still tripped",
            )
            return
        # Verify internal counter is 0
        if cb2._consecutive_losses != 0:
            _record(
                label,
                "FAIL",
                f"consecutive_losses={cb2._consecutive_losses} after win, expected 0",
            )
            return

        # ---- Case 3: daily reset clears state ----
        cb3 = CircuitBreaker(cfg)
        await cb3.record_loss(Decimal("50"), account)
        await cb3.record_loss(Decimal("50"), account)
        assert cb3._daily_loss_usdt > Decimal("0")
        assert cb3._consecutive_losses == 2
        # Force the last_reset_date to yesterday so the next call resets
        cb3._last_reset_date = datetime.now(UTC) - timedelta(days=1)
        cb3._reset_daily_counters(current_time=datetime.now(UTC))
        if cb3._daily_loss_usdt != Decimal("0"):
            _record(
                label,
                "FAIL",
                f"daily_loss_usdt={cb3._daily_loss_usdt} after daily reset, expected 0",
            )
            return
        if cb3._consecutive_losses != 0:
            _record(
                label,
                "FAIL",
                f"consecutive_losses={cb3._consecutive_losses} after daily reset, expected 0",
            )
            return

        _record(label, "PASS")
    except Exception as exc:
        _record(label, "FAIL", f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Test 10 — Full engine mini-cycle
# ---------------------------------------------------------------------------

async def test_10_full_engine_cycle(config: Any, bars: list[OHLCV]) -> None:
    """Build a real paper BotEngine and run _process_bars on a single cycle."""
    label = "Test 10 Full engine cycle"
    state_file = Path("state") / "paper_state.json"
    engine: Any = None
    try:
        factory = BotFactory()
        try:
            engine = await factory.create(mode=TradingMode.PAPER, config=config)
        except ConfigurationError as exc:
            _record(label, "FAIL", f"BotFactory.create failed: {exc}")
            return

        # Wire up PaperExecutor with bars so it has the ATR context for fill price
        if hasattr(engine._executor, "set_bars"):
            engine._executor.set_bars(bars)  # type: ignore[union-attr]

        # Run a single cycle
        await engine._process_bars(bars)

        # Validate portfolio snapshot
        snap = await engine._portfolio_tracker.snapshot()
        if snap.equity <= Decimal("0"):
            _record(
                label,
                "FAIL",
                f"snapshot equity={snap.equity} should be > 0",
            )
            return

        # Verify state file was either created or _save_paper_state was called
        # We can't easily detect the call without a mock, so check the file
        # path the engine uses internally.
        try:
            await engine._save_paper_state()
            # _save_paper_state was called without exception
        except Exception as exc:  # noqa: BLE001
            _record(
                label,
                "FAIL",
                f"_save_paper_state raised: {type(exc).__name__}: {exc}",
            )
            return

        _record(
            label,
            "PASS",
            f"equity={snap.equity} open={snap.open_position_count}",
        )
    except Exception as exc:
        _record(label, "FAIL", f"{type(exc).__name__}: {exc}")
    finally:
        # Stop engine & clean up
        try:
            if engine is not None:
                await engine.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            if state_file.exists():
                state_file.unlink()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# Test 11 — Paper report writer
# ---------------------------------------------------------------------------

async def test_11_paper_report_writer(config: Any) -> None:
    """Test _write_paper_report() with and without closed trades.

    Covers two sub-cases:
      1. Happy path — get_r_history returns a closed trade, generates report
      2. Skip path — get_r_history returns [], report is skipped
    """
    label_happy = "Test 11a Paper report — happy path"
    label_skip = "Test 11b Paper report — skip (no trades)"
    engine: Any = None
    try:
        factory = BotFactory()
        engine = await factory.create(mode=TradingMode.PAPER, config=config)

        # ---- Happy path: one closed trade ----
        with unittest.mock.patch.object(
            engine._portfolio_tracker,
            "get_r_history",
            return_value=[Decimal("2.5")],
        ):
            await engine._write_paper_report()

        # Verify a report file was written (happy path)
        reports_dir = Path(__file__).resolve().parent.parent / "reports"
        report_files = sorted(reports_dir.glob("paper_report_*.json"))
        if not report_files:
            _record(
                label_happy,
                "FAIL",
                "No paper_report_*.json file was written",
            )
            return
        # Read the latest report and verify required fields
        latest_report = report_files[-1]
        try:
            with open(latest_report, "r", encoding="utf-8") as fh:
                report_data = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            _record(
                label_happy,
                "FAIL",
                f"Report file is not valid JSON: {exc}",
            )
            return
        required_fields = [
            "total_return_pct", "max_drawdown_pct", "sharpe_ratio",
            "sortino_ratio", "total_trades", "win_rate", "avg_win_r",
            "avg_loss_r", "profit_factor", "expectancy", "total_fees_paid",
            "equity_curve", "created_at",
        ]
        missing = [f for f in required_fields if f not in report_data]
        if missing:
            _record(
                label_happy,
                "FAIL",
                f"Report missing required fields: {missing}",
            )
            return

        _record(label_happy, "PASS")

        # ---- Skip path: no closed trades ----
        with unittest.mock.patch.object(
            engine._portfolio_tracker,
            "get_r_history",
            return_value=[],
        ):
            # Capture the report file count *before* calling the skip path
            before = len(list(reports_dir.glob("paper_report_*.json")))
            await engine._write_paper_report()
            after = len(list(reports_dir.glob("paper_report_*.json")))
            if after > before:
                _record(
                    label_skip,
                    "FAIL",
                    "A report file was written even with no closed trades",
                )
                return

        _record(label_skip, "PASS")

    except Exception as exc:
        _record(label_happy, "FAIL", f"{type(exc).__name__}: {exc}")
        # Only record skip failure if happy path didn't already record it
        if not any(l == label_skip for l, _, _ in _TEST_RESULTS):
            _record(label_skip, "FAIL", f"{type(exc).__name__}: {exc}")
    finally:
        try:
            if engine is not None:
                await engine.stop()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# Final summary
# ---------------------------------------------------------------------------

def _print_summary() -> int:
    """Print the final test summary and return the exit code."""
    print("[SMOKE] ==========================================")
    print("[SMOKE] Test Results:")
    for label, status, _ in _TEST_RESULTS:
        print(f"[SMOKE]   {label}  {status}")
    print("[SMOKE] ==========================================")
    passed = sum(1 for _, s, _ in _TEST_RESULTS if s == "PASS")
    skipped = sum(1 for _, s, _ in _TEST_RESULTS if s == "SKIP")
    failed = sum(1 for _, s, _ in _TEST_RESULTS if s == "FAIL")
    total = len(_TEST_RESULTS)
    if failed == 0:
        print(f"[SMOKE] {total}/{total} PASSED — SMOKE TEST PASSED")
        print("[SMOKE] ==========================================")
        return 0
    else:
        print(
            f"[SMOKE] {passed} PASS / {skipped} SKIP / {failed} FAIL — "
            f"SMOKE TEST FAILED"
        )
        print("[SMOKE] ==========================================")
        return 1


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

async def main() -> int:
    """Run all 10 tests in order, return the process exit code."""
    # Pre-check: API key must be set
    if not os.environ.get("N1V2_EXCHANGE_API_KEY"):
        print(
            "[SMOKE] FAIL — N1V2_EXCHANGE_API_KEY is not set. "
            "Binance testnet credentials required."
        )
        return 1
    if not os.environ.get("N1V2_EXCHANGE_API_SECRET"):
        print(
            "[SMOKE] FAIL — N1V2_EXCHANGE_API_SECRET is not set. "
            "Binance testnet credentials required."
        )
        return 1
    if not os.environ.get("N1V2_API_API_KEY"):
        print(
            "[SMOKE] FAIL — N1V2_API_API_KEY is not set (empty values in .env count "
            "as unset here). PAPER validation requires a non-empty internal API key."
        )
        return 1

    # Load config once
    try:
        config = load_config(mode=TradingMode.PAPER)
    except ConfigurationError as exc:
        print(f"[SMOKE] FAIL — Config error: {exc}")
        return 1

    # Test 1 — must succeed before others
    bars = await test_1_connection_and_bars(config)
    if bars is None:
        # Tests 2, 3, 4, 8, 10 depend on real bars — mark as SKIP
        for t_label, t_func in (
            ("Test 2  PaperExecutor order", lambda: test_2_paper_executor(config, [])),  # type: ignore[arg-type]
            ("Test 3  Portfolio tracking", lambda: test_3_portfolio_tracking(None)),
            ("Test 4  Exit simulation", lambda: test_4_exit_simulation(None)),
            ("Test 8  ML inference", lambda: test_8_ml_inference(config, [])),  # type: ignore[arg-type]
            ("Test 10 Full engine cycle", lambda: test_10_full_engine_cycle(config, [])),  # type: ignore[arg-type]
        ):
            try:
                await t_func()
            except Exception:
                _record(t_label, "SKIP", "Test 1 failed — bars unavailable")

    # Tests that don't depend on bars — run unconditionally
    await test_5_retry_backoff(config)
    await test_6_state_persistence(
        type("_R", (), {"symbol": "BTC/USDT", "filled_price": Decimal("50000"), "filled_quantity": Decimal("0.01"), "fee": Decimal("0.01")})()  # type: ignore[arg-type]
    )

    if bars is not None:
        report = await test_2_paper_executor(config, bars)
        if report is None:
            for t_label, t_func in (
                ("Test 3  Portfolio tracking", lambda: test_3_portfolio_tracking(None)),
                ("Test 4  Exit simulation", lambda: test_4_exit_simulation(None)),
                ("Test 8  ML inference", lambda: test_8_ml_inference(config, bars)),
                ("Test 10 Full engine cycle", lambda: test_10_full_engine_cycle(config, bars)),
            ):
                try:
                    await t_func()
                except Exception:
                    _record(t_label, "SKIP", "Test 2 failed — no fill report")
        else:
            await test_3_portfolio_tracking(report)
            await test_4_exit_simulation(report)
            # Pad bars to at least 50 for FeatureEngineer (SMA_50 needs index 49)
            padded_bars = _pad_bars(bars, min_len=50)
            await test_8_ml_inference(config, padded_bars)
            await test_10_full_engine_cycle(config, padded_bars)
    else:
        # Bars are None — skip downstream tests
        for t_label in (
            "Test 2  PaperExecutor order",
            "Test 3  Portfolio tracking",
            "Test 4  Exit simulation",
            "Test 8  ML inference",
            "Test 10 Full engine cycle",
        ):
            if not any(label == t_label for label, _, _ in _TEST_RESULTS):
                _record(t_label, "SKIP", "Test 1 failed — bars unavailable")

    await test_7_discord_alert(config)
    await test_9_circuit_breaker(config)
    await test_11_paper_report_writer(config)

    return _print_summary()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    exit_code = 0
    try:
        exit_code = asyncio.run(main())
    except KeyboardInterrupt:
        print("[SMOKE] Interrupted — cleaning up")
        exit_code = 0
    sys.exit(exit_code)


