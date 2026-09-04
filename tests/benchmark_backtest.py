from __future__ import annotations

"""Performance benchmarks for backtest pipeline components.

These benchmarks use ``time.perf_counter`` only — no ``pytest-benchmark``
dependency.  They run as standard ``test_*`` functions under the project's
``asyncio_mode = "auto"`` setting.
"""

import time
from collections import deque
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from infrastructure.enums import RegimeLabel, SignalStrength, SignalType, Timeframe, TradingMode
from infrastructure.types import MLPrediction, OHLCV
from ml.features.engineer import FeatureEngineer

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_bars(n: int, base_price: Decimal = Decimal("50000")) -> list[OHLCV]:
    """Build ``n`` synthetic 4h OHLCV bars starting at 2024-01-01 00:00 UTC.

    Each bar's timestamp is spaced 4 hours apart.  Prices vary slightly per
    bar around *base_price* while respecting the OHLCV validation invariants.
    """
    bars: list[OHLCV] = []
    close = base_price
    for i in range(n):
        ts = datetime(2024, 1, 1, tzinfo=UTC) + timedelta(hours=4 * i)
        bars.append(
            OHLCV(
                symbol="BTC/USDT",
                timeframe=Timeframe.H4,
                timestamp=ts,
                open=close,
                high=close + Decimal("300"),
                low=close - Decimal("300"),
                close=close,
                volume=Decimal("100"),
            )
        )
        # creep close slightly so each bar is unique
        close += Decimal("10")
    return bars


# ---------------------------------------------------------------------------
# Benchmark 1 – FeatureEngineer.compute()
# ---------------------------------------------------------------------------


def test_bench_feature_engineer_compute() -> None:
    """Time 50 calls to ``FeatureEngineer.compute()`` with cache misses."""
    engineer = FeatureEngineer()
    bars = _make_bars(200)

    # Warm up — one initial call to populate cache
    engineer.compute(bars)

    start = time.perf_counter()
    for _ in range(50):
        # Force a cache miss by advancing the last bar's timestamp
        last = bars[-1]
        new_last = OHLCV(
            symbol=last.symbol,
            timeframe=last.timeframe,
            timestamp=last.timestamp + timedelta(hours=4),
            open=last.open,
            high=last.high,
            low=last.low,
            close=last.close,
            volume=last.volume,
        )
        bars = bars[:-1] + [new_last]
        engineer.compute(bars)

    elapsed = time.perf_counter() - start
    print(f"\n  FeatureEngineer.compute  (50 calls): {elapsed:.3f}s")
    assert elapsed < 5.0, f"FeatureEngineer 50 calls took {elapsed:.3f}s (limit: 5.0s)"


# ---------------------------------------------------------------------------
# Benchmark 2 – deque → list copy
# ---------------------------------------------------------------------------


def test_bench_deque_buffer_copy() -> None:
    """Time 10 000 ``list(deque)`` copies of a 200-bar buffer."""
    bars = _make_bars(200)
    d = deque(bars, maxlen=200)

    start = time.perf_counter()
    for _ in range(10_000):
        _ = list(d)

    elapsed = time.perf_counter() - start
    print(f"\n  deque → list copy (10 000): {elapsed:.3f}s")
    assert elapsed < 1.0, f"deque copy 10 000 times took {elapsed:.3f}s (limit: 1.0s)"


# ---------------------------------------------------------------------------
# Benchmark 3 – BotEngine._process_bars() pipeline
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bench_process_bars_pipeline() -> None:
    """Time 50 calls to ``BotEngine._process_bars()`` with all deps mocked.

    The ML predictor is stubbed to return a fixed ``MLPrediction``.
    All strategies are stubbed to return an empty signal list, so the
    benchmark measures pipeline overhead (context building, ML inference
    stub dispatch, circuit-breaker, signal gathering) without actual
    signal processing.
    """
    # ------------------------------------------------------------------
    # Build 200-bar reference set
    # ------------------------------------------------------------------
    bars = _make_bars(200)

    # ------------------------------------------------------------------
    # Shared mocks
    # ------------------------------------------------------------------
    # Minimal config stub — only fields accessed by _process_bars
    config = MagicMock(spec_set=["risk", "ml", "trading", "backtest", "strategy"])
    config.trading = MagicMock()
    config.trading.mode = TradingMode.BACKTEST
    config.strategy = MagicMock()
    config.strategy.symbols = ["BTC/USDT"]
    config.strategy.timeframes = [Timeframe.H4]
    config.ml = MagicMock()
    config.ml.max_inference_ms = 200
    config.ml.model_dir = "/tmp"
    config.risk = MagicMock()
    config.risk.min_ml_confidence = 0.0
    config.backtest = MagicMock()
    config.backtest.start_date = datetime(2024, 1, 1, tzinfo=UTC)
    config.backtest.end_date = datetime(2024, 2, 1, tzinfo=UTC)

    event_bus = AsyncMock()
    strategies: list[MagicMock] = []
    risk_manager = AsyncMock()
    executor = AsyncMock()
    signal_combiner = MagicMock()
    ml_confidence_filter = MagicMock()

    ml_predictor = MagicMock()
    ml_predictor.predict = AsyncMock(return_value=MLPrediction(
        direction=0,
        confidence=0.5,
        regime=RegimeLabel.UNKNOWN.value,
        model_version="benchmark",
        feature_hash="0000",
    ))

    data_loader = MagicMock()
    data_cache = MagicMock()
    live_feed = MagicMock()
    watchdog = AsyncMock()
    health_registry = MagicMock()
    portfolio_tracker = AsyncMock()
    circuit_breaker = MagicMock()
    exchange_client = MagicMock()
    notifier = MagicMock()

    # Stub portfolio_tracker.snapshot() to return something _process_bars can use
    snapshot = MagicMock()
    snapshot.equity = Decimal("10000")
    snapshot.balance = Decimal("10000")
    snapshot.used_margin = Decimal("0")
    snapshot.free_margin = Decimal("10000")
    snapshot.timestamp = datetime(2024, 1, 1, tzinfo=UTC)
    snapshot.win_count = 0
    snapshot.loss_count = 0
    snapshot.avg_win = Decimal("0")
    snapshot.avg_loss = Decimal("0")
    snapshot.expectancy = Decimal("0")
    snapshot.open_position_count = 0
    snapshot.exposure_by_symbol = {}
    snapshot.total_exposure_pct = Decimal("0")
    portfolio_tracker.snapshot.return_value = snapshot
    portfolio_tracker.get_open_positions = AsyncMock(return_value={})
    portfolio_tracker.peak_equity = Decimal("10000")

    # Circuit breaker stub
    cb_result = MagicMock()
    cb_result.tripped = False
    cb_result.reason = ""
    cb_result.size_multiplier = Decimal("1.0")
    circuit_breaker.check = AsyncMock(return_value=cb_result)
    circuit_breaker._reset_daily_counters = MagicMock()

    # Signal combiner / filter stubs
    signal_combiner.combine.return_value = []
    ml_confidence_filter.filter.return_value = []

    # ------------------------------------------------------------------
    # Minimal BotEngine via import (late to avoid circular issues at
    # module level)
    # ------------------------------------------------------------------
    from core.bot_engine import BotEngine

    bot = BotEngine(
        mode=TradingMode.BACKTEST,
        config=config,
        event_bus=event_bus,
        strategies=strategies,
        risk_manager=risk_manager,
        executor=executor,
        signal_combiner=signal_combiner,
        ml_confidence_filter=ml_confidence_filter,
        ml_predictor=ml_predictor,
        data_loader=data_loader,
        data_cache=data_cache,
        live_feed=live_feed,
        watchdog=watchdog,
        health_registry=health_registry,
        portfolio_tracker=portfolio_tracker,
        circuit_breaker=circuit_breaker,
        exchange_client=exchange_client,
        notifier=notifier,
    )

    # ------------------------------------------------------------------
    # Run 50 iterations, each with a fresh bar set (last-bar timestamp
    # advanced to force feature-engineer cache miss)
    # ------------------------------------------------------------------
    start = time.perf_counter()
    for iteration in range(50):
        # Shift all bar timestamps by 4h * iteration to ensure unique
        # feature-engineer cache keys
        offset = timedelta(hours=4 * iteration)
        shifted_bars = [
            OHLCV(
                symbol=b.symbol,
                timeframe=b.timeframe,
                timestamp=b.timestamp + offset,
                open=b.open,
                high=b.high,
                low=b.low,
                close=b.close,
                volume=b.volume,
            )
            for b in bars
        ]
        # Reset the ML predictor call count mock state
        ml_predictor.predict.reset_mock()
        ml_predictor.predict.return_value = MLPrediction(
            direction=0,
            confidence=0.5,
            regime=RegimeLabel.UNKNOWN.value,
            model_version="benchmark",
            feature_hash="0000",
        )
        await bot._process_bars(shifted_bars)

    elapsed = time.perf_counter() - start
    print(f"\n  BotEngine._process_bars (50 calls): {elapsed:.3f}s")
    assert elapsed < 15.0, f"_process_bars 50 calls took {elapsed:.3f}s (limit: 15.0s)"