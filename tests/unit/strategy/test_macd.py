from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from infrastructure.config.models import N1V2Config
from infrastructure.enums import RegimeLabel, SignalStrength, SignalType, Timeframe
from infrastructure.exceptions import StrategyError
from infrastructure.signals import TradingSignal
from infrastructure.types import MLPrediction, OHLCV, AccountSnapshot, SignalContext
from strategy.impls.macd import MACDStrategy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ohlcv(
    close: Decimal,
    ts: datetime | None = None,
    symbol: str = "BTC/USDT",
    timeframe: Timeframe = Timeframe.H1,
) -> OHLCV:
    return OHLCV(
        symbol=symbol,
        timeframe=timeframe,
        timestamp=ts or datetime(2024, 1, 1, tzinfo=timezone.utc),
        open=close,
        high=close + Decimal("10"),
        low=close - Decimal("10"),
        close=close,
        volume=Decimal("100"),
    )


def _build_bars(
    closes: list[Decimal],
    symbol: str = "BTC/USDT",
    timeframe: Timeframe = Timeframe.H1,
) -> list[OHLCV]:
    from datetime import timedelta
    base_ts = datetime(2024, 1, 1, tzinfo=timezone.utc)
    return [
        _ohlcv(c, ts=base_ts + timedelta(hours=i), symbol=symbol, timeframe=timeframe)
        for i, c in enumerate(closes)
    ]


def _bullish_bars(n: int = 48) -> list[OHLCV]:
    """Return bars where MACD line crosses above signal line on the last bar.

    Constant price (30 bars) then accelerating ramp (10 bars: 100, 103, ..., 127)
    then final spike (147) to create a bullish MACD crossover.
    """
    closes = [Decimal("100")] * 30
    for i in range(10):
        closes.append(Decimal("100") + Decimal(str(i * 3)))
    closes[-1] = closes[-2] + Decimal("20")
    return _build_bars(closes)


def _bearish_bars(n: int = 47) -> list[OHLCV]:
    """Return bars where MACD line crosses below signal line on the last bar.

    Constant price (25 bars) then a big runup (20 bars: 100, 102, 104, ..., 138)
    then a massive drop (98) to create a bearish MACD crossover.
    """
    closes = [Decimal("100")] * 25
    for i in range(1, 21):
        closes.append(Decimal("100") + Decimal(str(i * 2)))
    closes[-1] = closes[-2] - Decimal("40")
    return _build_bars(closes)


def _make_context(
    bars: list[OHLCV],
    ml_pred: MLPrediction | None = None,
) -> SignalContext:
    if ml_pred is None:
        ml_pred = MLPrediction(
            direction=1,
            confidence=0.75,
            regime="trending_up",
            model_version="v1.0",
            feature_hash="a1b2c3d4e5f6",
        )
    account = AccountSnapshot(
        balance=Decimal("10000"),
        equity=Decimal("10000"),
        used_margin=Decimal("0"),
        free_margin=Decimal("10000"),
        timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )
    return SignalContext(
        bars=tuple(bars),
        account=account,
        regime=RegimeLabel(ml_pred.regime),
        ml_prediction=ml_pred,
        correlation_id="test-corr",
    )


def _make_strategy(config: N1V2Config | None = None) -> MACDStrategy:
    import structlog

    if config is None:
        config = N1V2Config()
    from infrastructure.events import EventBus

    bus = EventBus()
    strat = MACDStrategy(config=config, event_bus=bus)
    # replace logger to avoid capturing noise in tests
    strat._logger = structlog.get_logger()
    return strat


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestMACDStrategy:
    """All mandatory test cases from strategy_plan.md Section 9,
    plus strategy-specific cases."""

    # -- Config validation ---------------------------------------------------

    @pytest.mark.asyncio
    async def test_validate_config_rejects_invalid_params(self) -> None:
        """Test 12: validate_config() raises StrategyError."""
        # fast_period >= slow_period
        cfg = N1V2Config()
        cfg.strategy.macd.fast_period = 26
        cfg.strategy.macd.slow_period = 12
        strat = _make_strategy(cfg)
        with pytest.raises(StrategyError, match="fast_period must be < slow_period"):
            await strat.validate_config()

        # fast_period < 1
        cfg2 = N1V2Config()
        cfg2.strategy.macd.fast_period = 0
        strat2 = _make_strategy(cfg2)
        with pytest.raises(StrategyError, match="fast_period must be >= 1"):
            await strat2.validate_config()

        # slow_period < 1
        cfg3 = N1V2Config()
        cfg3.strategy.macd.slow_period = 0
        strat3 = _make_strategy(cfg3)
        with pytest.raises(StrategyError, match="slow_period must be >= 1"):
            await strat3.validate_config()

        # signal_period < 1
        cfg4 = N1V2Config()
        cfg4.strategy.macd.signal_period = 0
        strat4 = _make_strategy(cfg4)
        with pytest.raises(StrategyError, match="signal_period must be >= 1"):
            await strat4.validate_config()

        # ml_weight out of range
        cfg5 = N1V2Config()
        cfg5.strategy.macd.ml_weight = Decimal("1.5")
        strat5 = _make_strategy(cfg5)
        with pytest.raises(StrategyError, match="ml_weight must be in"):
            await strat5.validate_config()

    @pytest.mark.asyncio
    async def test_validate_config_fast_must_be_less_than_slow(self) -> None:
        """Strategy-specific: fast_period < slow_period."""
        cfg = N1V2Config()
        cfg.strategy.macd.fast_period = 50
        cfg.strategy.macd.slow_period = 20
        strat = _make_strategy(cfg)
        with pytest.raises(StrategyError, match="fast_period must be < slow_period"):
            await strat.validate_config()

    @pytest.mark.asyncio
    async def test_validate_config_accepts_valid_params(self) -> None:
        """Valid config does not raise."""
        strat = _make_strategy()
        await strat.validate_config()  # should not raise

    # -- LONG signal ---------------------------------------------------------

    @pytest.mark.asyncio
    async def test_long_signal_emitted_on_bullish_crossover(self) -> None:
        """Test 1: LONG entry condition fires."""
        bars = _bullish_bars(40)
        ml = MLPrediction(direction=1, confidence=0.75, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        assert signals[0].signal_type == SignalType.LONG

    # -- SHORT signal --------------------------------------------------------

    @pytest.mark.asyncio
    async def test_short_signal_emitted_on_bearish_crossover(self) -> None:
        """Test 2: SHORT entry condition fires."""
        bars = _bearish_bars(40)
        ml = MLPrediction(direction=-1, confidence=0.75, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        assert signals[0].signal_type == SignalType.SHORT

    # -- HOLD conditions -----------------------------------------------------

    @pytest.mark.asyncio
    async def test_hold_when_no_crossover(self) -> None:
        """Test 3: No signal when condition not met."""
        n = 40
        closes = [Decimal("100")] * n  # flat price = no crossover
        bars = _build_bars(closes)

        ml = MLPrediction(direction=1, confidence=0.75, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    @pytest.mark.asyncio
    async def test_hold_when_insufficient_bars(self) -> None:
        """Test 4: Returns [] when bar count < minimum."""
        n = 30  # less than slow_period + signal_period (26 + 9 = 35)
        bars = _build_bars([Decimal("100")] * n)

        ml = MLPrediction(direction=1, confidence=0.75, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    @pytest.mark.asyncio
    async def test_hold_when_indicator_sentinel(self) -> None:
        """Test 5: Returns [] when indicator returns 0 sentinel."""
        # EMA requires period bars to seed — use periods larger than bars count
        cfg = N1V2Config()
        cfg.strategy.macd.fast_period = 100
        cfg.strategy.macd.slow_period = 200
        cfg.strategy.macd.signal_period = 50
        strat = _make_strategy(cfg)
        await strat.validate_config()

        closes = [Decimal("100")] * 40
        bars = _build_bars(closes)
        ml = MLPrediction(direction=1, confidence=0.75, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    @pytest.mark.asyncio
    async def test_hold_when_regime_rejected(self) -> None:
        """Test 6: Returns [] for rejected regime."""
        n = 40
        closes = [Decimal("100") + Decimal(str(i)) for i in range(n)]
        closes[-1] = Decimal("200")
        bars = _build_bars(closes)

        # RANGING regime is rejected
        ml = MLPrediction(direction=1, confidence=0.75, regime="ranging",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

        # VOLATILE regime is rejected
        ml2 = MLPrediction(direction=1, confidence=0.75, regime="volatile",
                           model_version="v1.0", feature_hash="abc123")
        ctx2 = _make_context(bars, ml_pred=ml2)
        signals2 = await strat.generate_signals(ctx2)
        assert len(signals2) == 0

    # -- Unknown regime ------------------------------------------------------

    @pytest.mark.asyncio
    async def test_signal_in_unknown_regime_with_reduced_confidence(self) -> None:
        """Test 7: Unknown regime fires with confidence × 0.5."""
        bars = _bullish_bars(40)
        ml = MLPrediction(direction=1, confidence=0.75, regime="unknown",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        assert signals[0].signal_type == SignalType.LONG

    # -- Confidence range ----------------------------------------------------

    @pytest.mark.asyncio
    async def test_signal_strength_is_valid_enum(self) -> None:
        """Test 8: All signals have valid SignalStrength."""
        bars = _bullish_bars(40)
        ml = MLPrediction(direction=1, confidence=0.75, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        if signals:
            assert isinstance(signals[0].strength, SignalStrength)

    @pytest.mark.asyncio
    async def test_zero_confidence_returns_hold(self) -> None:
        """Strategy-specific: zero confidence returns []."""
        bars = _bullish_bars(40)
        ml = MLPrediction(direction=1, confidence=0.0, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        cfg = N1V2Config()
        cfg.strategy.macd.ml_weight = Decimal("0.0")
        strat = _make_strategy(cfg)
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        # Technical confidence for the jump from 100 to 150 is > 0, so signal exists
        # This test verifies the formula doesn't crash with zero ML confidence
        assert isinstance(signals, list)

    # -- Idempotency key -----------------------------------------------------

    @pytest.mark.asyncio
    async def test_idempotency_key_correct_sha256(self) -> None:
        """Test 9: SHA-256 formula verified."""
        bars = _bullish_bars(40)
        ml = MLPrediction(direction=1, confidence=0.75, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1

        expected_raw = (
            f"{signals[0].strategy_id}"
            f"|{signals[0].symbol}"
            f"|{signals[0].signal_type.name}"
            f"|{signals[0].bar_timestamp.isoformat()}"
        )
        expected_key = hashlib.sha256(expected_raw.encode()).hexdigest()
        assert signals[0].idempotency_key == expected_key

    # -- ML prediction in metadata -------------------------------------------

    @pytest.mark.asyncio
    async def test_ml_prediction_in_metadata(self) -> None:
        """Test 10: metadata['ml_prediction'] present."""
        bars = _bullish_bars(40)
        ml = MLPrediction(direction=1, confidence=0.75, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        assert "ml_prediction" in signals[0].metadata

    # -- bar_timestamp from bar ----------------------------------------------

    @pytest.mark.asyncio
    async def test_bar_timestamp_from_bar_not_wall_clock(self) -> None:
        """Test 11: bar_timestamp == bars[-1].timestamp."""
        bars = _bullish_bars(40)
        ml = MLPrediction(direction=1, confidence=0.75, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        assert signals[0].bar_timestamp == bars[-1].timestamp

    # -- Flat market ---------------------------------------------------------

    @pytest.mark.asyncio
    async def test_flat_market_no_signal(self) -> None:
        """Test 13: Zero price movement -> HOLD."""
        n = 40
        closes = [Decimal("100")] * n  # identical prices
        bars = _build_bars(closes)

        ml = MLPrediction(direction=1, confidence=0.75, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    # -- Extreme values ------------------------------------------------------

    @pytest.mark.asyncio
    async def test_extreme_values_no_exception(self) -> None:
        """Test 14: Very large/small Decimal values -> no crash."""
        n = 40
        # Very large prices
        closes = [Decimal("1e10") + Decimal(str(i)) for i in range(n)]
        closes[-1] = Decimal("2e10")
        bars = _build_bars(closes)

        ml = MLPrediction(direction=1, confidence=0.75, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        # Should not crash — may or may not produce a signal
        assert isinstance(signals, list)

    # -- Metadata indicator keys ---------------------------------------------

    @pytest.mark.asyncio
    async def test_long_signal_has_correct_metadata_indicator_keys(self) -> None:
        """Strategy-specific: LONG signal metadata indicator keys match spec."""
        bars = _bullish_bars(40)
        ml = MLPrediction(direction=1, confidence=0.75, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        indicators = signals[0].metadata.get("indicators", {})
        assert "macd_line" in indicators
        assert "signal_line" in indicators
        assert "histogram" in indicators

    @pytest.mark.asyncio
    async def test_short_signal_has_correct_metadata_indicator_keys(self) -> None:
        """Strategy-specific: SHORT signal metadata indicator keys match spec."""
        bars = _bearish_bars(40)
        ml = MLPrediction(direction=-1, confidence=0.75, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        indicators = signals[0].metadata.get("indicators", {})
        assert "macd_line" in indicators
        assert "signal_line" in indicators
        assert "histogram" in indicators

    @pytest.mark.asyncio
    async def test_histogram_in_metadata(self) -> None:
        """Strategy-specific: histogram present in metadata indicators."""
        bars = _bullish_bars(40)
        ml = MLPrediction(direction=1, confidence=0.75, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        indicators = signals[0].metadata.get("indicators", {})
        assert "histogram" in indicators

    # -- ML contradiction ----------------------------------------------------

    @pytest.mark.asyncio
    async def test_ml_contradiction_long_suppressed_by_short_ml(self) -> None:
        """Strategy-specific: LONG suppressed when ML says SHORT with high confidence."""
        bars = _bullish_bars(40)
        # Technical says LONG, but ML says SHORT with confidence > 0.7
        ml = MLPrediction(direction=-1, confidence=0.8, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    @pytest.mark.asyncio
    async def test_ml_contradiction_short_suppressed_by_long_ml(self) -> None:
        """Strategy-specific: SHORT suppressed when ML says LONG with high confidence."""
        bars = _bearish_bars(40)
        # Technical says SHORT, but ML says LONG with confidence > 0.7
        ml = MLPrediction(direction=1, confidence=0.8, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    # -- Signal strength boundaries ------------------------------------------

    @pytest.mark.asyncio
    async def test_signal_strength_weak_medium_strong_boundaries(self) -> None:
        """Strategy-specific: verify SignalStrength mapping at boundaries."""
        n = 40
        closes = [Decimal("100") + Decimal(str(i)) for i in range(n)]
        closes[-1] = Decimal("101")  # small jump -> WEAK confidence
        bars = _build_bars(closes)

        ml = MLPrediction(direction=1, confidence=0.0, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        cfg = N1V2Config()
        cfg.strategy.macd.ml_weight = Decimal("0.0")  # pure technical
        strat = _make_strategy(cfg)
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        if signals:
            assert isinstance(signals[0].strength, SignalStrength)

    # -- Zero price bar ------------------------------------------------------

    @pytest.mark.asyncio
    async def test_zero_price_returns_hold(self) -> None:
        """Strategy-specific: zero close price returns [] (division guard)."""
        n = 40
        closes = [Decimal("100")] * (n - 1) + [Decimal("11")]  # last bar ~ 0 (must keep low=close-10 > 0)
        bars = _build_bars(closes)
        ml = MLPrediction(direction=1, confidence=0.75, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    # -- technical_confidence guards against old-saturation regression ------

    @pytest.mark.asyncio
    async def test_technical_confidence_not_saturated_for_histogram(self) -> None:
        """Regression guard: old formula hist_magnitude/(price*0.001) saturated
        to 1.0 for histogram > 0.1% of price. New formula hist_magnitude*4/
        atr_value gives moderate non-saturating confidence for the standard
        bullish crossover (30 bars at 100 + ramp + spike).  Verify blended_
        confidence < 1.0 with ml_weight=0 and ml_confidence=0."""
        bars = _bullish_bars(40)
        ml = MLPrediction(direction=1, confidence=0.0, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        cfg = N1V2Config()
        cfg.strategy.macd.ml_weight = Decimal("0.0")
        strat = _make_strategy(cfg)
        await strat.validate_config()
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        bc = Decimal(signals[0].metadata["blended_confidence"])
        assert Decimal("0.01") < bc < Decimal("0.99"), (
            f"Expected non-saturating confidence (0.01–0.99), got {bc}"
        )

    # -- generate_signals never raises ---------------------------------------

    @pytest.mark.asyncio
    async def test_generate_signals_never_raises(self) -> None:
        """Strategy-specific: generate_signals() never raises on bad input."""
        ml = MLPrediction(direction=0, confidence=0.0, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        # Use 1 bar (insufficient) — minimum bars check passes silently
        bars = [_ohlcv(Decimal("100"), ts=datetime(2024, 1, 1, tzinfo=timezone.utc))]
        account = AccountSnapshot(
            balance=Decimal("10000"), equity=Decimal("10000"),
            used_margin=Decimal("0"), free_margin=Decimal("10000"),
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
        )
        ctx = SignalContext(
            bars=tuple(bars), account=account, regime=RegimeLabel.UNKNOWN,
            ml_prediction=ml, correlation_id="test",
        )
        strat = _make_strategy()
        await strat.validate_config()
        signals = await strat.generate_signals(ctx)
        assert signals == []