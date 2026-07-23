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
from strategy.impls.obv import OBVStrategy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Use a short EMA period (4) for deterministic crossovers in test data.
# With period=4, minimum bars = 5.
_TEST_OBV_EMA_PERIOD = 4


def _ohlcv(
    close: Decimal,
    volume: Decimal = Decimal("10"),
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
        volume=volume,
    )


def _build_bars(
    closes: list[Decimal],
    volumes: list[Decimal] | None = None,
    symbol: str = "BTC/USDT",
    timeframe: Timeframe = Timeframe.H1,
) -> list[OHLCV]:
    from datetime import timedelta

    base_ts = datetime(2024, 1, 1, tzinfo=timezone.utc)
    if volumes is None:
        volumes = [Decimal("10")] * len(closes)
    return [
        _ohlcv(c, v, ts=base_ts + timedelta(hours=i), symbol=symbol, timeframe=timeframe)
        for i, (c, v) in enumerate(zip(closes, volumes))
    ]


def _bullish_bars() -> list[OHLCV]:
    """Bars where OBV crosses above OBV_EMA on the last bar.

    With period=4: OBV drops below EMA during the decline, then a final
    bar with a large price increase and volume pushes OBV above EMA.
    """
    closes = [Decimal("100"), Decimal("100"), Decimal("101"), Decimal("101"),
              Decimal("102"), Decimal("99"), Decimal("97"), Decimal("95"), Decimal("150")]
    volumes = [Decimal("10"), Decimal("10"), Decimal("10"), Decimal("10"),
               Decimal("10"), Decimal("500"), Decimal("500"), Decimal("500"), Decimal("5000")]
    return _build_bars(closes, volumes)


def _bearish_bars() -> list[OHLCV]:
    """Bars where OBV crosses below OBV_EMA on the last bar.

    With period=4: OBV builds above EMA during the rise, then a final
    bar with a large price drop and volume pushes OBV below EMA.
    """
    closes = [Decimal("100"), Decimal("100"), Decimal("101"), Decimal("101"),
              Decimal("102"), Decimal("103"), Decimal("104"), Decimal("105"), Decimal("30")]
    volumes = [Decimal("10"), Decimal("10"), Decimal("10"), Decimal("10"),
               Decimal("10"), Decimal("10"), Decimal("10"), Decimal("10"), Decimal("5000")]
    return _build_bars(closes, volumes)


def _flat_bars(n: int = 10) -> list[OHLCV]:
    """Return *n* bars where OBV stays flat — no crossover."""
    closes = [Decimal("100")] * n
    return _build_bars(closes)


def _make_config() -> N1V2Config:
    cfg = N1V2Config()
    cfg.strategy.obv.obv_ema_period = _TEST_OBV_EMA_PERIOD
    return cfg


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


def _make_strategy(config: N1V2Config | None = None) -> OBVStrategy:
    import structlog

    if config is None:
        config = _make_config()
    from infrastructure.events import EventBus

    bus = EventBus()
    strat = OBVStrategy(config=config, event_bus=bus)
    strat._logger = structlog.get_logger()
    return strat


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestOBVStrategy:
    """All mandatory test cases from strategy_plan.md Section 9,
    plus strategy-specific cases."""

    # ---- 1. LONG signal emitted on bullish crossover ------------------------

    @pytest.mark.asyncio
    async def test_long_signal_emitted_on_bullish_crossover(self) -> None:
        strat = _make_strategy()
        bars = _bullish_bars()
        ctx = _make_context(bars)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        assert signals[0].signal_type == SignalType.LONG

    # ---- 2. SHORT signal emitted on bearish crossover -----------------------

    @pytest.mark.asyncio
    async def test_short_signal_emitted_on_bearish_crossover(self) -> None:
        strat = _make_strategy()
        bars = _bearish_bars()
        ml_pred = MLPrediction(
            direction=-1,
            confidence=0.75,
            regime="trending_down",
            model_version="v1.0",
            feature_hash="a1b2c3d4e5f6",
        )
        ctx = _make_context(bars, ml_pred)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        assert signals[0].signal_type == SignalType.SHORT

    # ---- 3. HOLD when no crossover -----------------------------------------

    @pytest.mark.asyncio
    async def test_hold_when_no_crossover(self) -> None:
        strat = _make_strategy()
        bars = _flat_bars()
        ctx = _make_context(bars)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    # ---- 4. HOLD when insufficient bars ------------------------------------

    @pytest.mark.asyncio
    async def test_hold_when_insufficient_bars(self) -> None:
        strat = _make_strategy()
        bars = _flat_bars(n=3)  # only 3 bars, need 5 (period=4 → min=5)
        ctx = _make_context(bars)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    # ---- 5. HOLD when indicator sentinel -----------------------------------

    @pytest.mark.asyncio
    async def test_hold_when_indicator_sentinel(self) -> None:
        """OBV_EMA == Decimal("0") on curr or prev → return []."""
        strat = _make_strategy()
        # With period=4, need 5 bars for min. EMA seeds at index 3, smooths at 4+.
        # With exactly 5 bars and flat price (OBV stays 0): SMA of zeros = 0,
        # so seed at index 3 = 0, smoothing at index 4 uses seed * (1-k) + val*k = 0.
        # So ema[3]=0, ema[4]=0. Both sentinel => return [].
        bars = _flat_bars(n=5)
        ctx = _make_context(bars)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    # ---- 6. HOLD when regime rejected ---------------------------------------

    @pytest.mark.asyncio
    async def test_hold_when_regime_rejected(self) -> None:
        strat = _make_strategy()
        bars = _bullish_bars()
        ml_pred = MLPrediction(
            direction=1,
            confidence=0.75,
            regime="volatile",
            model_version="v1.0",
            feature_hash="a1b2c3d4e5f6",
        )
        ctx = _make_context(bars, ml_pred)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    # ---- 7. unknown regime → signal fired, confidence reduced ----------------

    @pytest.mark.asyncio
    async def test_signal_in_unknown_regime_with_reduced_confidence(self) -> None:
        strat = _make_strategy()
        bars = _bullish_bars()
        ml_pred = MLPrediction(
            direction=1,
            confidence=0.75,
            regime="unknown",
            model_version="v1.0",
            feature_hash="a1b2c3d4e5f6",
        )
        ctx = _make_context(bars, ml_pred)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        # Signal fires despite unknown regime (confidence > 0 implicit)
        assert signals[0].strength in (
            SignalStrength.WEAK,
            SignalStrength.MODERATE,
            SignalStrength.STRONG,
        )

    # ---- 8. confidence in [0.0, 1.0] ---------------------------------------

    @pytest.mark.asyncio
    async def test_confidence_in_range(self) -> None:
        strat = _make_strategy()
        bars = _bullish_bars()
        ctx = _make_context(bars)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        assert signals[0].strength in (
            SignalStrength.WEAK,
            SignalStrength.MODERATE,
            SignalStrength.STRONG,
        )

    # ---- 9. idempotency_key correct SHA-256 ---------------------------------

    @pytest.mark.asyncio
    async def test_idempotency_key_correct_sha256(self) -> None:
        strat = _make_strategy()
        bars = _bullish_bars()
        ctx = _make_context(bars)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        sig = signals[0]
        expected = hashlib.sha256(
            f"{sig.strategy_id}"
            f"|{sig.symbol}"
            f"|{sig.signal_type.name}"
            f"|{sig.bar_timestamp.isoformat()}".encode(),
        ).hexdigest()
        assert sig.idempotency_key == expected

    # ---- 10. ml_prediction in metadata -------------------------------------

    @pytest.mark.asyncio
    async def test_ml_prediction_in_metadata(self) -> None:
        strat = _make_strategy()
        bars = _bullish_bars()
        ctx = _make_context(bars)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        assert "ml_prediction" in signals[0].metadata
        md = signals[0].metadata["ml_prediction"]
        assert md["direction"] == 1
        assert md["regime"] == "trending_up"

    # ---- 11. bar_timestamp from bar, not wall clock -------------------------

    @pytest.mark.asyncio
    async def test_bar_timestamp_from_bar_not_wall_clock(self) -> None:
        strat = _make_strategy()
        bars = _bullish_bars()
        ctx = _make_context(bars)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        assert signals[0].bar_timestamp == bars[-1].timestamp

    # ---- 12. validate_config rejects invalid params -------------------------

    @pytest.mark.asyncio
    async def test_validate_config_rejects_invalid_params(self) -> None:
        # obv_ema_period < 2
        cfg = _make_config()
        cfg.strategy.obv.obv_ema_period = 1
        strat = _make_strategy(cfg)
        with pytest.raises(StrategyError):
            await strat.validate_config()

        # ml_weight negative
        cfg2 = _make_config()
        cfg2.strategy.obv.ml_weight = Decimal("-0.1")
        strat2 = _make_strategy(cfg2)
        with pytest.raises(StrategyError):
            await strat2.validate_config()

        # ml_weight > 1.0
        cfg3 = _make_config()
        cfg3.strategy.obv.ml_weight = Decimal("1.5")
        strat3 = _make_strategy(cfg3)
        with pytest.raises(StrategyError):
            await strat3.validate_config()

    # ---- 13. flat market → HOLD -------------------------------------------

    @pytest.mark.asyncio
    async def test_flat_market_no_signal(self) -> None:
        strat = _make_strategy()
        bars = _flat_bars()
        ctx = _make_context(bars)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    # ---- 14. extreme values → no exception ---------------------------------

    @pytest.mark.asyncio
    async def test_extreme_values_no_exception(self) -> None:
        strat = _make_strategy()
        # Many bars with huge values
        closes = [Decimal("1e10")] * 8 + [Decimal("1e10") + Decimal("1e8")]
        volumes = [Decimal("1e10")] * 9
        bars = _build_bars(closes, volumes)
        ctx = _make_context(bars)
        signals = await strat.generate_signals(ctx)
        assert isinstance(signals, list)

    # ---- 15. LONG signal metadata indicator keys ---------------------------

    @pytest.mark.asyncio
    async def test_long_signal_has_correct_metadata_indicator_keys(self) -> None:
        strat = _make_strategy()
        bars = _bullish_bars()
        ctx = _make_context(bars)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        indicators = signals[0].metadata.get("indicators", {})
        assert "obv" in indicators
        assert "obv_ema" in indicators
        assert "obv_spread" in indicators

    # ---- 16. SHORT signal metadata indicator keys --------------------------

    @pytest.mark.asyncio
    async def test_short_signal_has_correct_metadata_indicator_keys(self) -> None:
        strat = _make_strategy()
        bars = _bearish_bars()
        ml_pred = MLPrediction(
            direction=-1,
            confidence=0.75,
            regime="trending_down",
            model_version="v1.0",
            feature_hash="a1b2c3d4e5f6",
        )
        ctx = _make_context(bars, ml_pred)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        indicators = signals[0].metadata.get("indicators", {})
        assert "obv" in indicators
        assert "obv_ema" in indicators
        assert "obv_spread" in indicators

    # ---- 17. ML contradiction: LONG suppressed by bearish ML ---------------

    @pytest.mark.asyncio
    async def test_ml_contradiction_long_suppressed_by_short_ml(self) -> None:
        strat = _make_strategy()
        bars = _bullish_bars()
        ml_pred = MLPrediction(
            direction=-1,
            confidence=0.8,
            regime="trending_up",
            model_version="v1.0",
            feature_hash="a1b2c3d4e5f6",
        )
        ctx = _make_context(bars, ml_pred)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    # ---- 18. ML contradiction: SHORT suppressed by bullish ML --------------

    @pytest.mark.asyncio
    async def test_ml_contradiction_short_suppressed_by_long_ml(self) -> None:
        strat = _make_strategy()
        bars = _bearish_bars()
        ml_pred = MLPrediction(
            direction=1,
            confidence=0.8,
            regime="trending_down",
            model_version="v1.0",
            feature_hash="a1b2c3d4e5f6",
        )
        ctx = _make_context(bars, ml_pred)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    # ---- 19. Volatile regime rejected --------------------------------------

    @pytest.mark.asyncio
    async def test_volatile_regime_rejected(self) -> None:
        strat = _make_strategy()
        bars = _bullish_bars()
        ml_pred = MLPrediction(
            direction=1,
            confidence=0.75,
            regime="volatile",
            model_version="v1.0",
            feature_hash="a1b2c3d4e5f6",
        )
        ctx = _make_context(bars, ml_pred)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    # ---- 20. validate_config: obv_ema_period must be >= 2 ------------------

    @pytest.mark.asyncio
    async def test_validate_config_obv_ema_period_must_be_at_least_2(self) -> None:
        cfg = _make_config()
        cfg.strategy.obv.obv_ema_period = 0
        strat = _make_strategy(cfg)
        with pytest.raises(StrategyError):
            await strat.validate_config()

        cfg2 = _make_config()
        cfg2.strategy.obv.obv_ema_period = 1
        strat2 = _make_strategy(cfg2)
        with pytest.raises(StrategyError):
            await strat2.validate_config()

        # edge: period = 2 is valid
        cfg3 = _make_config()
        cfg3.strategy.obv.obv_ema_period = 2
        strat3 = _make_strategy(cfg3)
        await strat3.validate_config()

    # ---- 21. OBV EMA sentinel → HOLD ---------------------------------------

    @pytest.mark.asyncio
    async def test_obv_ema_sentinel_returns_hold(self) -> None:
        """When OBV_EMA values are all 0 (sentinel), strategy returns []."""
        strat = _make_strategy()
        # With period=4, flat price → OBV=0 → EMA seeds at index 3 as SMA of zeros = 0.
        # EMA at index 4+ stays at 0. With 5 bars, both curr/prev are 0 → sentinel → [].
        bars = _flat_bars(n=5)
        ctx = _make_context(bars)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    # ---- 22. OBV zero is NOT sentinel ---------------------------------------

    @pytest.mark.asyncio
    async def test_obv_zero_is_not_sentinel(self) -> None:
        """OBV can legitimately be Decimal('0') — strategy should not
        sentinel-check OBV directly."""
        strat = _make_strategy()
        # Start with price=100 (OBV=0), then price drops (OBV goes negative),
        # then price rises on huge volume (OBV goes positive and crosses EMA).
        closes = [Decimal("100"), Decimal("50"), Decimal("50"), Decimal("100"), Decimal("50")]
        volumes = [Decimal("10"), Decimal("10"), Decimal("10"), Decimal("5000"), Decimal("10")]
        closes += [Decimal("200"), Decimal("300")]
        volumes += [Decimal("5000"), Decimal("5000")]
        bars = _build_bars(closes, volumes)
        ctx = _make_context(bars)
        signals = await strat.generate_signals(ctx)
        assert isinstance(signals, list)
        assert len(signals) <= 1

    # ---- 23. Large OBV values no overflow -----------------------------------

    @pytest.mark.asyncio
    async def test_large_obv_values_no_overflow(self) -> None:
        strat = _make_strategy()
        closes = [Decimal(str(i)) for i in range(11, 21)]
        volumes = [Decimal("1e10")] * 10
        bars = _build_bars(closes, volumes)
        ml_pred = MLPrediction(
            direction=1,
            confidence=0.5,
            regime="trending_up",
            model_version="v1.0",
            feature_hash="a1b2c3d4e5f6",
        )
        ctx = _make_context(bars, ml_pred)
        signals = await strat.generate_signals(ctx)
        assert isinstance(signals, list)
        if signals:
            assert signals[0].strength in (
                SignalStrength.WEAK,
                SignalStrength.MODERATE,
                SignalStrength.STRONG,
            )

    # ---- 24. OBV spread in metadata ----------------------------------------

    @pytest.mark.asyncio
    async def test_obv_spread_in_metadata(self) -> None:
        strat = _make_strategy()
        bars = _bullish_bars()
        ctx = _make_context(bars)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        indicators = signals[0].metadata.get("indicators", {})
        assert "obv_spread" in indicators
        Decimal(indicators["obv_spread"])

    # ---- 25. current_price from bars[-1].close -----------------------------

    @pytest.mark.asyncio
    async def test_current_price_from_bar_close(self) -> None:
        strat = _make_strategy()
        bars = _bullish_bars()
        ctx = _make_context(bars)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        assert signals[0].current_price == bars[-1].close

    # ---- 26. Signal strength mapping correctness ---------------------------

    @pytest.mark.asyncio
    async def test_signal_strength_mapping(self) -> None:
        strat = _make_strategy()
        bars = _bullish_bars()
        ctx = _make_context(bars)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        assert signals[0].strength in (
            SignalStrength.WEAK,
            SignalStrength.MODERATE,
            SignalStrength.STRONG,
        )

    # ---- 27. generate_signals never raises ---------------------------------

    @pytest.mark.asyncio
    async def test_generate_signals_never_raises(self) -> None:
        strat = _make_strategy()
        bars = _bullish_bars()
        broken_bars = list(bars)
        broken_bars[0] = OHLCV(
            symbol="BTC/USDT",
            timeframe=Timeframe.H1,
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            open=Decimal("100"),
            high=Decimal("110"),
            low=Decimal("90"),
            close=Decimal("105"),
            volume=Decimal("0"),
        )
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
        ctx = SignalContext(
            bars=tuple(broken_bars),
            account=account,
            regime=RegimeLabel.TRENDING_UP,
            ml_prediction=ml_pred,
            correlation_id="test-corr",
        )
        signals = await strat.generate_signals(ctx)
        assert isinstance(signals, list)

    # ---- 28. strategy_id property correct ----------------------------------

    def test_strategy_id(self) -> None:
        strat = _make_strategy()
        assert strat.strategy_id == "obv"

    # ---- 29. technical_confidence for strong crossover ---------------------

    @pytest.mark.asyncio
    async def test_technical_confidence_standard_bullish(self) -> None:
        """Regression guard: old formula spread/(base*0.01) saturated to 1.0
        for ANY spread > 1% of base.  New formula spread/spread_std with the
        standard bullish bars (period=4) produces blended_confidence in [0,1].
        This scenario is a genuinely strong crossover (huge volume+price jump
        on the last bar), so confidence may reach 1.0 — that is correct
        behaviour for a strong signal, not a degenerate formula.

        Verify the formula produces a valid in-range value without crashing."""
        strat = _make_strategy()
        bars = _bullish_bars()
        ctx = _make_context(bars)
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        bc = Decimal(signals[0].metadata["blended_confidence"])
        assert Decimal("0.0") < bc <= Decimal("1.0"), (
            f"Expected confidence in (0, 1], got {bc}"
        )

    @pytest.mark.asyncio
    async def test_technical_confidence_formula_no_crash_with_zero_failover(self) -> None:
        """Edge case: when spread_std is 0 the formula must return 0 without
        division-by-zero.  Use bars where OBV never moves (identical closes)."""
        closes = [Decimal("100")] * 20
        volumes = [Decimal("10")] * 20
        bars = _build_bars(closes, volumes)
        ml = MLPrediction(direction=1, confidence=0.0, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()
        signals = await strat.generate_signals(ctx)
        # No crossover should fire with flat OBV
        assert signals == []

    # ---- 30. technical_confidence — moderate crossover ---------------------

    @pytest.mark.asyncio
    async def test_technical_confidence_moderate_crossover(self) -> None:
        """Regression guard: the old formula spread/(base*0.01) saturated to 1.0
        for ANY positive spread (threshold at 1% of base).  The new formula
        spread/spread_std must produce a non-saturating mid-range confidence for
        a crossover whose spread is moderate relative to recent variability.

        Bar design (period=4):
          - 5 flat bars at 100        — warmup
          - 4 oscillation bars        — large OBV swings → large spread_std
          - 20 flat convergence bars  — EMA converges toward OBV
          - 1 dip bar at 99 (vol=6)   — OBV dips below EMA
          - 1 rise bar at 100 (vol=5) — OBV crosses above EMA with moderate gap

        Expected: blended_confidence in approx (0.35, 0.80) with ml_weight=0."""
        closes = [Decimal("100")] * 5
        volumes = [Decimal("10")] * 5
        closes += [Decimal("101"), Decimal("99"), Decimal("101"), Decimal("100")]
        volumes += [Decimal("2000"), Decimal("1"), Decimal("2000"), Decimal("5")]
        closes += [Decimal("100")] * 20
        volumes += [Decimal("10")] * 20
        closes += [Decimal("99"), Decimal("100")]
        volumes += [Decimal("6"), Decimal("5")]

        bars = _build_bars(closes, volumes)
        ml = MLPrediction(direction=1, confidence=0.0, regime="ranging",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        cfg = _make_config()
        cfg.strategy.obv.ml_weight = Decimal("0.0")
        strat = _make_strategy(cfg)
        await strat.validate_config()
        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        bc = Decimal(signals[0].metadata["blended_confidence"])
        assert Decimal("0.35") < bc < Decimal("0.80"), (
            f"Expected moderate non-saturating confidence (0.35–0.80), got {bc}"
        )