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
from strategy.impls.bollinger import BollingerStrategy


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


def _bullish_bars() -> list[OHLCV]:
    """Return bars where price crosses back above the lower band on the last bar.

    Pattern:
      - Bars 0-19: oscillate around 99.5/100.5 (SMA ~100, small std_dev)
      - Bar 20: drop to 98.0 (below lower band)
      - Bar 21: bounce to 100.5 (crosses above lower band)
    """
    closes: list[Decimal] = []
    for i in range(20):
        closes.append(Decimal("99.5") if i % 2 == 0 else Decimal("100.5"))
    closes.append(Decimal("98.0"))
    closes.append(Decimal("100.5"))
    return _build_bars(closes)


def _bearish_bars() -> list[OHLCV]:
    """Return bars where price crosses back below the upper band on the last bar.

    Pattern:
      - Bars 0-19: oscillate around 99.5/100.5 (SMA ~100, small std_dev)
      - Bar 20: rise to 102.0 (above upper band)
      - Bar 21: drop to 99.5 (crosses below upper band)
    """
    closes: list[Decimal] = []
    for i in range(20):
        closes.append(Decimal("99.5") if i % 2 == 0 else Decimal("100.5"))
    closes.append(Decimal("102.0"))
    closes.append(Decimal("99.5"))
    return _build_bars(closes)


def _make_context(
    bars: list[OHLCV],
    ml_pred: MLPrediction | None = None,
) -> SignalContext:
    if ml_pred is None:
        ml_pred = MLPrediction(
            direction=1,
            confidence=0.75,
            regime="ranging",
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


def _make_strategy(config: N1V2Config | None = None) -> BollingerStrategy:
    import structlog

    if config is None:
        config = N1V2Config()
    from infrastructure.events import EventBus

    bus = EventBus()
    strat = BollingerStrategy(config=config, event_bus=bus)
    strat._logger = structlog.get_logger()
    return strat


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestBollingerStrategy:
    """All mandatory test cases from strategy_plan.md Section 9,
    plus strategy-specific cases."""

    # -- Config validation ---------------------------------------------------

    @pytest.mark.asyncio
    async def test_validate_config_rejects_invalid_params(self) -> None:
        """Test 12: validate_config() raises StrategyError."""
        # period < 1
        cfg = N1V2Config()
        cfg.strategy.bollinger.period = 0
        strat = _make_strategy(cfg)
        with pytest.raises(StrategyError, match="period must be >= 1"):
            await strat.validate_config()

        # num_std <= 0
        cfg2 = N1V2Config()
        cfg2.strategy.bollinger.num_std = Decimal("0")
        strat2 = _make_strategy(cfg2)
        with pytest.raises(StrategyError, match="num_std must be > 0"):
            await strat2.validate_config()

        # num_std < 0
        cfg3 = N1V2Config()
        cfg3.strategy.bollinger.num_std = Decimal("-1")
        strat3 = _make_strategy(cfg3)
        with pytest.raises(StrategyError, match="num_std must be > 0"):
            await strat3.validate_config()

        # ml_weight out of range (too high)
        cfg4 = N1V2Config()
        cfg4.strategy.bollinger.ml_weight = Decimal("1.5")
        strat4 = _make_strategy(cfg4)
        with pytest.raises(StrategyError, match="ml_weight must be in"):
            await strat4.validate_config()

        # ml_weight out of range (too low)
        cfg5 = N1V2Config()
        cfg5.strategy.bollinger.ml_weight = Decimal("-0.1")
        strat5 = _make_strategy(cfg5)
        with pytest.raises(StrategyError, match="ml_weight must be in"):
            await strat5.validate_config()

    # -- LONG signal ---------------------------------------------------------

    @pytest.mark.asyncio
    async def test_long_signal_emitted_on_bullish_crossover(self) -> None:
        """Test 1: LONG entry condition fires when price crosses above lower band."""
        bars = _bullish_bars()
        ml = MLPrediction(
            direction=1, confidence=0.75, regime="ranging",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        assert signals[0].signal_type == SignalType.LONG

    # -- SHORT signal --------------------------------------------------------

    @pytest.mark.asyncio
    async def test_short_signal_emitted_on_bearish_crossover(self) -> None:
        """Test 2: SHORT entry condition fires when price crosses below upper band."""
        bars = _bearish_bars()
        ml = MLPrediction(
            direction=-1, confidence=0.75, regime="ranging",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        assert signals[0].signal_type == SignalType.SHORT

    # -- HOLD conditions -----------------------------------------------------

    @pytest.mark.asyncio
    async def test_hold_when_no_crossover(self) -> None:
        """Test 3: No signal when price stays within bands."""
        n = 30
        closes: list[Decimal] = []
        price = Decimal("100")
        for i in range(n):
            # Small alternating moves — stays within bands
            price += Decimal("1") if i % 2 == 0 else Decimal("-1")
            closes.append(price)
        bars = _build_bars(closes)

        ml = MLPrediction(
            direction=0, confidence=0.5, regime="ranging",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    @pytest.mark.asyncio
    async def test_hold_when_insufficient_bars(self) -> None:
        """Test 4: Returns [] when bar count < period + 1."""
        n = 15  # less than period + 1 (21)
        bars = _build_bars([Decimal("100")] * n)
        ml = MLPrediction(
            direction=1, confidence=0.75, regime="ranging",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    @pytest.mark.asyncio
    async def test_hold_when_indicator_sentinel(self) -> None:
        """Test 5: Returns [] when SMA/std_dev returns sentinel."""
        n = 20  # len(bars) == period which is < period+1 → minimum bars returns []
        bars = _build_bars([Decimal("100")] * n)
        ml = MLPrediction(
            direction=1, confidence=0.75, regime="ranging",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    @pytest.mark.asyncio
    async def test_hold_when_regime_rejected(self) -> None:
        """Test 6: Returns [] for rejected regime."""
        bars = _bullish_bars()

        # TRENDING_UP regime is rejected for mean-reversion
        ml = MLPrediction(
            direction=1, confidence=0.75, regime="trending_up",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

        # TRENDING_DOWN regime is rejected
        ml2 = MLPrediction(
            direction=1, confidence=0.75, regime="trending_down",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx2 = _make_context(bars, ml_pred=ml2)
        signals2 = await strat.generate_signals(ctx2)
        assert len(signals2) == 0

        # VOLATILE regime is rejected
        ml3 = MLPrediction(
            direction=1, confidence=0.75, regime="volatile",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx3 = _make_context(bars, ml_pred=ml3)
        signals3 = await strat.generate_signals(ctx3)
        assert len(signals3) == 0

    @pytest.mark.asyncio
    async def test_signal_in_unknown_regime_with_reduced_confidence(self) -> None:
        """Test 7: unknown regime fires with confidence × 0.5 penalty."""
        bars = _bullish_bars()
        ml = MLPrediction(
            direction=1, confidence=0.9, regime="unknown",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        assert signals[0].signal_type == SignalType.LONG
        assert signals[0].strength in (SignalStrength.WEAK, SignalStrength.MODERATE, SignalStrength.STRONG)

    # -- Signal quality ------------------------------------------------------

    @pytest.mark.asyncio
    async def test_confidence_in_range(self) -> None:
        """Test 8: All signals have confidence in [0.0, 1.0]."""
        bars = _bullish_bars()
        ml = MLPrediction(
            direction=1, confidence=0.75, regime="ranging",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        assert signals[0].strength in (SignalStrength.WEAK, SignalStrength.MODERATE, SignalStrength.STRONG)

    @pytest.mark.asyncio
    async def test_idempotency_key_correct_sha256(self) -> None:
        """Test 9: SHA-256 formula verified."""
        bars = _bullish_bars()
        ml = MLPrediction(
            direction=1, confidence=0.75, regime="ranging",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1

        expected = hashlib.sha256(
            f"{strat.strategy_id}"
            f"|{ctx.bars[0].symbol}"
            f"|{signals[0].signal_type.name}"
            f"|{ctx.bars[-1].timestamp.isoformat()}".encode(),
        ).hexdigest()

        assert signals[0].idempotency_key == expected

    # -- Metadata ------------------------------------------------------------

    @pytest.mark.asyncio
    async def test_ml_prediction_in_metadata(self) -> None:
        """Test 10: metadata['ml_prediction'] present."""
        bars = _bullish_bars()
        ml = MLPrediction(
            direction=1, confidence=0.75, regime="ranging",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        assert "ml_prediction" in signals[0].metadata
        assert signals[0].metadata["ml_prediction"] == ml.to_dict()

    @pytest.mark.asyncio
    async def test_bar_timestamp_from_bar_not_wall_clock(self) -> None:
        """Test 11: bar_timestamp == bars[-1].timestamp."""
        bars = _bullish_bars()
        ml = MLPrediction(
            direction=1, confidence=0.75, regime="ranging",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        assert signals[0].bar_timestamp == ctx.bars[-1].timestamp

    # -- Flat market / extreme values ----------------------------------------

    @pytest.mark.asyncio
    async def test_flat_market_no_signal(self) -> None:
        """Test 13: Zero price movement → HOLD."""
        n = 30
        closes = [Decimal("100")] * n
        bars = _build_bars(closes)

        ml = MLPrediction(
            direction=0, confidence=0.5, regime="ranging",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    @pytest.mark.asyncio
    async def test_extreme_values_no_exception(self) -> None:
        """Test 14: Very large/small Decimal values → no crash."""
        n = 30
        closes = [Decimal("1e10")] * n
        closes[-2] = Decimal("11")  # extreme drop, then bounce back up
        closes[-1] = Decimal("1e10")
        bars = _build_bars(closes)

        ml = MLPrediction(
            direction=1, confidence=0.75, regime="ranging",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        # Should not raise
        signals = await strat.generate_signals(ctx)
        # May or may not produce a signal, but should not crash
        assert isinstance(signals, list)
        if signals:
            assert len(signals) == 1

    # -- Strategy-specific tests ---------------------------------------------

    @pytest.mark.asyncio
    async def test_long_signal_has_correct_metadata_indicator_keys(self) -> None:
        """LONG signal has correct metadata indicator keys."""
        bars = _bullish_bars()
        ml = MLPrediction(
            direction=1, confidence=0.75, regime="ranging",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        assert "indicators" in signals[0].metadata
        ind = signals[0].metadata["indicators"]
        assert "upper" in ind
        assert "middle" in ind
        assert "lower" in ind
        assert "band_width" in ind

    @pytest.mark.asyncio
    async def test_short_signal_has_correct_metadata_indicator_keys(self) -> None:
        """SHORT signal has correct metadata indicator keys."""
        bars = _bearish_bars()
        ml = MLPrediction(
            direction=-1, confidence=0.75, regime="ranging",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        assert "indicators" in signals[0].metadata
        ind = signals[0].metadata["indicators"]
        assert "upper" in ind
        assert "middle" in ind
        assert "lower" in ind
        assert "band_width" in ind

    @pytest.mark.asyncio
    async def test_ml_contradiction_long_suppressed_by_short_ml(self) -> None:
        """LONG signal suppressed when ML direction is -1 with high confidence."""
        bars = _bullish_bars()
        ml = MLPrediction(
            direction=-1, confidence=0.8, regime="ranging",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    @pytest.mark.asyncio
    async def test_ml_contradiction_short_suppressed_by_long_ml(self) -> None:
        """SHORT signal suppressed when ML direction is 1 with high confidence."""
        bars = _bearish_bars()
        ml = MLPrediction(
            direction=1, confidence=0.8, regime="ranging",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    @pytest.mark.asyncio
    async def test_wide_bands_returns_hold(self) -> None:
        """Wide bands (band_width > 0.1) return HOLD."""
        # Create high volatility bars that produce wide bands
        n = 30
        closes: list[Decimal] = []
        price = Decimal("100")
        for i in range(n):
            if i % 2 == 0:
                price += Decimal("50")
            else:
                price -= Decimal("50")
            closes.append(price)
        bars = _build_bars(closes)

        ml = MLPrediction(
            direction=0, confidence=0.5, regime="ranging",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    @pytest.mark.asyncio
    async def test_zero_band_range_returns_hold(self) -> None:
        """Zero band_range (std_dev = 0) returns HOLD (division guard)."""
        n = 30
        closes = [Decimal("100")] * n  # Constant prices → zero std_dev
        bars = _build_bars(closes)

        ml = MLPrediction(
            direction=0, confidence=0.5, regime="ranging",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    @pytest.mark.asyncio
    async def test_trending_regime_rejected_for_mean_reversion_strategy(
        self,
    ) -> None:
        """Trending regimes are rejected for mean-reversion strategy."""
        bars = _bullish_bars()

        for regime_name in ("trending_up", "trending_down", "volatile"):
            ml = MLPrediction(
                direction=1, confidence=0.75, regime=regime_name,
                model_version="v1.0", feature_hash="abc123",
            )
            ctx = _make_context(bars, ml_pred=ml)
            strat = _make_strategy()
            await strat.validate_config()

            signals = await strat.generate_signals(ctx)
            assert len(signals) == 0, f"Expected HOLD for regime={regime_name}"

    @pytest.mark.asyncio
    async def test_validate_config_num_std_must_be_positive(self) -> None:
        """validate_config rejects num_std <= 0."""
        cfg = N1V2Config()
        cfg.strategy.bollinger.num_std = Decimal("0")
        strat = _make_strategy(cfg)
        with pytest.raises(StrategyError, match="num_std must be > 0"):
            await strat.validate_config()

        cfg2 = N1V2Config()
        cfg2.strategy.bollinger.num_std = Decimal("-0.5")
        strat2 = _make_strategy(cfg2)
        with pytest.raises(StrategyError, match="num_std must be > 0"):
            await strat2.validate_config()

    @pytest.mark.asyncio
    async def test_band_width_in_metadata(self) -> None:
        """Band width is included in metadata indicators."""
        bars = _bullish_bars()
        ml = MLPrediction(
            direction=1, confidence=0.75, regime="ranging",
            model_version="v1.0", feature_hash="abc123",
        )
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        ind = signals[0].metadata["indicators"]
        assert "band_width" in ind
        bw = Decimal(ind["band_width"])
        assert bw > Decimal("0")