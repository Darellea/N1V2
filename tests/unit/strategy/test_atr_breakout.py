from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock

import pytest

from infrastructure.config.models import ATRBreakoutConfig, N1V2Config, StrategyConfig
from infrastructure.enums import RegimeLabel, SignalStrength, SignalType, Timeframe
from infrastructure.exceptions import StrategyError
from infrastructure.signals import TradingSignal
from infrastructure.types import MLPrediction, OHLCV, AccountSnapshot, SignalContext
from strategy.impls.atr_breakout import ATRBreakoutStrategy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_TIMESTAMP = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _ohlcv(
    high: Decimal,
    low: Decimal,
    close: Decimal,
    open_: Decimal | None = None,
    volume: Decimal | None = None,
    timestamp: datetime | None = None,
) -> OHLCV:
    return OHLCV(
        symbol="BTCUSDT",
        timeframe=Timeframe.H1,
        timestamp=timestamp or _TIMESTAMP,
        open=open_ if open_ is not None else low,
        high=high,
        low=low,
        close=close,
        volume=volume if volume is not None else Decimal("100"),
    )


def _make_bars(
    highs: list[Decimal],
    lows: list[Decimal],
    closes: list[Decimal],
    start_ts: datetime | None = None,
) -> tuple[OHLCV, ...]:
    ts = start_ts or _TIMESTAMP
    bars: list[OHLCV] = []
    for i, (h, lo, c) in enumerate(zip(highs, lows, closes)):
        bars.append(
            _ohlcv(
                high=h,
                low=lo,
                close=c,
                timestamp=datetime.fromordinal(ts.toordinal() + i).replace(tzinfo=timezone.utc),
            )
        )
    return tuple(bars)


def _make_signal_context(
    bars: tuple[OHLCV, ...],
    regime: RegimeLabel = RegimeLabel.TRENDING_UP,
    ml_direction: int = 0,
    ml_confidence: float = 0.5,
    ml_regime: str | None = None,
) -> SignalContext:
    account = AccountSnapshot(
        balance=Decimal("10000"),
        equity=Decimal("10000"),
        used_margin=Decimal("0"),
        free_margin=Decimal("10000"),
        timestamp=datetime.now(timezone.utc),
    )
    ml_pred = MLPrediction(
        direction=ml_direction,
        confidence=ml_confidence,
        regime=ml_regime if ml_regime else regime.value,
        model_version="test_v1",
        feature_hash="abc123",
    )
    return SignalContext(
        bars=bars,
        account=account,
        regime=regime,
        ml_prediction=ml_pred,
        correlation_id="test-correlation",
    )


def _make_strategy(
    atr_period: int = 14,
    lookback: int = 20,
    atr_multiplier: Decimal = Decimal("1.5"),
    ml_weight: Decimal = Decimal("0.3"),
) -> ATRBreakoutStrategy:
    config = N1V2Config(
        strategy=StrategyConfig(
            atr_breakout=ATRBreakoutConfig(
                atr_period=atr_period,
                lookback=lookback,
                atr_multiplier=atr_multiplier,
                ml_weight=ml_weight,
            ),
        ),
    )
    event_bus = AsyncMock()
    return ATRBreakoutStrategy(config=config, event_bus=event_bus)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_CLOSE_BASE = Decimal("100")


@pytest.fixture()
def strategy() -> ATRBreakoutStrategy:
    return _make_strategy()


@pytest.fixture()
def bullish_bars(strategy: ATRBreakoutStrategy) -> tuple[OHLCV, ...]:
    """Bars where close[-1] breaks above the ATR range upper threshold.
    
    ATR is small (~2) because bars are tight (101/99).
    Range is prior closes (all ~100). 
    Last close=200 is way above upper_threshold ≈ 103.
    Last bar high=210 >= close=200.
    """
    n = strategy._atr_period + strategy._lookback + 2  # 36
    highs = [Decimal("101")] * (n - 1) + [Decimal("210")]
    lows = [Decimal("99")] * n
    closes = [_CLOSE_BASE] * (n - 1) + [Decimal("200")]
    return _make_bars(highs, lows, closes)


@pytest.fixture()
def bearish_bars(strategy: ATRBreakoutStrategy) -> tuple[OHLCV, ...]:
    """Bars where close[-1] breaks below the ATR range lower threshold.
    
    ATR is small (~2) because bars are tight (101/99).
    Range is prior closes (all ~100).
    Last close=50 is way below lower_threshold ≈ 97.
    Last bar low=50 <= close=50.
    """
    n = strategy._atr_period + strategy._lookback + 2
    highs = [Decimal("101")] * (n - 1) + [Decimal("101")]
    lows = [Decimal("99")] * (n - 1) + [Decimal("50")]
    closes = [_CLOSE_BASE] * (n - 1) + [Decimal("50")]
    return _make_bars(highs, lows, closes)


@pytest.fixture()
def flat_bars(strategy: ATRBreakoutStrategy) -> tuple[OHLCV, ...]:
    """Bars where close stays within ATR thresholds — no breakout."""
    n = strategy._atr_period + strategy._lookback + 2
    highs = [Decimal("101")] * n
    lows = [Decimal("99")] * n
    closes = [_CLOSE_BASE] * n
    return _make_bars(highs, lows, closes)


# ===================================================================
# 14 Mandatory Test Cases (strategy_plan.md Section 9)
# ===================================================================


class TestMandatoryCases:
    """All 14 mandatory test cases per strategy_plan.md Section 9."""

    # --- 1 ---
    @pytest.mark.asyncio()
    async def test_long_signal_emitted_on_bullish_crossover(
        self,
        strategy: ATRBreakoutStrategy,
        bullish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(bullish_bars, regime=RegimeLabel.TRENDING_UP)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 1
        assert signals[0].signal_type == SignalType.LONG

    # --- 2 ---
    @pytest.mark.asyncio()
    async def test_short_signal_emitted_on_bearish_crossover(
        self,
        strategy: ATRBreakoutStrategy,
        bearish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(bearish_bars, regime=RegimeLabel.TRENDING_DOWN)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 1
        assert signals[0].signal_type == SignalType.SHORT

    # --- 3 ---
    @pytest.mark.asyncio()
    async def test_hold_when_no_crossover(
        self,
        strategy: ATRBreakoutStrategy,
        flat_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(flat_bars, regime=RegimeLabel.TRENDING_UP)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 0

    # --- 4 ---
    @pytest.mark.asyncio()
    async def test_hold_when_insufficient_bars(
        self,
        strategy: ATRBreakoutStrategy,
    ) -> None:
        bars = _make_bars(
            [Decimal("100")] * 5,
            [Decimal("90")] * 5,
            [Decimal("95")] * 5,
        )
        context = _make_signal_context(bars)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 0

    # --- 5 ---
    @pytest.mark.asyncio()
    async def test_hold_when_indicator_sentinel(
        self,
        strategy: ATRBreakoutStrategy,
    ) -> None:
        n = strategy._atr_period + strategy._lookback + 2
        bars = _make_bars(
            [Decimal("0.01")] * n,
            [Decimal("0.01")] * n,
            [Decimal("0.01")] * n,
        )
        context = _make_signal_context(bars)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 0

    # --- 6 ---
    @pytest.mark.asyncio()
    async def test_hold_when_regime_rejected(
        self,
        strategy: ATRBreakoutStrategy,
        bullish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(bullish_bars, regime=RegimeLabel.RANGING)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 0

    # --- 7 ---
    @pytest.mark.asyncio()
    async def test_signal_in_unknown_regime_with_reduced_confidence(
        self,
        strategy: ATRBreakoutStrategy,
        bullish_bars: tuple[OHLCV, ...],
    ) -> None:
        context_full = _make_signal_context(
            bullish_bars, regime=RegimeLabel.TRENDING_UP, ml_confidence=0.0
        )
        signals_full = await strategy.generate_signals(context_full)
        assert len(signals_full) == 1

        context_unknown = _make_signal_context(
            bullish_bars,
            regime=RegimeLabel.UNKNOWN,
            ml_regime="unknown",
            ml_confidence=0.0,
        )
        signals_unknown = await strategy.generate_signals(context_unknown)
        assert len(signals_unknown) == 1
        # Unknown regime reduces technical confidence by 0.5, so strength should be
        # lower or equal (never higher)
        full_strength = signals_full[0].strength
        unknown_strength = signals_unknown[0].strength
        strength_order = {
            SignalStrength.WEAK: 0,
            SignalStrength.MODERATE: 1,
            SignalStrength.STRONG: 2,
        }
        assert strength_order[unknown_strength] <= strength_order[full_strength]

    # --- 8 ---
    @pytest.mark.asyncio()
    async def test_confidence_in_range(
        self,
        strategy: ATRBreakoutStrategy,
        bullish_bars: tuple[OHLCV, ...],
        bearish_bars: tuple[OHLCV, ...],
    ) -> None:
        for bars in (bullish_bars, bearish_bars):
            context = _make_signal_context(bars, regime=RegimeLabel.TRENDING_UP)
            signals = await strategy.generate_signals(context)
            if signals:
                assert signals[0].strength in (
                    SignalStrength.WEAK,
                    SignalStrength.MODERATE,
                    SignalStrength.STRONG,
                )

    # --- 9 ---
    @pytest.mark.asyncio()
    async def test_idempotency_key_correct_sha256(
        self,
        strategy: ATRBreakoutStrategy,
        bullish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(bullish_bars, regime=RegimeLabel.TRENDING_UP)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 1
        sig = signals[0]
        expected_key = hashlib.sha256(
            f"{strategy.strategy_id}"
            f"|{bullish_bars[0].symbol}"
            f"|{sig.signal_type.name}"
            f"|{bullish_bars[-1].timestamp.isoformat()}".encode(),
        ).hexdigest()
        assert sig.idempotency_key == expected_key

    # --- 10 ---
    @pytest.mark.asyncio()
    async def test_ml_prediction_in_metadata(
        self,
        strategy: ATRBreakoutStrategy,
        bullish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(bullish_bars, regime=RegimeLabel.TRENDING_UP)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 1
        assert "ml_prediction" in signals[0].metadata
        assert signals[0].metadata["ml_prediction"] == context.ml_prediction.to_dict()

    # --- 11 ---
    @pytest.mark.asyncio()
    async def test_bar_timestamp_from_bar_not_wall_clock(
        self,
        strategy: ATRBreakoutStrategy,
        bullish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(bullish_bars, regime=RegimeLabel.TRENDING_UP)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 1
        assert signals[0].bar_timestamp == bullish_bars[-1].timestamp
        assert signals[0].bar_timestamp != datetime.now(timezone.utc)

    # --- 12 ---
    @pytest.mark.asyncio()
    async def test_validate_config_rejects_invalid_params(
        self,
    ) -> None:
        s1 = _make_strategy(atr_period=0)
        with pytest.raises(StrategyError, match="atr_period must be >= 1"):
            await s1.validate_config()

        s2 = _make_strategy(lookback=5, atr_period=10)
        with pytest.raises(StrategyError, match="lookback must be >= atr_period"):
            await s2.validate_config()

        s3 = _make_strategy(atr_multiplier=Decimal("-0.1"))
        with pytest.raises(StrategyError, match="atr_multiplier must be > 0"):
            await s3.validate_config()

        s4 = _make_strategy(atr_multiplier=Decimal("0"))
        with pytest.raises(StrategyError, match="atr_multiplier must be > 0"):
            await s4.validate_config()

        s5 = _make_strategy(ml_weight=Decimal("-0.1"))
        with pytest.raises(StrategyError, match="ml_weight must be in"):
            await s5.validate_config()

        s6 = _make_strategy(ml_weight=Decimal("1.1"))
        with pytest.raises(StrategyError, match="ml_weight must be in"):
            await s6.validate_config()

    # --- 13 ---
    @pytest.mark.asyncio()
    async def test_flat_market_no_signal(
        self,
        strategy: ATRBreakoutStrategy,
        flat_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(flat_bars, regime=RegimeLabel.TRENDING_UP)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 0

    # --- 14 ---
    @pytest.mark.asyncio()
    async def test_extreme_values_no_exception(
        self,
        strategy: ATRBreakoutStrategy,
    ) -> None:
        n = strategy._atr_period + strategy._lookback + 2
        huge = Decimal("1e10")
        tiny = Decimal("1e-10")
        bars = _make_bars(
            [huge] * n,
            [tiny] * n,
            [huge] * n,
        )
        context = _make_signal_context(bars, regime=RegimeLabel.TRENDING_UP)
        signals = await strategy.generate_signals(context)
        assert isinstance(signals, list)


# ===================================================================
# Strategy-Specific Test Cases
# ===================================================================


class TestATRBreakoutSpecific:
    """ATR Breakout-specific tests beyond the 14 mandatory cases."""

    # --- 1 ---
    @pytest.mark.asyncio()
    async def test_long_signal_has_correct_metadata_indicator_keys(
        self,
        strategy: ATRBreakoutStrategy,
        bullish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(bullish_bars, regime=RegimeLabel.TRENDING_UP)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 1
        indicators = signals[0].metadata["indicators"]
        assert "atr" in indicators
        assert "range_high" in indicators
        assert "range_low" in indicators
        assert "upper_threshold" in indicators
        assert "lower_threshold" in indicators

    # --- 2 ---
    @pytest.mark.asyncio()
    async def test_short_signal_has_correct_metadata_indicator_keys(
        self,
        strategy: ATRBreakoutStrategy,
        bearish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(bearish_bars, regime=RegimeLabel.TRENDING_DOWN)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 1
        indicators = signals[0].metadata["indicators"]
        assert "atr" in indicators
        assert "range_high" in indicators
        assert "range_low" in indicators
        assert "upper_threshold" in indicators
        assert "lower_threshold" in indicators

    # --- 3 ---
    @pytest.mark.asyncio()
    async def test_ml_contradiction_long_suppressed_by_short_ml(
        self,
        strategy: ATRBreakoutStrategy,
        bullish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(
            bullish_bars,
            regime=RegimeLabel.TRENDING_UP,
            ml_direction=-1,
            ml_confidence=0.8,
        )
        signals = await strategy.generate_signals(context)
        assert len(signals) == 0

    # --- 4 ---
    @pytest.mark.asyncio()
    async def test_ml_contradiction_short_suppressed_by_long_ml(
        self,
        strategy: ATRBreakoutStrategy,
        bearish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(
            bearish_bars,
            regime=RegimeLabel.TRENDING_DOWN,
            ml_direction=1,
            ml_confidence=0.8,
        )
        signals = await strategy.generate_signals(context)
        assert len(signals) == 0

    # --- 5 ---
    @pytest.mark.asyncio()
    async def test_ranging_regime_rejected_for_breakout_strategy(
        self,
        strategy: ATRBreakoutStrategy,
        bullish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(bullish_bars, regime=RegimeLabel.RANGING)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 0

    # --- 6 ---
    @pytest.mark.asyncio()
    async def test_zero_atr_returns_hold(
        self,
        strategy: ATRBreakoutStrategy,
    ) -> None:
        n = strategy._atr_period + strategy._lookback + 2
        # All values equal → ATR = 0
        bars = _make_bars(
            [Decimal("100")] * n,
            [Decimal("100")] * n,
            [Decimal("100")] * n,
        )
        context = _make_signal_context(bars, regime=RegimeLabel.TRENDING_UP)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 0

    # --- 7 ---
    @pytest.mark.asyncio()
    async def test_validate_config_lookback_must_be_gte_atr_period(
        self,
    ) -> None:
        s = _make_strategy(atr_period=20, lookback=10)
        with pytest.raises(StrategyError, match="lookback must be >= atr_period"):
            await s.validate_config()

    # --- 8 ---
    @pytest.mark.asyncio()
    async def test_validate_config_atr_multiplier_must_be_positive(
        self,
    ) -> None:
        s = _make_strategy(atr_multiplier=Decimal("0"))
        with pytest.raises(StrategyError, match="atr_multiplier must be > 0"):
            await s.validate_config()

    # --- 9 ---
    @pytest.mark.asyncio()
    async def test_upper_and_lower_thresholds_in_metadata(
        self,
        strategy: ATRBreakoutStrategy,
        bullish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(bullish_bars, regime=RegimeLabel.TRENDING_UP)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 1
        indicators = signals[0].metadata["indicators"]
        upper = Decimal(indicators["upper_threshold"])
        lower = Decimal(indicators["lower_threshold"])
        # Upper must be strictly greater than lower
        assert upper > lower

    # --- 10 ---
    @pytest.mark.asyncio()
    async def test_range_excludes_current_bar(
        self,
        strategy: ATRBreakoutStrategy,
    ) -> None:
        """Verify the range window excludes the current bar's close."""
        n = strategy._atr_period + strategy._lookback + 2
        # Prior bars have close=100, last bar has extreme close
        # High must be >= close (OHLCV validation)
        highs = [Decimal("110")] * (n - 1) + [Decimal("210")]
        lows = [Decimal("90")] * n
        closes = [_CLOSE_BASE] * (n - 1) + [Decimal("200")]
        bars = _make_bars(highs, lows, closes)

        context = _make_signal_context(bars, regime=RegimeLabel.TRENDING_UP)
        signals = await strategy.generate_signals(context)
        # range_high should be 100 (from prior bars, not 200 from current bar)
        assert len(signals) == 1
        indicators = signals[0].metadata["indicators"]
        assert Decimal(indicators["range_high"]) == _CLOSE_BASE

    # --- 11 ---
    @pytest.mark.asyncio()
    async def test_volatile_regime_allowed(
        self,
        strategy: ATRBreakoutStrategy,
        bullish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(bullish_bars, regime=RegimeLabel.VOLATILE)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 1

    # --- 12 ---
    @pytest.mark.asyncio()
    async def test_ml_contradiction_low_ml_confidence_does_not_suppress(
        self,
        strategy: ATRBreakoutStrategy,
        bullish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(
            bullish_bars,
            regime=RegimeLabel.TRENDING_UP,
            ml_direction=-1,
            ml_confidence=0.3,
        )
        signals = await strategy.generate_signals(context)
        assert len(signals) == 1

    # --- 13 ---
    @pytest.mark.asyncio()
    async def test_validate_config_accepts_valid_params(
        self,
    ) -> None:
        s = _make_strategy(
            atr_period=14,
            lookback=20,
            atr_multiplier=Decimal("1.5"),
            ml_weight=Decimal("0.3"),
        )
        await s.validate_config()

    # --- 14 ---
    @pytest.mark.asyncio()
    async def test_generate_signals_never_raises(
        self,
        strategy: ATRBreakoutStrategy,
    ) -> None:
        bars = _make_bars(
            [Decimal("100")],
            [Decimal("90")],
            [Decimal("95")],
        )
        context = _make_signal_context(bars)
        signals = await strategy.generate_signals(context)
        assert isinstance(signals, list)

    # --- 15 ---
    @pytest.mark.asyncio()
    async def test_trending_down_regime_allowed(
        self,
        strategy: ATRBreakoutStrategy,
        bearish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(bearish_bars, regime=RegimeLabel.TRENDING_DOWN)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 1

    # --- 16 ---
    @pytest.mark.asyncio()
    async def test_confidence_zero_returns_hold(
        self,
        strategy: ATRBreakoutStrategy,
    ) -> None:
        """When ml_weight=1 and ml_confidence=0, blending yields 0 confidence → hold."""
        n = strategy._atr_period + strategy._lookback + 2
        highs = [Decimal("110")] * n
        lows = [Decimal("90")] * n
        # Last close barely above threshold — small technical_confidence
        closes = [_CLOSE_BASE] * (n - 1) + [_CLOSE_BASE + Decimal("1")]
        bars = _make_bars(highs, lows, closes)

        s = _make_strategy(ml_weight=Decimal("1.0"))
        context = _make_signal_context(
            bars,
            regime=RegimeLabel.TRENDING_UP,
            ml_confidence=0.0,
        )
        signals = await s.generate_signals(context)
        assert len(signals) == 0