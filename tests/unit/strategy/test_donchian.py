from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import AsyncMock

import pytest

from infrastructure.config.models import DonchianConfig, N1V2Config, StrategyConfig
from infrastructure.enums import RegimeLabel, SignalStrength, SignalType, Timeframe
from infrastructure.exceptions import StrategyError
from infrastructure.types import MLPrediction, OHLCV, AccountSnapshot, SignalContext
from strategy.impls.donchian import DonchianStrategy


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
    exposure_by_symbol: dict[str, Decimal] | None = None,
) -> SignalContext:
    account = AccountSnapshot(
        balance=Decimal("10000"),
        equity=Decimal("10000"),
        used_margin=Decimal("0"),
        free_margin=Decimal("10000"),
        timestamp=datetime.now(timezone.utc),
        exposure_by_symbol=exposure_by_symbol or {},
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
    period: int = 20,
    ml_weight: Decimal = Decimal("0.3"),
) -> DonchianStrategy:
    config = N1V2Config(
        strategy=StrategyConfig(
            donchian=DonchianConfig(period=period, ml_weight=ml_weight),
        ),
    )
    event_bus = AsyncMock()
    return DonchianStrategy(config=config, event_bus=event_bus)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def strategy() -> DonchianStrategy:
    return _make_strategy()


@pytest.fixture()
def bullish_bars(strategy: DonchianStrategy) -> tuple[OHLCV, ...]:
    """Bars where close[-1] breaks above the Donchian channel upper."""
    n = strategy._period + 2
    highs = [Decimal("105")] * (n - 1) + [Decimal("110")]
    lows = [Decimal("95")] * n
    closes = [Decimal("102")] * (n - 1) + [Decimal("108")]
    return _make_bars(highs, lows, closes)


@pytest.fixture()
def bearish_bars(strategy: DonchianStrategy) -> tuple[OHLCV, ...]:
    """Bars where close[-1] breaks below the Donchian channel lower."""
    n = strategy._period + 2
    highs = [Decimal("105")] * n
    lows = [Decimal("95")] * (n - 1) + [Decimal("90")]
    closes = [Decimal("98")] * (n - 1) + [Decimal("92")]
    return _make_bars(highs, lows, closes)


@pytest.fixture()
def flat_bars(strategy: DonchianStrategy) -> tuple[OHLCV, ...]:
    """Bars where close stays within the channel — no breakout."""
    n = strategy._period + 2
    highs = [Decimal("105")] * n
    lows = [Decimal("95")] * n
    closes = [Decimal("100")] * n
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
        strategy: DonchianStrategy,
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
        strategy: DonchianStrategy,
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
        strategy: DonchianStrategy,
        flat_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(flat_bars, regime=RegimeLabel.TRENDING_UP)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 0

    # --- 4 ---
    @pytest.mark.asyncio()
    async def test_hold_when_insufficient_bars(
        self,
        strategy: DonchianStrategy,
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
        strategy: DonchianStrategy,
    ) -> None:
        n = strategy._period + 1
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
    async def test_signal_generated_in_ranging_regime(
        self,
        strategy: DonchianStrategy,
        bullish_bars: tuple[OHLCV, ...],
    ) -> None:
        """The RANGING hard veto was removed: a breakout signal that was
        previously suppressed in a RANGING regime is now emitted."""
        context = _make_signal_context(bullish_bars, regime=RegimeLabel.RANGING)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 1
        assert signals[0].signal_type == SignalType.LONG

    # --- 7 ---
    @pytest.mark.asyncio()
    async def test_signal_in_unknown_regime_with_reduced_confidence(
        self,
        strategy: DonchianStrategy,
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
            exposure_by_symbol={"BTCUSDT": Decimal("0.1")},
        )
        signals_unknown = await strategy.generate_signals(context_unknown)
        assert len(signals_unknown) == 1
        # Unknown regime reduces technical confidence by 0.5, so strength should be
        # lower or equal (never higher)
        full_strength = signals_full[0].strength
        unknown_strength = signals_unknown[0].strength
        strength_order = {SignalStrength.WEAK: 0, SignalStrength.MODERATE: 1, SignalStrength.STRONG: 2}
        assert strength_order[unknown_strength] <= strength_order[full_strength]

    # --- 8 ---
    @pytest.mark.asyncio()
    async def test_confidence_in_range(
        self,
        strategy: DonchianStrategy,
        bullish_bars: tuple[OHLCV, ...],
        bearish_bars: tuple[OHLCV, ...],
    ) -> None:
        for bars in (bullish_bars, bearish_bars):
            context = _make_signal_context(bars, regime=RegimeLabel.TRENDING_UP)
            signals = await strategy.generate_signals(context)
            if signals:
                assert signals[0].strength in (SignalStrength.WEAK, SignalStrength.MODERATE, SignalStrength.STRONG)

    # --- 9 ---
    @pytest.mark.asyncio()
    async def test_idempotency_key_correct_sha256(
        self,
        strategy: DonchianStrategy,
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
        strategy: DonchianStrategy,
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
        strategy: DonchianStrategy,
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
        s1 = _make_strategy(period=1)
        with pytest.raises(StrategyError, match="period must be >= 2"):
            await s1.validate_config()

        s2 = _make_strategy(ml_weight=Decimal("-0.1"))
        with pytest.raises(StrategyError, match="ml_weight must be in"):
            await s2.validate_config()

        s3 = _make_strategy(ml_weight=Decimal("1.1"))
        with pytest.raises(StrategyError, match="ml_weight must be in"):
            await s3.validate_config()

    # --- 13 ---
    @pytest.mark.asyncio()
    async def test_flat_market_no_signal(
        self,
        strategy: DonchianStrategy,
        flat_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(flat_bars, regime=RegimeLabel.TRENDING_UP)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 0

    # --- 14 ---
    @pytest.mark.asyncio()
    async def test_extreme_values_no_exception(
        self,
        strategy: DonchianStrategy,
    ) -> None:
        n = strategy._period + 2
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


class TestDonchianSpecific:
    """Donchian-specific tests beyond the 14 mandatory cases."""

    # --- 1 ---
    @pytest.mark.asyncio()
    async def test_long_signal_has_correct_metadata_indicator_keys(
        self,
        strategy: DonchianStrategy,
        bullish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(bullish_bars, regime=RegimeLabel.TRENDING_UP)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 1
        indicators = signals[0].metadata["indicators"]
        assert "dc_upper" in indicators
        assert "dc_lower" in indicators
        assert "dc_mid" in indicators
        assert "channel_width" in indicators

    # --- 2 ---
    @pytest.mark.asyncio()
    async def test_short_signal_has_correct_metadata_indicator_keys(
        self,
        strategy: DonchianStrategy,
        bearish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(bearish_bars, regime=RegimeLabel.TRENDING_DOWN)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 1
        indicators = signals[0].metadata["indicators"]
        assert "dc_upper" in indicators
        assert "dc_lower" in indicators
        assert "dc_mid" in indicators
        assert "channel_width" in indicators

    # --- 3 ---
    @pytest.mark.asyncio()
    async def test_ml_contradiction_no_longer_suppresses_long(
        self,
        strategy: DonchianStrategy,
        bullish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(
            bullish_bars,
            regime=RegimeLabel.TRENDING_UP,
            ml_direction=-1,
            ml_confidence=0.8,
        )
        signals = await strategy.generate_signals(context)
        assert len(signals) == 1

    # --- 4 ---
    @pytest.mark.asyncio()
    async def test_ml_contradiction_no_longer_suppresses_short(
        self,
        strategy: DonchianStrategy,
        bearish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(
            bearish_bars,
            regime=RegimeLabel.TRENDING_DOWN,
            ml_direction=1,
            ml_confidence=0.8,
        )
        signals = await strategy.generate_signals(context)
        assert len(signals) == 1

    # --- 5 ---
    @pytest.mark.asyncio()
    async def test_ranging_regime_generates_breakout_signal(
        self,
        strategy: DonchianStrategy,
        bullish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(bullish_bars, regime=RegimeLabel.RANGING)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 1
        assert signals[0].signal_type == SignalType.LONG

    # --- 6 ---
    @pytest.mark.asyncio()
    async def test_channel_excludes_current_bar(
        self,
        strategy: DonchianStrategy,
    ) -> None:
        n = strategy._period + 2
        highs = [Decimal("100")] * (n - 1) + [Decimal("200")]
        lows = [Decimal("90")] * (n - 1) + [Decimal("50")]
        closes = [Decimal("95")] * (n - 1) + [Decimal("150")]
        bars = _make_bars(highs, lows, closes)

        context = _make_signal_context(bars, regime=RegimeLabel.TRENDING_UP)
        signals = await strategy.generate_signals(context)

        if signals:
            indicators = signals[0].metadata["indicators"]
            assert indicators["dc_upper"] == "100"
            assert indicators["dc_lower"] == "90"

    # --- 7 ---
    @pytest.mark.asyncio()
    async def test_zero_channel_width_returns_hold(
        self,
        strategy: DonchianStrategy,
    ) -> None:
        n = strategy._period + 2
        bars = _make_bars(
            [Decimal("100")] * n,
            [Decimal("100")] * n,
            [Decimal("100")] * n,
        )
        context = _make_signal_context(bars, regime=RegimeLabel.TRENDING_UP)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 0

    # --- 8 ---
    @pytest.mark.asyncio()
    async def test_validate_config_period_must_be_at_least_2(
        self,
    ) -> None:
        s = _make_strategy(period=1)
        with pytest.raises(StrategyError, match="period must be >= 2"):
            await s.validate_config()

    # --- 9 ---
    @pytest.mark.asyncio()
    async def test_dc_mid_is_average_of_upper_and_lower(
        self,
        strategy: DonchianStrategy,
        bullish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(bullish_bars, regime=RegimeLabel.TRENDING_UP)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 1
        indicators = signals[0].metadata["indicators"]
        dc_upper = Decimal(indicators["dc_upper"])
        dc_lower = Decimal(indicators["dc_lower"])
        dc_mid = Decimal(indicators["dc_mid"])
        expected_mid = (dc_upper + dc_lower) / Decimal("2")
        assert dc_mid == expected_mid

    # --- 10 ---
    @pytest.mark.asyncio()
    async def test_volatile_regime_allowed(
        self,
        strategy: DonchianStrategy,
        bullish_bars: tuple[OHLCV, ...],
    ) -> None:
        context = _make_signal_context(bullish_bars, regime=RegimeLabel.VOLATILE)
        signals = await strategy.generate_signals(context)
        assert len(signals) == 1

    # --- 11 ---
    @pytest.mark.asyncio()
    async def test_ml_contradiction_low_ml_confidence_does_not_suppress(
        self,
        strategy: DonchianStrategy,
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

    # --- 12 ---
    @pytest.mark.asyncio()
    async def test_confidence_zero_returns_hold(
        self,
        strategy: DonchianStrategy,
    ) -> None:
        n = strategy._period + 2
        highs = [Decimal("100")] * (n - 1) + [Decimal("101")]
        lows = [Decimal("90")] * n
        closes = [Decimal("95")] * (n - 1) + [Decimal("100.0001")]
        bars = _make_bars(highs, lows, closes)

        s = _make_strategy(ml_weight=Decimal("1.0"))
        context = _make_signal_context(
            bars,
            regime=RegimeLabel.TRENDING_UP,
            ml_confidence=0.0,
        )
        signals = await s.generate_signals(context)
        assert len(signals) == 0

    # --- 13 ---
    @pytest.mark.asyncio()
    async def test_validate_config_accepts_valid_params(
        self,
    ) -> None:
        s = _make_strategy(period=20, ml_weight=Decimal("0.3"))
        await s.validate_config()

    # --- 14 ---
    @pytest.mark.asyncio()
    async def test_technical_confidence_not_saturated_for_excess_over_atr(
        self,
    ) -> None:
        """Regression guard: old formula excess/(channel_width*0.1) saturated to
        1.0 for excess > 10% of channel width. New formula excess/atr_value gives
        moderate confidence (~0.29) for the standard bullish breakout (close=108,
        dc_upper=105, period=20).  Verify blended_confidence < 1.0 with
        ml_weight=0 and ml_confidence=0."""
        n = 22
        highs = [Decimal("105")] * (n - 1) + [Decimal("110")]
        lows = [Decimal("95")] * n
        closes = [Decimal("102")] * (n - 1) + [Decimal("108")]
        bars = _make_bars(highs, lows, closes)
        s = _make_strategy(ml_weight=Decimal("0.0"))
        await s.validate_config()
        context = _make_signal_context(bars, regime=RegimeLabel.TRENDING_UP, ml_confidence=0.0)
        signals = await s.generate_signals(context)
        assert len(signals) == 1
        bc = Decimal(signals[0].metadata["blended_confidence"])
        assert Decimal("0.10") < bc < Decimal("0.99"), (
            f"Expected non-saturating confidence (0.1–0.99), got {bc}"
        )

    @pytest.mark.asyncio()
    async def test_generate_signals_never_raises(
        self,
        strategy: DonchianStrategy,
    ) -> None:
        bars = _make_bars(
            [Decimal("100")],
            [Decimal("90")],
            [Decimal("95")],
        )
        context = _make_signal_context(bars)
        signals = await strategy.generate_signals(context)
        assert isinstance(signals, list)

    # --- Gate-related tests removed -------------------------------------
    # The Donchian re-entry gate was reverted as non-causal per isolation
    # testing (active -44.78% vs bypassed -46.93% — gate mildly helpful,
    # not the cause of the residual).  The 6 gate tests
    # (test_same_direction_signal_suppressed_after_sl,
    # test_signal_allowed_when_position_open,
    # test_signal_allowed_after_channel_clear_and_retrigger,
    # test_signal_not_suppressed_after_take_profit,
    # test_signal_not_suppressed_after_signal_replacement,
    # test_direction_flip_allows_signal_through_gate) were removed with it.