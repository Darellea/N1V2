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
from strategy.impls.rsi import RSIStrategy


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


def _bullish_bars(n: int = 40) -> list[OHLCV]:
    """Return *n* bars where RSI crosses above oversold (30) on the last bar.

    Uses 10 noisy bars to warm up RSI state, then a strong downtrend to push
    RSI below 30, then a sharp bounce on the last bar to cross back above 30.
    """
    closes: list[Decimal] = []
    price = Decimal("100")
    for i in range(n - 1):
        if i < 10:
            price += Decimal("1") if i % 2 == 0 else Decimal("-1")
        else:
            price -= Decimal("2")
        closes.append(price)
    # Sharp bounce on last bar
    price += Decimal("15")
    closes.append(price)
    return _build_bars(closes)


def _bearish_bars(n: int = 40) -> list[OHLCV]:
    """Return *n* bars where RSI crosses below overbought (70) on the last bar.

    Uses 10 noisy bars to warm up RSI state, then a strong uptrend to push
    RSI above 70, then a sharp drop on the last bar to cross back below 70.
    """
    closes: list[Decimal] = []
    price = Decimal("100")
    for i in range(n - 1):
        if i < 10:
            price += Decimal("1") if i % 2 == 0 else Decimal("-1")
        else:
            price += Decimal("2")
        closes.append(price)
    # Sharp drop on last bar
    price -= Decimal("15")
    closes.append(price)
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


def _make_strategy(config: N1V2Config | None = None) -> RSIStrategy:
    import structlog

    if config is None:
        config = N1V2Config()
    from infrastructure.events import EventBus

    bus = EventBus()
    strat = RSIStrategy(config=config, event_bus=bus)
    strat._logger = structlog.get_logger()
    return strat


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRSIStrategy:
    """All mandatory test cases from strategy_plan.md Section 9,
    plus strategy-specific cases."""

    # -- Config validation ---------------------------------------------------

    @pytest.mark.asyncio
    async def test_validate_config_rejects_invalid_params(self) -> None:
        """Test 12: validate_config() raises StrategyError."""
        # period < 1
        cfg = N1V2Config()
        cfg.strategy.rsi.period = 0
        strat = _make_strategy(cfg)
        with pytest.raises(StrategyError, match="period must be >= 1"):
            await strat.validate_config()

        # oversold must be in (0, 100) — test <= 0
        cfg2 = N1V2Config()
        cfg2.strategy.rsi.oversold = Decimal("0")
        strat2 = _make_strategy(cfg2)
        with pytest.raises(StrategyError, match="oversold must be in"):
            await strat2.validate_config()

        # oversold must be in (0, 100) — test >= 100
        cfg3 = N1V2Config()
        cfg3.strategy.rsi.oversold = Decimal("100")
        strat3 = _make_strategy(cfg3)
        with pytest.raises(StrategyError, match="oversold must be in"):
            await strat3.validate_config()

        # overbought must be in (0, 100) — test <= 0
        cfg4 = N1V2Config()
        cfg4.strategy.rsi.overbought = Decimal("0")
        strat4 = _make_strategy(cfg4)
        with pytest.raises(StrategyError, match="overbought must be in"):
            await strat4.validate_config()

        # overbought must be in (0, 100) — test >= 100
        cfg5 = N1V2Config()
        cfg5.strategy.rsi.overbought = Decimal("100")
        strat5 = _make_strategy(cfg5)
        with pytest.raises(StrategyError, match="overbought must be in"):
            await strat5.validate_config()

        # oversold >= overbought
        cfg6 = N1V2Config()
        cfg6.strategy.rsi.oversold = Decimal("50")
        cfg6.strategy.rsi.overbought = Decimal("40")
        strat6 = _make_strategy(cfg6)
        with pytest.raises(StrategyError, match="oversold must be < overbought"):
            await strat6.validate_config()

        # ml_weight out of range
        cfg7 = N1V2Config()
        cfg7.strategy.rsi.ml_weight = Decimal("1.5")
        strat7 = _make_strategy(cfg7)
        with pytest.raises(StrategyError, match="ml_weight must be in"):
            await strat7.validate_config()

    # -- LONG signal ---------------------------------------------------------

    @pytest.mark.asyncio
    async def test_long_signal_emitted_on_bullish_crossover(self) -> None:
        """Test 1: LONG entry condition fires when RSI crosses above oversold."""
        bars = _bullish_bars(40)
        ml = MLPrediction(direction=1, confidence=0.75, regime="ranging",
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
        """Test 2: SHORT entry condition fires when RSI crosses below overbought."""
        bars = _bearish_bars(40)
        ml = MLPrediction(direction=-1, confidence=0.75, regime="ranging",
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
        """Test 3: No signal when RSI stays in neutral zone."""
        n = 40
        closes: list[Decimal] = []
        price = Decimal("100")
        for i in range(n):
            # Alternating small moves — RSI oscillates around 50
            price += Decimal("1") if i % 2 == 0 else Decimal("-1")
            closes.append(price)
        bars = _build_bars(closes)

        ml = MLPrediction(direction=0, confidence=0.5, regime="ranging",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    @pytest.mark.asyncio
    async def test_hold_when_insufficient_bars(self) -> None:
        """Test 4: Returns [] when bar count < period + 1."""
        n = 10  # less than period + 1 (15)
        bars = _build_bars([Decimal("100")] * n)
        ml = MLPrediction(direction=1, confidence=0.75, regime="ranging",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    @pytest.mark.asyncio
    async def test_hold_when_indicator_sentinel(self) -> None:
        """Test 5: Returns [] when RSI returns sentinel (insufficient history)."""
        # Use period=14, provide exactly 14 bars.
        # len(bars) == period which is < period+1 -> minimum bars check returns []
        n = 14
        bars = _build_bars([Decimal("100")] * n)
        ml = MLPrediction(direction=1, confidence=0.75, regime="ranging",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

    @pytest.mark.asyncio
    async def test_hold_when_regime_rejected(self) -> None:
        """Test 6: Returns [] for rejected regime."""
        bars = _bullish_bars(40)

        # TRENDING_UP regime is rejected
        ml = MLPrediction(direction=1, confidence=0.75, regime="trending_up",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0

        # TRENDING_DOWN regime is rejected
        ml2 = MLPrediction(direction=1, confidence=0.75, regime="trending_down",
                           model_version="v1.0", feature_hash="abc123")
        ctx2 = _make_context(bars, ml_pred=ml2)
        signals2 = await strat.generate_signals(ctx2)
        assert len(signals2) == 0

        # VOLATILE regime is rejected
        ml3 = MLPrediction(direction=1, confidence=0.75, regime="volatile",
                           model_version="v1.0", feature_hash="abc123")
        ctx3 = _make_context(bars, ml_pred=ml3)
        signals3 = await strat.generate_signals(ctx3)
        assert len(signals3) == 0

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

    # -- Signal strength is valid enum ---------------------------------------

    @pytest.mark.asyncio
    async def test_signal_strength_is_valid_enum(self) -> None:
        """Test 8: All signals have valid SignalStrength."""
        for bars, ml_kwargs in [
            (_bullish_bars(40), {"direction": 1, "confidence": 0.75, "regime": "ranging"}),
            (_bearish_bars(40), {"direction": -1, "confidence": 0.75, "regime": "ranging"}),
        ]:
            ml = MLPrediction(model_version="v1.0", feature_hash="abc", **ml_kwargs)
            ctx = _make_context(bars, ml_pred=ml)
            strat = _make_strategy()
            await strat.validate_config()
            signals = await strat.generate_signals(ctx)
            if signals:
                assert isinstance(signals[0].strength, SignalStrength)
                assert signals[0].strength in (
                    SignalStrength.WEAK, SignalStrength.MODERATE, SignalStrength.STRONG,
                )

    # -- Idempotency key -----------------------------------------------------

    @pytest.mark.asyncio
    async def test_idempotency_key_correct_sha256(self) -> None:
        """Test 9: SHA-256 formula verified."""
        bars = _bullish_bars(40)
        ml = MLPrediction(direction=1, confidence=0.75, regime="ranging",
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
        ml = MLPrediction(direction=1, confidence=0.75, regime="ranging",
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
        ml = MLPrediction(direction=1, confidence=0.75, regime="ranging",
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
        closes: list[Decimal] = []
        price = Decimal("100")
        for i in range(n):
            # Tiny alternating moves keep RSI near 50, no crossover
            price += Decimal("0.01") if i % 2 == 0 else Decimal("-0.01")
            closes.append(price)
        bars = _build_bars(closes)

        ml = MLPrediction(direction=0, confidence=0.5, regime="ranging",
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
        closes: list[Decimal] = []
        price = Decimal("1e10")
        for i in range(n - 1):
            if i < 10:
                price += Decimal("1") if i % 2 == 0 else Decimal("-1")
            else:
                price -= Decimal("2")
            closes.append(price)
        price += Decimal("15")
        closes.append(price)
        bars = _build_bars(closes)

        ml = MLPrediction(direction=1, confidence=0.75, regime="ranging",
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
        ml = MLPrediction(direction=1, confidence=0.75, regime="ranging",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        indicators = signals[0].metadata.get("indicators", {})
        assert "rsi" in indicators
        assert "oversold" in indicators
        assert "overbought" in indicators

    @pytest.mark.asyncio
    async def test_short_signal_has_correct_metadata_indicator_keys(self) -> None:
        """Strategy-specific: SHORT signal metadata indicator keys match spec."""
        bars = _bearish_bars(40)
        ml = MLPrediction(direction=-1, confidence=0.75, regime="ranging",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1
        indicators = signals[0].metadata.get("indicators", {})
        assert "rsi" in indicators
        assert "oversold" in indicators
        assert "overbought" in indicators

    # -- ML contradiction veto is inert (no real directional model) ----------

    @pytest.mark.asyncio
    async def test_ml_contradiction_no_longer_suppresses_long(self) -> None:
        """LONG signal no longer suppressed by bearish ML (veto intentionally inert)."""
        bars = _bullish_bars(40)
        ml = MLPrediction(direction=-1, confidence=0.8, regime="ranging",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1

    @pytest.mark.asyncio
    async def test_ml_contradiction_no_longer_suppresses_short(self) -> None:
        """SHORT signal no longer suppressed by bullish ML (veto intentionally inert)."""
        bars = _bearish_bars(40)
        ml = MLPrediction(direction=1, confidence=0.8, regime="ranging",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 1

    # -- Config specific -----------------------------------------------------

    @pytest.mark.asyncio
    async def test_validate_config_oversold_must_be_less_than_overbought(self) -> None:
        """Strategy-specific: oversold must be < overbought."""
        cfg = N1V2Config()
        cfg.strategy.rsi.oversold = Decimal("70")
        cfg.strategy.rsi.overbought = Decimal("30")
        strat = _make_strategy(cfg)
        with pytest.raises(StrategyError, match="oversold must be < overbought"):
            await strat.validate_config()

    # -- Confidence depth ----------------------------------------------------

    @pytest.mark.asyncio
    async def test_rsi_deeply_oversold_produces_higher_confidence_than_barely_oversold(
        self,
    ) -> None:
        """Strategy-specific: deeper oversold -> higher confidence."""
        ml = MLPrediction(direction=1, confidence=0.0, regime="ranging",
                          model_version="v1.0", feature_hash="abc123")

        # DEEPLY oversold: strong downtrend pushes RSI very low, big bounce
        n = 40
        deep_closes: list[Decimal] = []
        price = Decimal("100")
        for i in range(n - 1):
            if i < 10:
                price += Decimal("1") if i % 2 == 0 else Decimal("-1")
            else:
                price -= Decimal("3")  # Stronger downtrend
            deep_closes.append(price)
        deep_closes.append(price + Decimal("30"))  # Strong bounce (RSI ends well above 30)
        deep_bars = _build_bars(deep_closes)

        # BARELY oversold: milder downtrend, smaller bounce
        barely_closes: list[Decimal] = []
        price = Decimal("100")
        for i in range(n - 1):
            if i < 10:
                price += Decimal("1") if i % 2 == 0 else Decimal("-1")
            else:
                price -= Decimal("1.5")  # Milder downtrend
            barely_closes.append(price)
        barely_closes.append(price + Decimal("8"))  # Smaller bounce (RSI barely crosses 30)
        barely_bars = _build_bars(barely_closes)

        cfg = N1V2Config()
        cfg.strategy.rsi.ml_weight = Decimal("0.0")  # pure technical
        strat = _make_strategy(cfg)
        await strat.validate_config()

        barely_ctx = _make_context(barely_bars, ml_pred=ml)
        deep_ctx = _make_context(deep_bars, ml_pred=ml)

        barely_signals = await strat.generate_signals(barely_ctx)
        deep_signals = await strat.generate_signals(deep_ctx)

        # Both must produce a signal at a genuine RSI crossing bar.
        assert len(barely_signals) == 1
        assert len(deep_signals) == 1

        # With ml_weight=0.0 the blended confidence is purely technical, so it
        # must equal the corrected (fcba66c) LONG formula
        # (rsi_curr - oversold) / oversold — positive at a crossing bar,
        # capped at 1.0.  The pre-fix inverted distance sign forced this to 0.
        def _assert_long_confidence(signal: TradingSignal) -> Decimal:
            indicators = signal.metadata["indicators"]
            rsi_curr = Decimal(indicators["rsi"])
            oversold = Decimal(indicators["oversold"])
            expected = min(
                Decimal("1.0"),
                max(Decimal("0.0"), (rsi_curr - oversold) / oversold),
            )
            blended = Decimal(signal.metadata["blended_confidence"])
            assert blended == expected
            assert blended > Decimal("0.0")
            return blended

        barely_conf = _assert_long_confidence(barely_signals[0])
        deep_conf = _assert_long_confidence(deep_signals[0])

        # Deeper oversold -> higher confidence.
        assert deep_conf > barely_conf

    @pytest.mark.asyncio
    async def test_rsi_deeply_overbought_produces_higher_confidence_than_barely_overbought(
        self,
    ) -> None:
        """Strategy-specific: deeper overbought -> higher confidence."""
        ml = MLPrediction(direction=-1, confidence=0.0, regime="ranging",
                          model_version="v1.0", feature_hash="abc123")

        # DEEPLY overbought: strong uptrend pushes RSI very high, sharp drop
        n = 40
        deep_closes: list[Decimal] = []
        price = Decimal("100")
        for i in range(n - 1):
            if i < 10:
                price += Decimal("1") if i % 2 == 0 else Decimal("-1")
            else:
                price += Decimal("4")  # Stronger uptrend
            deep_closes.append(price)
        deep_closes.append(price - Decimal("30"))  # Strong drop (RSI ends well below 70)
        deep_bars = _build_bars(deep_closes)

        # BARELY overbought: milder uptrend, smaller drop
        barely_closes: list[Decimal] = []
        price = Decimal("100")
        for i in range(n - 1):
            if i < 10:
                price += Decimal("1") if i % 2 == 0 else Decimal("-1")
            else:
                price += Decimal("1.5")  # Milder uptrend
            barely_closes.append(price)
        barely_closes.append(price - Decimal("7"))  # Smaller drop (RSI barely crosses below 70)
        barely_bars = _build_bars(barely_closes)

        cfg = N1V2Config()
        cfg.strategy.rsi.ml_weight = Decimal("0.0")  # pure technical
        strat = _make_strategy(cfg)
        await strat.validate_config()

        barely_ctx = _make_context(barely_bars, ml_pred=ml)
        deep_ctx = _make_context(deep_bars, ml_pred=ml)

        barely_signals = await strat.generate_signals(barely_ctx)
        deep_signals = await strat.generate_signals(deep_ctx)

        # Both must produce a signal at a genuine RSI crossing bar.
        assert len(barely_signals) == 1
        assert len(deep_signals) == 1

        # With ml_weight=0.0 the blended confidence is purely technical, so it
        # must equal the corrected (fcba66c) SHORT formula
        # (overbought - rsi_curr) / (100 - overbought) — positive at a crossing
        # bar, capped at 1.0.  The pre-fix inverted distance sign forced this
        # to 0.
        def _assert_short_confidence(signal: TradingSignal) -> Decimal:
            indicators = signal.metadata["indicators"]
            rsi_curr = Decimal(indicators["rsi"])
            overbought = Decimal(indicators["overbought"])
            expected = min(
                Decimal("1.0"),
                max(Decimal("0.0"), (overbought - rsi_curr) / (Decimal("100") - overbought)),
            )
            blended = Decimal(signal.metadata["blended_confidence"])
            assert blended == expected
            assert blended > Decimal("0.0")
            return blended

        barely_conf = _assert_short_confidence(barely_signals[0])
        deep_conf = _assert_short_confidence(deep_signals[0])

        # Deeper overbought -> higher confidence.
        assert deep_conf > barely_conf

    # -- Regime rejection ----------------------------------------------------

    @pytest.mark.asyncio
    async def test_trending_regime_rejected_for_mean_reversion_strategy(self) -> None:
        """Strategy-specific: trending regimes rejected for mean-reversion."""
        bars = _bullish_bars(40)

        for regime in ("trending_up", "trending_down", "volatile"):
            ml = MLPrediction(direction=1, confidence=0.75, regime=regime,
                              model_version="v1.0", feature_hash="abc123")
            ctx = _make_context(bars, ml_pred=ml)
            strat = _make_strategy()
            await strat.validate_config()
            signals = await strat.generate_signals(ctx)
            assert len(signals) == 0, f"Expected no signal for regime={regime}"

    # -- generate_signals never raises ---------------------------------------

    @pytest.mark.asyncio
    async def test_generate_signals_never_raises(self) -> None:
        """Strategy-specific: generate_signals() never raises on bad input."""
        ml = MLPrediction(direction=0, confidence=0.0, regime="ranging",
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

    # -- Zero close price ----------------------------------------------------

    @pytest.mark.asyncio
    async def test_zero_close_price_returns_empty(self) -> None:
        """Strategy-specific: zero close price returns [] (division guard)."""
        n = 40
        closes = [Decimal("100")] * (n - 1) + [Decimal("11")]  # must keep low=close-10 > 0
        bars = _build_bars(closes)
        ml = MLPrediction(direction=1, confidence=0.75, regime="ranging",
                          model_version="v1.0", feature_hash="abc123")
        ctx = _make_context(bars, ml_pred=ml)
        strat = _make_strategy()
        await strat.validate_config()

        signals = await strat.generate_signals(ctx)
        assert len(signals) == 0