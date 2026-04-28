from __future__ import annotations

from decimal import Decimal

import pytest

from infrastructure.enums import RegimeLabel
from infrastructure.types import OHLCV
from strategy.regime.detector import RuleBasedRegimeDetector
from tests.factories import OHLCVFactory


class TestRuleBasedRegimeDetector:
    @pytest.fixture
    def detector(self) -> RuleBasedRegimeDetector:
        return RuleBasedRegimeDetector(
            lookback=50,
            fast_period=20,
            slow_period=50,
            atr_period=14,
            volatility_threshold=Decimal("0.03"),
        )

    async def test_cold_start_fewer_than_50_bars_returns_unknown(
        self, detector: RuleBasedRegimeDetector,
    ) -> None:
        bars = OHLCVFactory.build_sequence(n=10)
        result = await detector.detect(bars)
        assert result == RegimeLabel.UNKNOWN

    async def test_sma_20_above_sma_50_returns_trending_up(
        self, detector: RuleBasedRegimeDetector,
    ) -> None:
        # Build a sequence where close prices rise strongly
        bars: list[OHLCV] = []
        close = Decimal("100")
        for i in range(60):
            close += Decimal("10")
            ts = OHLCVFactory.build(offset_hours=i)
            bars.append(OHLCV(
                symbol="BTC/USDT",
                timeframe=ts.timeframe,
                timestamp=ts.timestamp,
                open=close - Decimal("5"),
                high=close + Decimal("10"),
                low=close - Decimal("10"),
                close=close,
                volume=Decimal("100"),
            ))
        result = await detector.detect(bars)
        assert result == RegimeLabel.TRENDING_UP

    async def test_sma_20_below_sma_50_returns_trending_down(
        self, detector: RuleBasedRegimeDetector,
    ) -> None:
        bars: list[OHLCV] = []
        close = Decimal("5000")
        for i in range(60):
            close -= Decimal("10")
            ts = OHLCVFactory.build(offset_hours=i)
            bars.append(OHLCV(
                symbol="BTC/USDT",
                timeframe=ts.timeframe,
                timestamp=ts.timestamp,
                open=close + Decimal("5"),
                high=close + Decimal("10"),
                low=close - Decimal("10"),
                close=close,
                volume=Decimal("100"),
            ))
        result = await detector.detect(bars)
        assert result == RegimeLabel.TRENDING_DOWN

    async def test_high_atr_volatility_returns_volatile(
        self, detector: RuleBasedRegimeDetector,
    ) -> None:
        bars: list[OHLCV] = []
        close = Decimal("100")
        for i in range(60):
            # Make high/low wide to create high ATR/close ratio
            close += Decimal("1") if i % 2 == 0 else Decimal("-1")
            ts = OHLCVFactory.build(offset_hours=i)
            bars.append(OHLCV(
                symbol="BTC/USDT",
                timeframe=ts.timeframe,
                timestamp=ts.timestamp,
                open=close - Decimal("5"),
                high=close + Decimal("50"),  # wide high
                low=close - Decimal("50"),   # wide low
                close=close,
                volume=Decimal("100"),
            ))
        result = await detector.detect(bars)
        assert result == RegimeLabel.VOLATILE

    async def test_low_atr_neutral_sma_returns_ranging(
        self, detector: RuleBasedRegimeDetector,
    ) -> None:
        bars: list[OHLCV] = []
        close = Decimal("100")
        for i in range(60):
            # Very tight range, flat
            ts = OHLCVFactory.build(offset_hours=i)
            bars.append(OHLCV(
                symbol="BTC/USDT",
                timeframe=ts.timeframe,
                timestamp=ts.timestamp,
                open=close - Decimal("1"),
                high=close + Decimal("1"),
                low=close - Decimal("1"),
                close=close,
                volume=Decimal("100"),
            ))
        result = await detector.detect(bars)
        assert result == RegimeLabel.RANGING

    async def test_detect_is_async(self, detector: RuleBasedRegimeDetector) -> None:
        bars = OHLCVFactory.build_sequence(n=60)
        result = await detector.detect(bars)
        assert isinstance(result, RegimeLabel)